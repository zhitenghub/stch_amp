from __future__ import annotations

import json
import math
from hashlib import sha256
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except ModuleNotFoundError:  # Data preparation remains usable without TensorFlow.
    tf = None
    keras = None
    layers = None

from ..sequence.fasta_utils import AMINO_ACIDS, encode_sequences, normalize_sequence
from ..sequence.similarity_groups import kmer_jaccard_groups


DEFAULT_SPECIES = ("EC", "EF", "ES", "KP", "PA", "SA")
STANDARD_AA = frozenset(AMINO_ACIDS)


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if keras is not None:

    @keras.utils.register_keras_serializable(package="amp_iterative_gen")
    class ZeroPadEmbedding(layers.Embedding):
        """Embedding whose padding token is guaranteed to remain the zero vector."""

        def call(self, inputs):
            embedded = super().call(inputs)
            valid = tf.cast(tf.not_equal(inputs, 0), embedded.dtype)
            return embedded * valid[..., tf.newaxis]


    @keras.utils.register_keras_serializable(package="amp_iterative_gen")
    class MaskedGlobalMaxPooling1D(layers.Layer):
        """Max pool valid residues only, excluding right-padding positions."""

        def call(self, inputs):
            values, tokens = inputs
            valid = tf.not_equal(tokens, 0)[..., tf.newaxis]
            floor = tf.cast(-1e9, values.dtype)
            return tf.reduce_max(tf.where(valid, values, floor), axis=1)

        def compute_output_shape(self, input_shape):
            return input_shape[0][0], input_shape[0][2]

else:  # Keep names importable for data-only use without TensorFlow.
    ZeroPadEmbedding = None
    MaskedGlobalMaxPooling1D = None


def _require_tensorflow() -> None:
    if tf is None or keras is None or layers is None:
        raise ModuleNotFoundError(
            "TensorFlow is required for the MIC-CNN. Run this command in the conda "
            "environment 'iter'."
        )


def load_mic_dataset(
    data_dir: str | Path,
    species: Sequence[str] = DEFAULT_SPECIES,
    *,
    min_length: int = 1,
    max_length: int | None = None,
    drop_invalid: bool = False,
) -> pd.DataFrame:
    """Load and median-aggregate the six species-specific Activity tables.

    The returned ``Activity`` is kept on the scale present in the source files.
    A duplicate experimental pair ``(Sequence, Species)`` is reduced to its median,
    so repeated measurements cannot leak across dataset splits.
    """

    data_dir = Path(data_dir)
    frames: list[pd.DataFrame] = []
    invalid_rows: list[str] = []
    for species_id in species:
        csv_path = data_dir / f"{species_id}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Activity dataset was not found: {csv_path}")
        frame = pd.read_csv(csv_path)
        required = {"Sequence", "Activity"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")
        frame = frame.loc[:, ["Sequence", "Activity"]].copy()
        frame["Species"] = str(species_id)
        frame["Sequence"] = frame["Sequence"].astype(str).map(normalize_sequence)
        frame["Activity"] = pd.to_numeric(frame["Activity"], errors="coerce")

        valid_sequence = frame["Sequence"].map(
            lambda value: bool(value) and set(value).issubset(STANDARD_AA)
        )
        valid_activity = np.isfinite(frame["Activity"].to_numpy(dtype=np.float64))
        valid_length = frame["Sequence"].str.len().ge(int(min_length))
        if max_length is not None:
            valid_length &= frame["Sequence"].str.len().le(int(max_length))
        valid = valid_sequence & valid_activity & valid_length
        if not bool(valid.all()):
            invalid_count = int((~valid).sum())
            invalid_rows.append(f"{species_id}: {invalid_count}")
            if not drop_invalid:
                continue
            frame = frame.loc[valid]
        frames.append(frame)

    if invalid_rows and not drop_invalid:
        details = ", ".join(invalid_rows)
        raise ValueError(
            "Invalid Activity rows were found (non-canonical sequence, non-finite Activity, "
            f"or length outside [{min_length}, {max_length}]): {details}. Set "
            "drop_invalid=True to remove them explicitly."
        )
    if not frames:
        raise RuntimeError("No valid Activity records were loaded.")

    combined = pd.concat(frames, ignore_index=True)
    aggregated = (
        combined.groupby(["Sequence", "Species"], as_index=False, sort=True)["Activity"]
        .median()
        .sort_values(["Sequence", "Species"], kind="stable")
        .reset_index(drop=True)
    )
    aggregated["Length"] = aggregated["Sequence"].str.len().astype(np.int32)
    return aggregated.loc[:, ["Sequence", "Species", "Activity", "Length"]]


def grouped_sequence_split(
    frame: pd.DataFrame,
    *,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 17,
    similarity_kmer_size: int = 3,
    similarity_jaccard_threshold: float = 0.5,
) -> dict[str, pd.DataFrame]:
    """Split whole sequence-similarity components without cross-split leakage."""

    fractions = np.asarray(
        [train_fraction, validation_fraction, test_fraction], dtype=np.float64
    )
    if np.any(fractions <= 0.0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("train/validation/test fractions must be positive and sum to 1.")
    sequences = np.asarray(sorted(frame["Sequence"].astype(str).unique()), dtype=object)
    if len(sequences) < 3:
        raise ValueError("At least three unique sequences are needed for a grouped split.")
    grouping = kmer_jaccard_groups(
        sequences,
        kmer_size=similarity_kmer_size,
        jaccard_threshold=similarity_jaccard_threshold,
    )
    if grouping.group_count < 3:
        raise ValueError(
            "Sequence similarities form fewer than three groups; a three-way split "
            "cannot be created without leakage."
        )

    split_names = ("train", "validation", "test")
    targets = fractions * len(sequences)
    group_ids, group_sizes = np.unique(grouping.labels, return_counts=True)
    sequence_to_group = dict(zip(sequences.tolist(), grouping.labels.tolist()))
    observed_species = set(frame["Species"].astype(str))
    assigned_base = frame.copy()
    assigned_base["SimilarityGroup"] = assigned_base["Sequence"].map(
        sequence_to_group
    )
    species_group_counts = assigned_base.groupby("Species")[
        "SimilarityGroup"
    ].nunique()
    insufficient_species = sorted(
        str(species)
        for species, count in species_group_counts.items()
        if int(count) < 3
    )
    if insufficient_species:
        raise ValueError(
            "Every species must occur in at least three similarity groups; "
            f"insufficient species: {insufficient_species}."
        )
    for attempt in range(64):
        rng = np.random.default_rng(seed + attempt)
        tie_breakers = rng.random(len(group_ids))
        order = sorted(
            range(len(group_ids)),
            key=lambda index: (-int(group_sizes[index]), float(tie_breakers[index])),
        )
        assigned_sizes = np.zeros(3, dtype=np.float64)
        group_to_split: dict[int, str] = {}
        for group_index in order:
            deficits = (targets - assigned_sizes) / targets
            best = np.flatnonzero(np.isclose(deficits, deficits.max()))
            split_index = int(rng.choice(best))
            group_id = int(group_ids[group_index])
            group_to_split[group_id] = split_names[split_index]
            assigned_sizes[split_index] += int(group_sizes[group_index])

        assigned = assigned_base.copy()
        assigned["Split"] = assigned["SimilarityGroup"].map(group_to_split)
        splits = {
            name: assigned.loc[assigned["Split"] == name].reset_index(drop=True)
            for name in split_names
        }
        if any(split.empty for split in splits.values()):
            continue
        if all(
            set(split["Species"].astype(str)) == observed_species
            for split in splits.values()
        ):
            metadata = {
                "group_count": grouping.group_count,
                "max_group_size": grouping.max_group_size,
                "candidate_pairs": grouping.candidate_pairs,
            }
            for split in splits.values():
                split.attrs["similarity_grouping"] = metadata
            return splits
    raise ValueError(
        "Could not create similarity-group splits containing every observed species."
    )


def species_sample_weights(
    species_values: Iterable[str], species: Sequence[str] = DEFAULT_SPECIES
) -> np.ndarray:
    """Return inverse-frequency weights, normalized to mean one."""

    values = np.asarray(list(species_values), dtype=object)
    if values.size == 0:
        return np.empty(0, dtype=np.float32)
    counts = {name: int(np.count_nonzero(values == name)) for name in species}
    unknown = sorted(set(values).difference(species))
    if unknown:
        raise ValueError(f"Unknown species IDs: {unknown}")
    if any(count == 0 for count in counts.values()):
        missing = [name for name, count in counts.items() if count == 0]
        raise ValueError(f"Training split has no examples for species: {missing}")
    raw = np.asarray([1.0 / counts[str(name)] for name in values], dtype=np.float64)
    return (raw / raw.mean()).astype(np.float32)


def encode_mic_frame(
    frame: pd.DataFrame,
    *,
    max_length: int,
    species_to_id: Mapping[str, int],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    unknown = sorted(set(frame["Species"]).difference(species_to_id))
    if unknown:
        raise ValueError(f"Unknown species IDs: {unknown}")
    too_long = frame.loc[frame["Sequence"].str.len() > max_length, "Sequence"]
    if not too_long.empty:
        raise ValueError(
            f"Found {len(too_long)} Activity-table sequences longer than "
            f"model max_length={max_length}."
        )
    tokens = encode_sequences(frame["Sequence"].tolist(), max_length=max_length)
    species_ids = frame["Species"].map(species_to_id).to_numpy(dtype=np.int32)
    targets = frame["Activity"].to_numpy(dtype=np.float32)
    return {"tokens": tokens, "species_id": species_ids}, targets


def build_species_conditioned_mic_cnn(
    *,
    max_length: int,
    num_species: int = len(DEFAULT_SPECIES),
    aa_embedding_dim: int = 32,
    species_embedding_dim: int = 8,
    conv_filters: int = 96,
    kernel_sizes: Sequence[int] = (3, 5, 7),
    dense_units: int = 128,
    dropout: float = 0.2,
):
    """Build a shared sequence CNN conditioned on one species ID.

    One pair ``(peptide, species_id)`` produces one source-scale Activity value.
    Multiple convolution widths capture short motifs without creating six separate
    species heads.
    """

    _require_tensorflow()
    if max_length < max(kernel_sizes):
        raise ValueError("max_length must be at least the largest convolution kernel.")
    if num_species < 1:
        raise ValueError("num_species must be positive.")

    token_input = keras.Input(shape=(max_length,), dtype="int32", name="tokens")
    species_input = keras.Input(shape=(), dtype="int32", name="species_id")
    embedded = ZeroPadEmbedding(
        input_dim=len(AMINO_ACIDS) + 1,
        output_dim=aa_embedding_dim,
        name="aa_embedding",
    )(token_input)
    branches = []
    for kernel_size in kernel_sizes:
        branch = layers.Conv1D(
            conv_filters,
            int(kernel_size),
            padding="same",
            activation="gelu",
            name=f"motif_conv_k{kernel_size}",
        )(embedded)
        branch = MaskedGlobalMaxPooling1D(name=f"motif_pool_k{kernel_size}")(
            [branch, token_input]
        )
        branches.append(branch)
    sequence_features = (
        branches[0]
        if len(branches) == 1
        else layers.Concatenate(name="multi_scale_motifs")(branches)
    )
    species_features = layers.Embedding(
        input_dim=num_species,
        output_dim=species_embedding_dim,
        name="species_embedding",
    )(species_input)
    joined = layers.Concatenate(name="sequence_species_features")(
        [sequence_features, species_features]
    )
    joined = layers.Dense(dense_units, activation="gelu", name="regression_dense")(joined)
    joined = layers.Dropout(dropout, name="regression_dropout")(joined)
    joined = layers.Dense(max(16, dense_units // 2), activation="gelu", name="regression_dense_2")(
        joined
    )
    output = layers.Dense(1, name="pmic")(joined)
    return keras.Model(
        inputs={"tokens": token_input, "species_id": species_input},
        outputs=output,
        name="species_conditioned_mic_cnn",
    )


def compute_species_statistics(
    frame: pd.DataFrame, species: Sequence[str] = DEFAULT_SPECIES
) -> tuple[np.ndarray, np.ndarray]:
    means: list[float] = []
    standard_deviations: list[float] = []
    for species_id in species:
        values = frame.loc[frame["Species"] == species_id, "Activity"].to_numpy(
            dtype=np.float64
        )
        if values.size == 0:
            raise ValueError(f"No training values are available for species {species_id}.")
        mean = float(values.mean())
        standard_deviation = float(values.std(ddof=0))
        means.append(mean)
        standard_deviations.append(standard_deviation if standard_deviation > 1e-8 else 1.0)
    return np.asarray(means, dtype=np.float64), np.asarray(
        standard_deviations, dtype=np.float64
    )


def aggregate_broad_spectrum(
    pmic: np.ndarray,
    species_means: Sequence[float],
    species_standard_deviations: Sequence[float],
    *,
    mean_weight: float = 0.7,
    weakest_weight: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize species predictions and calculate the broad-spectrum objective.

    Larger source Activity values represent stronger predicted activity. The weakest
    component is therefore the minimum species z-score. NSGA-II minimizes
    ``F1 = -broad_spectrum_score``.
    """

    matrix = np.asarray(pmic, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("pmic must be a two-dimensional [candidate, species] matrix.")
    means = np.asarray(species_means, dtype=np.float64)
    scales = np.asarray(species_standard_deviations, dtype=np.float64)
    if matrix.shape[1] != len(means) or len(means) != len(scales):
        raise ValueError("Species statistics do not match the Activity matrix width.")
    if np.any(~np.isfinite(matrix)) or np.any(~np.isfinite(means)):
        raise ValueError("Activity predictions and statistics must be finite.")
    if np.any(~np.isfinite(scales)) or np.any(scales <= 0.0):
        raise ValueError("Species standard deviations must be finite and positive.")
    if not math.isclose(mean_weight + weakest_weight, 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("mean_weight and weakest_weight must sum to 1.")
    z_scores = (matrix - means[None, :]) / scales[None, :]
    broad_score = mean_weight * z_scores.mean(axis=1) + weakest_weight * z_scores.min(axis=1)
    return z_scores.astype(np.float32), broad_score.astype(np.float32), (-broad_score).astype(
        np.float32
    )


@dataclass(frozen=True)
class MICPrediction:
    species: tuple[str, ...]
    pmic: np.ndarray
    z_pmic: np.ndarray
    broad_spectrum_score: np.ndarray
    f1_mic: np.ndarray


class MICPredictor:
    """Load a trained MIC-CNN bundle and score all configured species in one batch."""

    def __init__(self, model, metadata: Mapping[str, object]):
        self.model = model
        self.metadata = dict(metadata)
        self.species = tuple(str(value) for value in self.metadata["species"])
        self.species_to_id = {name: index for index, name in enumerate(self.species)}
        self.max_length = int(self.metadata["max_length"])
        statistics = self.metadata["species_statistics"]
        if not isinstance(statistics, Mapping):
            raise ValueError("metadata.species_statistics must be a mapping.")
        self.species_means = np.asarray(
            [statistics[name]["mean"] for name in self.species], dtype=np.float64
        )
        self.species_standard_deviations = np.asarray(
            [statistics[name]["std"] for name in self.species], dtype=np.float64
        )
        aggregation = self.metadata.get("broad_spectrum_aggregation", {})
        self.mean_weight = float(aggregation.get("mean_weight", 0.7))
        self.weakest_weight = float(aggregation.get("weakest_weight", 0.3))

    @classmethod
    def from_directory(cls, directory: str | Path) -> "MICPredictor":
        _require_tensorflow()
        directory = Path(directory)
        model_path = directory / "mic_cnn.keras"
        metadata_path = directory / "metadata.json"
        if not model_path.is_file():
            raise FileNotFoundError(f"MIC-CNN model was not found: {model_path}")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"MIC-CNN metadata was not found: {metadata_path}")
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        model = keras.models.load_model(model_path, compile=False)
        return cls(model, metadata)

    def predict(self, sequences: Sequence[str], *, batch_size: int = 512) -> MICPrediction:
        normalized = [normalize_sequence(value) for value in sequences]
        for sequence in normalized:
            if not sequence or not set(sequence).issubset(STANDARD_AA):
                raise ValueError(f"MIC-CNN received a non-canonical sequence: {sequence!r}")
            if len(sequence) > self.max_length:
                raise ValueError(
                    f"Sequence length {len(sequence)} exceeds MIC-CNN max_length={self.max_length}."
                )
        if not normalized:
            empty_matrix = np.empty((0, len(self.species)), dtype=np.float32)
            empty_vector = np.empty(0, dtype=np.float32)
            return MICPrediction(
                self.species, empty_matrix, empty_matrix.copy(), empty_vector, empty_vector.copy()
            )

        species_count = len(self.species)
        expanded_sequences = [sequence for sequence in normalized for _ in self.species]
        tokens = encode_sequences(expanded_sequences, max_length=self.max_length)
        species_ids = np.tile(np.arange(species_count, dtype=np.int32), len(normalized))
        raw = self.model.predict(
            {"tokens": tokens, "species_id": species_ids},
            batch_size=int(batch_size),
            verbose=0,
        )
        pmic = np.asarray(raw, dtype=np.float32).reshape(len(normalized), species_count)
        z_pmic, broad_score, f1_mic = aggregate_broad_spectrum(
            pmic,
            self.species_means,
            self.species_standard_deviations,
            mean_weight=self.mean_weight,
            weakest_weight=self.weakest_weight,
        )
        return MICPrediction(self.species, pmic, z_pmic, broad_score, f1_mic)


class SpeciesConditionedMICPredictor:
    """Path-based adapter used by the iterative NSGA-II evaluator.

    ``predict`` intentionally returns a dictionary so the objective pipeline can
    serialize or cache every component without depending on this module's
    dataclass type.
    """

    def __init__(self, model_path: str | Path, metadata_path: str | Path):
        _require_tensorflow()
        model_path = Path(model_path).expanduser().resolve()
        metadata_path = Path(metadata_path).expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"MIC-CNN model was not found: {model_path}")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"MIC-CNN metadata was not found: {metadata_path}")
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        self._predictor = MICPredictor(
            keras.models.load_model(model_path, compile=False), metadata
        )
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.species_order = self._predictor.species
        self.max_length = self._predictor.max_length
        self.cache_signature = {
            "adapter_source_sha256": _sha256_file(Path(__file__).resolve()),
            "model_sha256": _sha256_file(model_path),
            "metadata_sha256": _sha256_file(metadata_path),
            "species_order": self.species_order,
            "max_length": self.max_length,
            "runtime_versions": {
                "tensorflow": str(tf.__version__),
                "keras": str(keras.__version__),
                "numpy": str(np.__version__),
            },
        }

    def predict(self, sequences: Sequence[str], *, batch_size: int = 512) -> dict[str, object]:
        result = self._predictor.predict(sequences, batch_size=batch_size)
        return {
            "species_order": result.species,
            "pMIC_by_species": result.pmic,
            "z_pMIC_by_species": result.z_pmic,
            "broad_score": result.broad_spectrum_score,
            "F1": result.f1_mic,
        }
