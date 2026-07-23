"""Differentiable sequence predictor for antimicrobial activity and HC50.

The model accepts amino-acid probability matrices instead of sampled tokens.
Consequently, a frozen predictor can pass property gradients through the VAE
Decoder while still evaluating ordinary peptide strings with one-hot inputs.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from ..sequence.fasta_utils import (
    VOCAB_SIZE,
    encode_sequences,
    is_standard_sequence,
    normalize_sequence,
)
from ..sequence.similarity_groups import kmer_jaccard_groups
from ..vae.seq_vae import MaskedMeanPooling, TransformerBlock


DEFAULT_SPECIES = ("EC", "EF", "ES", "KP", "PA", "SA")
HC50_TASK = "HC50"


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@keras.utils.register_keras_serializable(package="amp_iterative_gen")
class ExpectedTokenEmbedding(layers.Layer):
    """Embed a categorical distribution by its expected token embedding."""

    def __init__(
        self,
        max_length: int,
        model_dim: int,
        vocab_size: int = VOCAB_SIZE,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.max_length = int(max_length)
        self.model_dim = int(model_dim)
        self.vocab_size = int(vocab_size)
        self.token_embedding = self.add_weight(
            name="token_embedding",
            shape=(self.vocab_size, self.model_dim),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.position_embedding = layers.Embedding(
            self.max_length,
            self.model_dim,
            name="position_embedding",
        )

    def build(self, input_shape: tuple[int | None, ...]) -> None:
        """Build the nested position embedding before model serialization."""

        self.position_embedding.build((self.max_length,))
        super().build(input_shape)

    def call(self, probabilities: tf.Tensor) -> tf.Tensor:
        positions = tf.range(tf.shape(probabilities)[1])
        expected = tf.linalg.matmul(probabilities, self.token_embedding)
        return expected + self.position_embedding(positions)

    def get_config(self) -> dict[str, object]:
        return {
            **super().get_config(),
            "max_length": self.max_length,
            "model_dim": self.model_dim,
            "vocab_size": self.vocab_size,
        }


@keras.utils.register_keras_serializable(package="amp_iterative_gen")
class LengthMask(layers.Layer):
    """Create a Boolean sequence mask from explicit peptide lengths."""

    def __init__(self, max_length: int, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.max_length = int(max_length)

    def call(self, lengths: tf.Tensor) -> tf.Tensor:
        return tf.sequence_mask(lengths, maxlen=self.max_length)

    def get_config(self) -> dict[str, object]:
        return {**super().get_config(), "max_length": self.max_length}


def build_property_model(
    *,
    max_length: int,
    task_count: int,
    model_dim: int = 64,
    num_heads: int = 4,
    feed_forward_dim: int = 128,
    transformer_blocks: int = 2,
    dense_units: int = 128,
    dropout: float = 0.10,
) -> keras.Model:
    """Build the shared soft-sequence Transformer and property heads."""

    if max_length < 1 or task_count < 2:
        raise ValueError("max_length must be positive and task_count at least two.")
    probabilities = keras.Input(
        shape=(max_length, VOCAB_SIZE),
        dtype="float32",
        name="amino_acid_probabilities",
    )
    lengths = keras.Input(shape=(), dtype="int32", name="sequence_lengths")
    mask = LengthMask(max_length, name="length_mask")(lengths)
    states = ExpectedTokenEmbedding(
        max_length,
        model_dim,
        name="expected_token_embedding",
    )(probabilities)
    states = layers.Dropout(dropout, name="embedding_dropout")(states)
    for index in range(transformer_blocks):
        states = TransformerBlock(
            model_dim,
            num_heads,
            feed_forward_dim,
            dropout,
            name=f"property_transformer_{index + 1}",
        )(states, mask=mask)
    pooled = MaskedMeanPooling(name="property_pooling")(states, mask=mask)
    pooled = layers.LayerNormalization(
        epsilon=1e-6,
        name="property_output_norm",
    )(pooled)
    pooled = layers.Dense(dense_units, activation="gelu", name="shared_dense")(
        pooled
    )
    pooled = layers.Dropout(dropout, name="shared_dropout")(pooled)
    outputs = layers.Dense(task_count, name="standardized_properties")(pooled)
    return keras.Model(
        [probabilities, lengths],
        outputs,
        name="differentiable_sequence_property_predictor",
    )


def _load_activity_rows(
    data_dir: Path,
    species: Sequence[str],
    *,
    max_length: int,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for species_name in species:
        path = data_dir / f"{species_name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Activity dataset was not found: {path}")
        frame = pd.read_csv(path)
        missing = {"Sequence", "Activity"}.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frame = frame.loc[:, ["Sequence", "Activity"]].copy()
        frame["Sequence"] = frame["Sequence"].astype(str).map(normalize_sequence)
        frame["Value"] = pd.to_numeric(frame["Activity"], errors="coerce")
        frame["Task"] = str(species_name)
        frames.append(frame.loc[:, ["Sequence", "Task", "Value"]])
    combined = pd.concat(frames, ignore_index=True)
    valid = (
        combined["Sequence"].map(is_standard_sequence)
        & combined["Sequence"].str.len().between(1, max_length)
        & np.isfinite(combined["Value"].to_numpy(dtype=np.float64))
    )
    if not bool(valid.all()):
        raise ValueError(
            f"Activity data contain {int((~valid).sum())} invalid rows."
        )
    return (
        combined.groupby(["Sequence", "Task"], as_index=False, sort=True)["Value"]
        .median()
        .reset_index(drop=True)
    )


def _load_hc50_rows(paths: Sequence[Path], *, max_length: int) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"HC50 dataset was not found: {path}")
        frame = pd.read_csv(path)
        missing = {"SEQUENCE", "μM"}.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        selected = frame.loc[:, ["SEQUENCE", "μM"]].copy()
        selected["Sequence"] = selected["SEQUENCE"].astype(str).map(
            normalize_sequence
        )
        selected["HC50_uM"] = pd.to_numeric(selected["μM"], errors="coerce")
        frames.append(selected.loc[:, ["Sequence", "HC50_uM"]])
    combined = pd.concat(frames, ignore_index=True)
    hc50 = combined["HC50_uM"].to_numpy(dtype=np.float64)
    valid = (
        combined["Sequence"].map(is_standard_sequence)
        & combined["Sequence"].str.len().between(1, max_length)
        & np.isfinite(hc50)
        & (hc50 > 0.0)
    )
    if not bool(valid.all()):
        raise ValueError(f"HC50 data contain {int((~valid).sum())} invalid rows.")
    combined["Task"] = HC50_TASK
    combined["Value"] = np.log10(combined["HC50_uM"].to_numpy(dtype=np.float64))
    return (
        combined.groupby(["Sequence", "Task"], as_index=False, sort=True)["Value"]
        .median()
        .reset_index(drop=True)
    )


def load_property_rows(
    *,
    activity_data_dir: str | Path,
    hc50_paths: Sequence[str | Path],
    species: Sequence[str] = DEFAULT_SPECIES,
    max_length: int = 60,
) -> pd.DataFrame:
    """Load median-aggregated experimental labels in long-table form."""

    if len(species) != len(set(species)):
        raise ValueError("species contains duplicate identifiers.")
    activity = _load_activity_rows(
        Path(activity_data_dir),
        species,
        max_length=max_length,
    )
    hc50 = _load_hc50_rows(
        [Path(path) for path in hc50_paths],
        max_length=max_length,
    )
    return pd.concat([activity, hc50], ignore_index=True)


def similarity_group_split(
    rows: pd.DataFrame,
    *,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
    kmer_size: int,
    jaccard_threshold: float,
) -> dict[str, pd.DataFrame]:
    """Split complete similarity components while retaining every task."""

    fractions = np.asarray(
        [train_fraction, validation_fraction, test_fraction],
        dtype=np.float64,
    )
    if np.any(fractions <= 0.0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("Split fractions must be positive and sum to one.")
    sequences = np.asarray(sorted(rows["Sequence"].unique()), dtype=object)
    grouping = kmer_jaccard_groups(
        sequences,
        kmer_size=kmer_size,
        jaccard_threshold=jaccard_threshold,
    )
    if grouping.group_count < 3:
        raise ValueError("At least three similarity groups are required.")
    sequence_to_group = dict(zip(sequences.tolist(), grouping.labels.tolist()))
    assigned_base = rows.copy()
    assigned_base["SimilarityGroup"] = assigned_base["Sequence"].map(
        sequence_to_group
    )
    split_names = ("train", "validation", "test")
    targets = fractions * len(sequences)
    group_ids, group_sizes = np.unique(grouping.labels, return_counts=True)
    all_tasks = set(rows["Task"].astype(str))
    for attempt in range(128):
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
            candidates = np.flatnonzero(np.isclose(deficits, deficits.max()))
            split_index = int(rng.choice(candidates))
            group_id = int(group_ids[group_index])
            group_to_split[group_id] = split_names[split_index]
            assigned_sizes[split_index] += int(group_sizes[group_index])
        assigned = assigned_base.copy()
        assigned["Split"] = assigned["SimilarityGroup"].map(group_to_split)
        splits = {
            name: assigned.loc[assigned["Split"] == name].reset_index(drop=True)
            for name in split_names
        }
        if any(frame.empty for frame in splits.values()):
            continue
        if all(set(frame["Task"].astype(str)) == all_tasks for frame in splits.values()):
            for frame in splits.values():
                frame.attrs["similarity_grouping"] = {
                    "candidate_pairs": grouping.candidate_pairs,
                    "group_count": grouping.group_count,
                    "max_group_size": grouping.max_group_size,
                    "attempt": attempt,
                }
            return splits
    raise RuntimeError(
        "Could not create similarity-independent splits containing every target."
    )


def property_matrix(
    rows: pd.DataFrame,
    task_names: Sequence[str],
) -> tuple[list[str], np.ndarray]:
    """Convert long experimental rows to one sparse target row per sequence."""

    table = rows.pivot(index="Sequence", columns="Task", values="Value")
    table = table.reindex(columns=list(task_names))
    return table.index.astype(str).tolist(), table.to_numpy(dtype=np.float32)


def standardization_statistics(
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-target mean and scale from finite training labels only."""

    values = np.asarray(targets, dtype=np.float64)
    means = np.nanmean(values, axis=0)
    scales = np.nanstd(values, axis=0)
    if not np.all(np.isfinite(means)):
        raise ValueError("Every property target needs at least one training label.")
    scales = np.where(np.isfinite(scales) & (scales > 1e-8), scales, 1.0)
    return means.astype(np.float32), scales.astype(np.float32)


def standardize_targets(
    targets: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return zero-filled standardized values and an observation mask."""

    values = np.asarray(targets, dtype=np.float32)
    mask = np.isfinite(values).astype(np.float32)
    safe_values = np.where(np.isfinite(values), values, means)
    standardized = (safe_values - means) / scales
    return standardized.astype(np.float32), mask


def masked_task_huber(
    targets: tf.Tensor,
    predictions: tf.Tensor,
    mask: tf.Tensor,
    *,
    delta: float,
) -> tf.Tensor:
    """Average Huber loss per task so large datasets do not dominate."""

    residual = predictions - targets
    absolute = tf.abs(residual)
    delta_tensor = tf.cast(delta, residual.dtype)
    errors = tf.where(
        absolute <= delta_tensor,
        0.5 * tf.square(residual),
        delta_tensor * (absolute - 0.5 * delta_tensor),
    )
    counts = tf.reduce_sum(mask, axis=0)
    per_task = tf.reduce_sum(errors * mask, axis=0) / tf.maximum(counts, 1.0)
    active = tf.cast(counts > 0.0, per_task.dtype)
    return tf.reduce_sum(per_task * active) / tf.maximum(tf.reduce_sum(active), 1.0)


def one_hot_inputs(sequences: Sequence[str], max_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Encode ordinary sequences for the soft-input property model."""

    normalized = [normalize_sequence(sequence) for sequence in sequences]
    if any(not is_standard_sequence(sequence) for sequence in normalized):
        raise ValueError("All property-model sequences must use canonical amino acids.")
    if any(len(sequence) > max_length for sequence in normalized):
        raise ValueError("At least one sequence exceeds property-model max_length.")
    tokens = encode_sequences(normalized, max_length=max_length)
    probabilities = tf.one_hot(tokens, VOCAB_SIZE, dtype=tf.float32).numpy()
    lengths = np.asarray([len(sequence) for sequence in normalized], dtype=np.int32)
    return probabilities, lengths


def regression_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float | int | None]:
    """Return scale-aware regression and ranking metrics."""

    target = np.asarray(targets, dtype=np.float64).reshape(-1)
    prediction = np.asarray(predictions, dtype=np.float64).reshape(-1)
    if target.shape != prediction.shape:
        raise ValueError("Target and prediction shapes do not match.")
    if not len(target):
        return {
            "n": 0,
            "mae": None,
            "rmse": None,
            "pearson_r": None,
            "spearman_r": None,
        }
    residual = prediction - target
    pearson: float | None = None
    spearman: float | None = None
    if len(target) >= 2 and target.std() > 0.0 and prediction.std() > 0.0:
        pearson_value = float(np.corrcoef(target, prediction)[0, 1])
        target_rank = pd.Series(target).rank(method="average").to_numpy()
        prediction_rank = pd.Series(prediction).rank(method="average").to_numpy()
        spearman_value = float(np.corrcoef(target_rank, prediction_rank)[0, 1])
        pearson = pearson_value if math.isfinite(pearson_value) else None
        spearman = spearman_value if math.isfinite(spearman_value) else None
    return {
        "n": int(len(target)),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "pearson_r": pearson,
        "spearman_r": spearman,
    }


@dataclass(frozen=True)
class PropertyPrediction:
    """Two-objective predictions aligned with one sequence batch."""

    species: tuple[str, ...]
    activity_by_species: np.ndarray
    standardized_activity_by_species: np.ndarray
    broad_activity_score: np.ndarray
    log10_hc50: np.ndarray
    hc50_um: np.ndarray
    standardized_log10_hc50: np.ndarray
    objectives: np.ndarray


class DifferentiablePropertyPredictor:
    """Load and apply the frozen experimental Activity/HC50 predictor."""

    def __init__(self, model_path: str | Path, metadata_path: str | Path) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        self.metadata_path = Path(metadata_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Property model was not found: {self.model_path}")
        if not self.metadata_path.is_file():
            raise FileNotFoundError(
                f"Property model metadata was not found: {self.metadata_path}"
            )
        with self.metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        self.species = tuple(str(value) for value in metadata["species_order"])
        self.task_names = tuple(str(value) for value in metadata["task_order"])
        if self.task_names != (*self.species, HC50_TASK):
            raise ValueError("Property metadata task order is inconsistent.")
        self.max_length = int(metadata["max_length"])
        normalization = metadata["normalization"]
        self.means = np.asarray(normalization["mean"], dtype=np.float32)
        self.scales = np.asarray(normalization["std"], dtype=np.float32)
        if self.means.shape != (len(self.task_names),) or self.scales.shape != (
            len(self.task_names),
        ):
            raise ValueError("Property normalization metadata have the wrong shape.")
        aggregation = metadata["broad_spectrum_aggregation"]
        self.mean_weight = float(aggregation["mean_weight"])
        self.weakest_weight = float(aggregation["weakest_weight"])
        self.model = keras.models.load_model(self.model_path, compile=False)
        self.model.trainable = False
        self.cache_signature = {
            "adapter_source_sha256": _sha256_file(Path(__file__).resolve()),
            "model_sha256": _sha256_file(self.model_path),
            "metadata_sha256": _sha256_file(self.metadata_path),
            "task_order": self.task_names,
            "max_length": self.max_length,
            "runtime_versions": {
                "tensorflow": str(tf.__version__),
                "keras": str(keras.__version__),
                "numpy": str(np.__version__),
            },
        }

    def standardized_predictions(
        self,
        probabilities: tf.Tensor,
        lengths: tf.Tensor,
    ) -> tf.Tensor:
        """Predict standardized targets without breaking the gradient path."""

        return self.model([probabilities, lengths], training=False)

    def guidance_objectives(
        self,
        probabilities: tf.Tensor,
        lengths: tf.Tensor,
    ) -> tf.Tensor:
        """Return standardized minimization objectives for gradient guidance."""

        predictions = self.standardized_predictions(probabilities, lengths)
        activity = predictions[:, : len(self.species)]
        broad = self.mean_weight * tf.reduce_mean(activity, axis=1)
        broad += self.weakest_weight * tf.reduce_min(activity, axis=1)
        hc50 = predictions[:, -1]
        return tf.stack([-broad, -hc50], axis=1)

    def predict(
        self,
        sequences: Sequence[str],
        *,
        batch_size: int = 512,
    ) -> PropertyPrediction:
        normalized = tuple(normalize_sequence(sequence) for sequence in sequences)
        if not normalized:
            empty_species = np.empty((0, len(self.species)), dtype=np.float32)
            empty = np.empty(0, dtype=np.float32)
            return PropertyPrediction(
                self.species,
                empty_species,
                empty_species,
                empty,
                empty,
                empty,
                empty,
                np.empty((0, 2), dtype=np.float32),
            )
        probabilities, lengths = one_hot_inputs(normalized, self.max_length)
        standardized = np.asarray(
            self.model.predict(
                [probabilities, lengths],
                batch_size=batch_size,
                verbose=0,
            ),
            dtype=np.float32,
        )
        expected_shape = (len(normalized), len(self.task_names))
        if standardized.shape != expected_shape or not np.all(
            np.isfinite(standardized)
        ):
            raise RuntimeError("Property model returned invalid predictions.")
        activity_z = standardized[:, : len(self.species)]
        activity = (
            activity_z * self.scales[: len(self.species)]
            + self.means[: len(self.species)]
        )
        broad = self.mean_weight * activity_z.mean(axis=1)
        broad += self.weakest_weight * activity_z.min(axis=1)
        hc50_z = standardized[:, -1]
        log10_hc50 = hc50_z * self.scales[-1] + self.means[-1]
        hc50_um = np.power(10.0, np.clip(log10_hc50, -8.0, 8.0))
        objectives = np.column_stack((-broad, -log10_hc50)).astype(np.float32)
        return PropertyPrediction(
            self.species,
            activity.astype(np.float32),
            activity_z.astype(np.float32),
            broad.astype(np.float32),
            log10_hc50.astype(np.float32),
            hc50_um.astype(np.float32),
            hc50_z.astype(np.float32),
            objectives,
        )


__all__ = [
    "DEFAULT_SPECIES",
    "DifferentiablePropertyPredictor",
    "ExpectedTokenEmbedding",
    "HC50_TASK",
    "LengthMask",
    "PropertyPrediction",
    "build_property_model",
    "load_property_rows",
    "masked_task_huber",
    "one_hot_inputs",
    "property_matrix",
    "regression_metrics",
    "similarity_group_split",
    "standardization_statistics",
    "standardize_targets",
]
