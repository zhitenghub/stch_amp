"""Differentiable MIC and HC50 sequence predictors.

The MIC model conditions one shared peptide encoder on the bacterial species.
The HC50 model uses an independent peptide encoder plus differentiable
physicochemical features. Both models accept amino-acid probability matrices,
so their gradients can pass through the VAE Decoder.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from ..sequence.fasta_utils import (
    AMINO_ACIDS,
    VOCAB_SIZE,
    encode_sequences,
    is_standard_sequence,
    normalize_sequence,
)
from ..sequence.similarity_groups import kmer_jaccard_groups
from ..vae.seq_vae import MaskedMeanPooling, TransformerBlock


DEFAULT_SPECIES = ("EC", "EF", "ES", "KP", "PA", "SA")


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@keras.utils.register_keras_serializable(package="amp_iterative_gen")
class ExpectedTokenEmbedding(layers.Layer):
    """Embed an amino-acid probability distribution."""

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
    """Create a Boolean mask from explicit peptide lengths."""

    def __init__(self, max_length: int, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.max_length = int(max_length)

    def call(self, lengths: tf.Tensor) -> tf.Tensor:
        return tf.sequence_mask(lengths, maxlen=self.max_length)

    def get_config(self) -> dict[str, object]:
        return {**super().get_config(), "max_length": self.max_length}


@keras.utils.register_keras_serializable(package="amp_iterative_gen")
class SoftPhysicochemicalFeatures(layers.Layer):
    """Calculate simple differentiable peptide descriptors."""

    _HYDROPHOBICITY = {
        "A": 1.8,
        "C": 2.5,
        "D": -3.5,
        "E": -3.5,
        "F": 2.8,
        "G": -0.4,
        "H": -3.2,
        "I": 4.5,
        "K": -3.9,
        "L": 3.8,
        "M": 1.9,
        "N": -3.5,
        "P": -1.6,
        "Q": -3.5,
        "R": -4.5,
        "S": -0.8,
        "T": -0.7,
        "V": 4.2,
        "W": -0.9,
        "Y": -1.3,
    }
    _CHARGE = {
        "D": -1.0,
        "E": -1.0,
        "H": 0.1,
        "K": 1.0,
        "R": 1.0,
    }
    _HYDROPHOBIC = frozenset("ACFILMVWY")
    _AROMATIC = frozenset("FWY")
    _POSITIVE = frozenset("HKR")

    def __init__(self, max_length: int, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.max_length = int(max_length)

    @staticmethod
    def _property_vector(values: Mapping[str, float]) -> tf.Tensor:
        vector = [0.0, *(float(values.get(aa, 0.0)) for aa in AMINO_ACIDS)]
        return tf.constant(vector, dtype=tf.float32)

    def call(self, inputs: tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        probabilities, lengths = inputs
        dtype = probabilities.dtype
        mask = tf.sequence_mask(
            lengths,
            maxlen=self.max_length,
            dtype=dtype,
        )
        masked = probabilities * mask[:, :, None]
        denominator = tf.maximum(
            tf.cast(lengths[:, None], dtype),
            tf.constant(1.0, dtype=dtype),
        )
        composition = tf.reduce_sum(masked[:, :, 1:], axis=1) / denominator

        hydrophobicity = tf.cast(
            self._property_vector(self._HYDROPHOBICITY),
            dtype,
        )
        charge = tf.cast(self._property_vector(self._CHARGE), dtype)
        hydrophobic = tf.cast(
            self._property_vector({aa: 1.0 for aa in self._HYDROPHOBIC}),
            dtype,
        )
        aromatic = tf.cast(
            self._property_vector({aa: 1.0 for aa in self._AROMATIC}),
            dtype,
        )
        positive = tf.cast(
            self._property_vector({aa: 1.0 for aa in self._POSITIVE}),
            dtype,
        )

        expected_hydrophobicity = tf.linalg.matvec(masked, hydrophobicity)
        mean_hydrophobicity = (
            tf.reduce_sum(expected_hydrophobicity, axis=1, keepdims=True)
            / denominator
        )
        net_charge = tf.reduce_sum(
            tf.linalg.matvec(masked, charge),
            axis=1,
            keepdims=True,
        )
        hydrophobic_fraction = (
            tf.reduce_sum(tf.linalg.matvec(masked, hydrophobic), axis=1, keepdims=True)
            / denominator
        )
        aromatic_fraction = (
            tf.reduce_sum(tf.linalg.matvec(masked, aromatic), axis=1, keepdims=True)
            / denominator
        )
        positive_fraction = (
            tf.reduce_sum(tf.linalg.matvec(masked, positive), axis=1, keepdims=True)
            / denominator
        )

        angles = tf.cast(tf.range(self.max_length), dtype)
        angles *= tf.cast(math.radians(100.0), dtype)
        cosine = tf.reduce_sum(
            expected_hydrophobicity * tf.cos(angles)[None, :],
            axis=1,
            keepdims=True,
        )
        sine = tf.reduce_sum(
            expected_hydrophobicity * tf.sin(angles)[None, :],
            axis=1,
            keepdims=True,
        )
        hydrophobic_moment = tf.sqrt(cosine**2 + sine**2 + 1e-8) / denominator
        normalized_length = denominator / tf.cast(self.max_length, dtype)
        return tf.concat(
            [
                composition,
                mean_hydrophobicity,
                net_charge,
                hydrophobic_fraction,
                aromatic_fraction,
                positive_fraction,
                hydrophobic_moment,
                normalized_length,
            ],
            axis=1,
        )

    def get_config(self) -> dict[str, object]:
        return {**super().get_config(), "max_length": self.max_length}


def _sequence_representation(
    probabilities: keras.KerasTensor,
    lengths: keras.KerasTensor,
    *,
    prefix: str,
    max_length: int,
    model_dim: int,
    num_heads: int,
    feed_forward_dim: int,
    transformer_blocks: int,
    dropout: float,
) -> keras.KerasTensor:
    mask = LengthMask(max_length, name=f"{prefix}_length_mask")(lengths)
    states = ExpectedTokenEmbedding(
        max_length,
        model_dim,
        name=f"{prefix}_expected_embedding",
    )(probabilities)
    states = layers.Dropout(dropout, name=f"{prefix}_embedding_dropout")(states)
    for index in range(transformer_blocks):
        states = TransformerBlock(
            model_dim,
            num_heads,
            feed_forward_dim,
            dropout,
            name=f"{prefix}_transformer_{index + 1}",
        )(states, mask=mask)
    pooled = MaskedMeanPooling(name=f"{prefix}_pooling")(states, mask=mask)
    return layers.LayerNormalization(
        epsilon=1e-6,
        name=f"{prefix}_output_norm",
    )(pooled)


def build_mic_model(
    *,
    max_length: int,
    species_count: int,
    model_dim: int = 64,
    num_heads: int = 4,
    feed_forward_dim: int = 128,
    transformer_blocks: int = 2,
    species_embedding_dim: int = 16,
    dense_units: int = 128,
    dropout: float = 0.10,
) -> keras.Model:
    """Build a species-conditioned soft-sequence MIC regressor."""

    if max_length < 1 or species_count < 2:
        raise ValueError("max_length must be positive and species_count at least two.")
    probabilities = keras.Input(
        shape=(max_length, VOCAB_SIZE),
        dtype="float32",
        name="amino_acid_probabilities",
    )
    lengths = keras.Input(shape=(), dtype="int32", name="sequence_lengths")
    species = keras.Input(shape=(), dtype="int32", name="species_index")
    sequence_features = _sequence_representation(
        probabilities,
        lengths,
        prefix="mic",
        max_length=max_length,
        model_dim=model_dim,
        num_heads=num_heads,
        feed_forward_dim=feed_forward_dim,
        transformer_blocks=transformer_blocks,
        dropout=dropout,
    )
    species_features = layers.Embedding(
        species_count,
        species_embedding_dim,
        name="mic_species_embedding",
    )(species)
    combined = layers.Concatenate(name="mic_conditioned_features")(
        [sequence_features, species_features]
    )
    combined = layers.Dense(
        dense_units,
        activation="gelu",
        name="mic_dense",
    )(combined)
    combined = layers.Dropout(dropout, name="mic_dropout")(combined)
    output = layers.Dense(1, name="standardized_log10_mic")(combined)
    return keras.Model(
        [probabilities, lengths, species],
        output,
        name="species_conditioned_mic_predictor",
    )


def build_hc50_model(
    *,
    max_length: int,
    model_dim: int = 64,
    num_heads: int = 4,
    feed_forward_dim: int = 128,
    transformer_blocks: int = 2,
    dense_units: int = 128,
    dropout: float = 0.10,
) -> keras.Model:
    """Build an independent soft-sequence HC50 regressor."""

    if max_length < 1:
        raise ValueError("max_length must be positive.")
    probabilities = keras.Input(
        shape=(max_length, VOCAB_SIZE),
        dtype="float32",
        name="amino_acid_probabilities",
    )
    lengths = keras.Input(shape=(), dtype="int32", name="sequence_lengths")
    sequence_features = _sequence_representation(
        probabilities,
        lengths,
        prefix="hc50",
        max_length=max_length,
        model_dim=model_dim,
        num_heads=num_heads,
        feed_forward_dim=feed_forward_dim,
        transformer_blocks=transformer_blocks,
        dropout=dropout,
    )
    physicochemical = SoftPhysicochemicalFeatures(
        max_length,
        name="hc50_physicochemical_features",
    )((probabilities, lengths))
    combined = layers.Concatenate(name="hc50_combined_features")(
        [sequence_features, physicochemical]
    )
    combined = layers.Dense(
        dense_units,
        activation="gelu",
        name="hc50_dense",
    )(combined)
    combined = layers.Dropout(dropout, name="hc50_dropout")(combined)
    output = layers.Dense(1, name="standardized_log10_hc50")(combined)
    return keras.Model(
        [probabilities, lengths],
        output,
        name="physicochemical_hc50_predictor",
    )


def load_mic_rows(
    data_dir: str | Path,
    species: Sequence[str] = DEFAULT_SPECIES,
    *,
    max_length: int = 60,
) -> pd.DataFrame:
    """Load Activity=-log10(MIC_uM) tables as explicit MIC records."""

    if len(species) != len(set(species)):
        raise ValueError("species contains duplicate identifiers.")
    frames: list[pd.DataFrame] = []
    for species_name in species:
        path = Path(data_dir) / f"{species_name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"MIC dataset was not found: {path}")
        frame = pd.read_csv(path)
        missing = {"Sequence", "Activity"}.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        selected = frame.loc[:, ["Sequence", "Activity"]].copy()
        selected["Sequence"] = selected["Sequence"].astype(str).map(
            normalize_sequence
        )
        selected["Activity"] = pd.to_numeric(
            selected["Activity"],
            errors="coerce",
        )
        selected["Species"] = str(species_name)
        if "Database_ID" in frame:
            selected["Database_ID"] = frame["Database_ID"].fillna("").astype(str)
        else:
            selected["Database_ID"] = ""
        frames.append(selected)
    combined = pd.concat(frames, ignore_index=True)
    valid = (
        combined["Sequence"].map(is_standard_sequence)
        & combined["Sequence"].str.len().between(1, max_length)
        & np.isfinite(combined["Activity"].to_numpy(dtype=np.float64))
    )
    if not bool(valid.all()):
        raise ValueError(f"MIC data contain {int((~valid).sum())} invalid rows.")
    combined["Log10MIC_uM"] = -combined["Activity"].to_numpy(dtype=np.float64)
    combined["MIC_uM"] = np.power(10.0, combined["Log10MIC_uM"])
    if not np.all(np.isfinite(combined["MIC_uM"])) or bool(
        (combined["MIC_uM"] <= 0.0).any()
    ):
        raise ValueError("MIC conversion produced a non-positive or non-finite value.")
    grouped = (
        combined.groupby(["Sequence", "Species"], as_index=False, sort=True)
        .agg(
            Log10MIC_uM=("Log10MIC_uM", "median"),
            SourceRows=("Log10MIC_uM", "size"),
            Database_IDs=(
                "Database_ID",
                lambda values: ";".join(sorted(set(value for value in values if value))),
            ),
        )
        .reset_index(drop=True)
    )
    grouped["MIC_uM"] = np.power(10.0, grouped["Log10MIC_uM"])
    return grouped


def load_hc50_rows(
    path: str | Path,
    *,
    max_length: int = 60,
) -> pd.DataFrame:
    """Load one continuous HC50 table in micromolar units."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"HC50 dataset was not found: {source}")
    frame = pd.read_csv(source)
    missing = {"SEQUENCE", "μM"}.difference(frame.columns)
    if missing:
        raise ValueError(f"{source} is missing columns: {sorted(missing)}")
    rows = frame.loc[:, ["SEQUENCE", "μM"]].copy()
    rows["Sequence"] = rows["SEQUENCE"].astype(str).map(normalize_sequence)
    rows["HC50_uM"] = pd.to_numeric(rows["μM"], errors="coerce")
    hc50 = rows["HC50_uM"].to_numpy(dtype=np.float64)
    valid = (
        rows["Sequence"].map(is_standard_sequence)
        & rows["Sequence"].str.len().between(1, max_length)
        & np.isfinite(hc50)
        & (hc50 > 0.0)
    )
    if not bool(valid.all()):
        raise ValueError(f"HC50 data contain {int((~valid).sum())} invalid rows.")
    rows["Log10HC50_uM"] = np.log10(hc50)
    grouped = (
        rows.groupby("Sequence", as_index=False, sort=True)
        .agg(
            Log10HC50_uM=("Log10HC50_uM", "median"),
            SourceRows=("Log10HC50_uM", "size"),
        )
        .reset_index(drop=True)
    )
    grouped["HC50_uM"] = np.power(10.0, grouped["Log10HC50_uM"])
    return grouped


def similarity_group_split(
    rows: pd.DataFrame,
    *,
    fractions: Mapping[str, float],
    seed: int,
    kmer_size: int,
    jaccard_threshold: float,
    required_column: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Split complete sequence-similarity components."""

    names = tuple(str(name) for name in fractions)
    values = np.asarray([fractions[name] for name in names], dtype=np.float64)
    if len(names) < 2 or np.any(values <= 0.0) or not np.isclose(values.sum(), 1.0):
        raise ValueError("At least two positive split fractions must sum to one.")
    sequences = np.asarray(sorted(rows["Sequence"].unique()), dtype=object)
    grouping = kmer_jaccard_groups(
        sequences,
        kmer_size=kmer_size,
        jaccard_threshold=jaccard_threshold,
    )
    if grouping.group_count < len(names):
        raise ValueError("There are too few similarity groups for the requested splits.")
    sequence_to_group = dict(zip(sequences.tolist(), grouping.labels.tolist()))
    assigned_base = rows.copy()
    assigned_base["SimilarityGroup"] = assigned_base["Sequence"].map(
        sequence_to_group
    )
    targets = values * len(sequences)
    group_ids, group_sizes = np.unique(grouping.labels, return_counts=True)
    required_values = (
        set(rows[required_column].astype(str))
        if required_column is not None
        else set()
    )
    for attempt in range(128):
        rng = np.random.default_rng(seed + attempt)
        tie_breakers = rng.random(len(group_ids))
        order = sorted(
            range(len(group_ids)),
            key=lambda index: (-int(group_sizes[index]), float(tie_breakers[index])),
        )
        assigned_sizes = np.zeros(len(names), dtype=np.float64)
        group_to_split: dict[int, str] = {}
        for group_index in order:
            deficits = (targets - assigned_sizes) / targets
            candidates = np.flatnonzero(np.isclose(deficits, deficits.max()))
            split_index = int(rng.choice(candidates))
            group_id = int(group_ids[group_index])
            group_to_split[group_id] = names[split_index]
            assigned_sizes[split_index] += int(group_sizes[group_index])
        assigned = assigned_base.copy()
        assigned["Split"] = assigned["SimilarityGroup"].map(group_to_split)
        splits = {
            name: assigned.loc[assigned["Split"] == name].reset_index(drop=True)
            for name in names
        }
        if any(frame.empty for frame in splits.values()):
            continue
        if required_column is not None and not all(
            set(frame[required_column].astype(str)) == required_values
            for frame in splits.values()
        ):
            continue
        grouping_metadata = {
            "candidate_pairs": grouping.candidate_pairs,
            "group_count": grouping.group_count,
            "max_group_size": grouping.max_group_size,
            "attempt": attempt,
        }
        for frame in splits.values():
            frame.attrs["similarity_grouping"] = grouping_metadata
        return splits
    raise RuntimeError("Could not construct the requested similarity-group splits.")


def per_species_statistics(
    rows: pd.DataFrame,
    species: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Fit log10 MIC normalization for each species."""

    means: list[float] = []
    scales: list[float] = []
    for species_name in species:
        values = rows.loc[
            rows["Species"] == species_name,
            "Log10MIC_uM",
        ].to_numpy(dtype=np.float64)
        if not len(values):
            raise ValueError(f"No MIC training labels were found for {species_name}.")
        means.append(float(values.mean()))
        scale = float(values.std())
        scales.append(scale if math.isfinite(scale) and scale > 1e-8 else 1.0)
    return np.asarray(means, dtype=np.float32), np.asarray(scales, dtype=np.float32)


def scalar_statistics(values: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Fit one finite mean and standard deviation."""

    array = np.asarray(values, dtype=np.float64)
    if not len(array) or not np.all(np.isfinite(array)):
        raise ValueError("Normalization values must be non-empty and finite.")
    mean = float(array.mean())
    scale = float(array.std())
    return mean, scale if scale > 1e-8 else 1.0


def one_hot_inputs(
    sequences: Sequence[str],
    max_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode ordinary sequences for a soft-input predictor."""

    normalized = [normalize_sequence(sequence) for sequence in sequences]
    if any(not is_standard_sequence(sequence) for sequence in normalized):
        raise ValueError("All predictor sequences must use canonical amino acids.")
    if any(len(sequence) > max_length for sequence in normalized):
        raise ValueError("At least one sequence exceeds the predictor max_length.")
    tokens = encode_sequences(normalized, max_length=max_length)
    probabilities = tf.one_hot(tokens, VOCAB_SIZE, dtype=tf.float32).numpy()
    lengths = np.asarray([len(sequence) for sequence in normalized], dtype=np.int32)
    return probabilities, lengths


def pairwise_ranking_loss(
    targets: tf.Tensor,
    predictions: tf.Tensor,
    *,
    minimum_target_difference: float = 0.10,
    group_ids: tf.Tensor | None = None,
) -> tf.Tensor:
    """Penalize clearly reversed pairs, optionally within matching groups."""

    target = tf.reshape(targets, [-1])
    prediction = tf.reshape(predictions, [-1])
    target_difference = target[:, None] - target[None, :]
    prediction_difference = prediction[:, None] - prediction[None, :]
    upper = tf.linalg.band_part(
        tf.ones_like(target_difference, dtype=tf.bool),
        0,
        -1,
    )
    diagonal = tf.eye(tf.shape(target_difference)[0], dtype=tf.bool)
    mask = upper & ~diagonal
    mask &= tf.abs(target_difference) >= tf.cast(
        minimum_target_difference,
        target_difference.dtype,
    )
    if group_ids is not None:
        groups = tf.reshape(group_ids, [-1])
        mask &= groups[:, None] == groups[None, :]
    signed_margin = tf.sign(target_difference) * prediction_difference
    losses = tf.boolean_mask(tf.nn.softplus(-signed_margin), mask)
    return tf.cond(
        tf.size(losses) > 0,
        lambda: tf.reduce_mean(losses),
        lambda: tf.constant(0.0, dtype=prediction.dtype),
    )


def regression_loss(
    targets: tf.Tensor,
    predictions: tf.Tensor,
    *,
    huber_delta: float,
    ranking_weight: float,
    ranking_minimum_difference: float,
    ranking_group_ids: tf.Tensor | None = None,
    sample_weights: tf.Tensor | None = None,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Return a robust regression loss with a small ranking term."""

    residual = tf.reshape(predictions, [-1]) - tf.reshape(targets, [-1])
    absolute = tf.abs(residual)
    delta = tf.cast(huber_delta, residual.dtype)
    per_example_huber = tf.where(
        absolute <= delta,
        0.5 * tf.square(residual),
        delta * (absolute - 0.5 * delta),
    )
    if sample_weights is None:
        huber = tf.reduce_mean(per_example_huber)
    else:
        weights = tf.reshape(tf.cast(sample_weights, residual.dtype), [-1])
        huber = tf.math.divide_no_nan(
            tf.reduce_sum(per_example_huber * weights),
            tf.reduce_sum(weights),
        )
    ranking = pairwise_ranking_loss(
        targets,
        predictions,
        minimum_target_difference=ranking_minimum_difference,
        group_ids=ranking_group_ids,
    )
    total = huber + tf.cast(ranking_weight, huber.dtype) * ranking
    return total, huber, ranking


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
    """MIC and HC50 predictions aligned with one sequence batch."""

    species: tuple[str, ...]
    mic_um_by_species: np.ndarray
    log10_mic_by_species: np.ndarray
    standardized_log10_mic_by_species: np.ndarray
    standardized_mic_uncertainty_by_species: np.ndarray
    log10_mic_uncertainty_by_species: np.ndarray
    broad_log10_mic_score: np.ndarray
    broad_log10_mic_uncertainty: np.ndarray
    log10_hc50: np.ndarray
    hc50_um: np.ndarray
    standardized_log10_hc50: np.ndarray
    objectives: np.ndarray


class DifferentiablePropertyPredictor:
    """Load and apply two frozen differentiable sequence predictors."""

    def __init__(
        self,
        *,
        mic_model_paths: Sequence[str | Path],
        mic_metadata_path: str | Path,
        hc50_model_path: str | Path,
        hc50_metadata_path: str | Path,
    ) -> None:
        self.mic_model_paths = tuple(
            Path(path).expanduser().resolve() for path in mic_model_paths
        )
        if not self.mic_model_paths:
            raise ValueError("At least one MIC model path is required.")
        self.mic_metadata_path = Path(mic_metadata_path).expanduser().resolve()
        self.hc50_model_path = Path(hc50_model_path).expanduser().resolve()
        self.hc50_metadata_path = Path(hc50_metadata_path).expanduser().resolve()
        paths = (
            *self.mic_model_paths,
            self.mic_metadata_path,
            self.hc50_model_path,
            self.hc50_metadata_path,
        )
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Predictor artifacts were not found: {missing}")
        with self.mic_metadata_path.open("r", encoding="utf-8") as handle:
            mic_metadata = json.load(handle)
        with self.hc50_metadata_path.open("r", encoding="utf-8") as handle:
            hc50_metadata = json.load(handle)

        self.species = tuple(str(value) for value in mic_metadata["species_order"])
        self.max_length = int(mic_metadata["max_length"])
        if int(hc50_metadata["max_length"]) != self.max_length:
            raise ValueError("MIC and HC50 predictors must use the same max_length.")
        mic_normalization = mic_metadata["normalization"]
        self.mic_means = np.asarray(
            mic_normalization["mean_by_species"],
            dtype=np.float32,
        )
        self.mic_scales = np.asarray(
            mic_normalization["std_by_species"],
            dtype=np.float32,
        )
        expected = (len(self.species),)
        if self.mic_means.shape != expected or self.mic_scales.shape != expected:
            raise ValueError("MIC normalization metadata have the wrong shape.")
        if (
            not np.all(np.isfinite(self.mic_means))
            or not np.all(np.isfinite(self.mic_scales))
            or np.any(self.mic_scales <= 0.0)
        ):
            raise ValueError("MIC normalization metadata must be finite and positive.")
        hc50_normalization = hc50_metadata["normalization"]
        self.hc50_mean = float(hc50_normalization["mean"])
        self.hc50_scale = float(hc50_normalization["std"])
        if (
            not math.isfinite(self.hc50_mean)
            or not math.isfinite(self.hc50_scale)
            or self.hc50_scale <= 0.0
        ):
            raise ValueError("HC50 normalization metadata must be finite and positive.")
        aggregation = mic_metadata["broad_spectrum_aggregation"]
        self.mean_weight = float(aggregation["mean_weight"])
        self.weakest_weight = float(aggregation["weakest_weight"])
        if (
            self.mean_weight < 0.0
            or self.weakest_weight < 0.0
            or not math.isclose(self.mean_weight + self.weakest_weight, 1.0)
        ):
            raise ValueError("Broad-spectrum aggregation weights must sum to one.")

        self.mic_models = tuple(
            keras.models.load_model(path, compile=False)
            for path in self.mic_model_paths
        )
        self.hc50_model = keras.models.load_model(
            self.hc50_model_path,
            compile=False,
        )
        for model in self.mic_models:
            model.trainable = False
        self.hc50_model.trainable = False
        self.cache_signature = {
            "adapter_source_sha256": _sha256_file(Path(__file__).resolve()),
            "mic_model_sha256": [
                _sha256_file(path) for path in self.mic_model_paths
            ],
            "mic_metadata_sha256": _sha256_file(self.mic_metadata_path),
            "hc50_model_sha256": _sha256_file(self.hc50_model_path),
            "hc50_metadata_sha256": _sha256_file(self.hc50_metadata_path),
            "species_order": self.species,
            "max_length": self.max_length,
            "runtime_versions": {
                "tensorflow": str(tf.__version__),
                "keras": str(keras.__version__),
                "numpy": str(np.__version__),
            },
        }

    def standardized_mic_predictions(
        self,
        probabilities: tf.Tensor,
        lengths: tf.Tensor,
    ) -> tf.Tensor:
        """Predict standardized log10 MIC for every configured species."""

        species_count = len(self.species)
        repeated_probabilities = tf.repeat(
            probabilities,
            repeats=species_count,
            axis=0,
        )
        repeated_lengths = tf.repeat(lengths, repeats=species_count, axis=0)
        species_indices = tf.tile(
            tf.range(species_count, dtype=tf.int32),
            [tf.shape(probabilities)[0]],
        )
        member_values = tf.stack(
            [
                model(
                    [
                        repeated_probabilities,
                        repeated_lengths,
                        species_indices,
                    ],
                    training=False,
                )
                for model in self.mic_models
            ],
            axis=0,
        )
        values = tf.reduce_mean(member_values, axis=0)
        return tf.reshape(values, [-1, species_count])

    def standardized_hc50_predictions(
        self,
        probabilities: tf.Tensor,
        lengths: tf.Tensor,
    ) -> tf.Tensor:
        """Predict standardized log10 HC50."""

        return tf.reshape(
            self.hc50_model([probabilities, lengths], training=False),
            [-1],
        )

    def guidance_objectives(
        self,
        probabilities: tf.Tensor,
        lengths: tf.Tensor,
    ) -> tf.Tensor:
        """Return two standardized minimization objectives."""

        mic = self.standardized_mic_predictions(probabilities, lengths)
        broad_mic = self.mean_weight * tf.reduce_mean(mic, axis=1)
        broad_mic += self.weakest_weight * tf.reduce_max(mic, axis=1)
        hc50 = self.standardized_hc50_predictions(probabilities, lengths)
        return tf.stack([broad_mic, -hc50], axis=1)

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
                empty_species,
                empty_species,
                empty_species,
                empty,
                empty,
                empty,
                empty,
                empty,
                np.empty((0, 2), dtype=np.float32),
            )
        probabilities, lengths = one_hot_inputs(normalized, self.max_length)
        species_count = len(self.species)
        repeated_probabilities = np.repeat(
            probabilities,
            repeats=species_count,
            axis=0,
        )
        repeated_lengths = np.repeat(lengths, repeats=species_count)
        species_indices = np.tile(
            np.arange(species_count, dtype=np.int32),
            len(normalized),
        )
        member_mic_z = np.stack(
            [
                np.asarray(
                    model.predict(
                        [
                            repeated_probabilities,
                            repeated_lengths,
                            species_indices,
                        ],
                        batch_size=batch_size,
                        verbose=0,
                    ),
                    dtype=np.float32,
                ).reshape(len(normalized), species_count)
                for model in self.mic_models
            ],
            axis=0,
        )
        mic_z = member_mic_z.mean(axis=0)
        mic_z_uncertainty = member_mic_z.std(axis=0)
        hc50_z = np.asarray(
            self.hc50_model.predict(
                [probabilities, lengths],
                batch_size=batch_size,
                verbose=0,
            ),
            dtype=np.float32,
        ).reshape(-1)
        if (
            not np.all(np.isfinite(mic_z))
            or not np.all(np.isfinite(mic_z_uncertainty))
            or not np.all(np.isfinite(hc50_z))
        ):
            raise RuntimeError("A property predictor returned a non-finite value.")

        log10_mic = mic_z * self.mic_scales[None, :] + self.mic_means[None, :]
        log10_mic_uncertainty = (
            mic_z_uncertainty * self.mic_scales[None, :]
        )
        mic_um = np.power(10.0, np.clip(log10_mic, -8.0, 8.0))
        member_broad_mic = self.mean_weight * member_mic_z.mean(axis=2)
        member_broad_mic += self.weakest_weight * member_mic_z.max(axis=2)
        broad_mic = member_broad_mic.mean(axis=0)
        broad_mic_uncertainty = member_broad_mic.std(axis=0)
        log10_hc50 = hc50_z * self.hc50_scale + self.hc50_mean
        hc50_um = np.power(10.0, np.clip(log10_hc50, -8.0, 8.0))
        objectives = np.column_stack((broad_mic, -log10_hc50)).astype(np.float32)
        return PropertyPrediction(
            self.species,
            mic_um.astype(np.float32),
            log10_mic.astype(np.float32),
            mic_z.astype(np.float32),
            mic_z_uncertainty.astype(np.float32),
            log10_mic_uncertainty.astype(np.float32),
            broad_mic.astype(np.float32),
            broad_mic_uncertainty.astype(np.float32),
            log10_hc50.astype(np.float32),
            hc50_um.astype(np.float32),
            hc50_z.astype(np.float32),
            objectives,
        )


__all__ = [
    "DEFAULT_SPECIES",
    "DifferentiablePropertyPredictor",
    "ExpectedTokenEmbedding",
    "LengthMask",
    "PropertyPrediction",
    "SoftPhysicochemicalFeatures",
    "build_hc50_model",
    "build_mic_model",
    "load_hc50_rows",
    "load_mic_rows",
    "one_hot_inputs",
    "pairwise_ranking_loss",
    "per_species_statistics",
    "regression_loss",
    "regression_metrics",
    "scalar_statistics",
    "similarity_group_split",
]
