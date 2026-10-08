"""Differentiable MIC and HC50 sequence predictors.

The MIC model conditions one shared peptide encoder on the bacterial species.
The HC50 model uses an independent peptide encoder plus differentiable
physicochemical features. Both models accept amino-acid probability matrices,
so their gradients can pass through the VAE Decoder.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from numbers import Integral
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


DEFAULT_SPECIES = (
    "Escherichia coli",
    "Staphylococcus aureus",
    "Pseudomonas aeruginosa",
)


@dataclass(frozen=True)
class RobustObjectiveConfig:
    """Fixed-scale, smooth, uncertainty-aware property objectives."""

    mic_target_um: float = 10.0
    hc50_target_um: float = 100.0
    uncertainty_weight: float = 1.0
    ood_penalty_weight: float = 0.0
    support_k: int = 5
    mic_scale: float = 1.0
    hc50_scale: float = 1.0
    target_softplus_temperature: float = 0.2
    hc50_saturate_at_target: bool = False
    mic_guidance_aggregation: str = "mean_weakest"
    mic_worst_temperature: float = 0.05

    def __post_init__(self) -> None:
        if self.mic_guidance_aggregation not in {"mean_weakest", "smooth_worst"}:
            raise ValueError(
                "mic_guidance_aggregation must be 'mean_weakest' or 'smooth_worst'."
            )
        if not isinstance(self.hc50_saturate_at_target, bool):
            raise TypeError("hc50_saturate_at_target must be a boolean.")
        for name in (
            "mic_target_um", "hc50_target_um", "mic_scale", "hc50_scale",
            "target_softplus_temperature",
            "mic_worst_temperature",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite.")
        for name in ("uncertainty_weight", "ood_penalty_weight"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if (
            isinstance(self.support_k, bool)
            or not isinstance(self.support_k, Integral)
            or self.support_k < 1
        ):
            raise ValueError("support_k must be a positive integer.")


def smooth_target_loss(log_gap: tf.Tensor, *, scale: float, temperature: float) -> tf.Tensor:
    """Smooth positive deficit; log_gap is positive on the undesirable side."""
    gap = tf.convert_to_tensor(log_gap)
    tau = tf.cast(temperature, gap.dtype)
    return tau * tf.nn.softplus(gap / tf.cast(scale, gap.dtype) / tau)


def smooth_worst_log_gap(gaps: tf.Tensor, *, temperature: float) -> tf.Tensor:
    """Smooth the worst of S log10 MIC target gaps; equal gaps stay unchanged."""
    values = tf.convert_to_tensor(gaps)
    tau = tf.cast(temperature, values.dtype)
    species_count = tf.cast(tf.shape(values)[1], values.dtype)
    return tau * (
        tf.reduce_logsumexp(values / tau, axis=1) - tf.math.log(species_count)
    )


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
class ApplyLengthMask(layers.Layer):
    """Zero padded hidden states before and after convolutions."""

    def call(self, inputs: tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        states, mask = inputs
        return states * tf.cast(mask[:, :, None], states.dtype)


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
    pretrained_encoder: keras.Model | None = None,
) -> keras.KerasTensor:
    if pretrained_encoder is not None:
        outputs = pretrained_encoder([probabilities, lengths])
        if not isinstance(outputs, Mapping) or "pooled" not in outputs:
            raise ValueError(
                "The pretrained property encoder must return a 'pooled' output."
            )
        return layers.LayerNormalization(
            epsilon=1e-6,
            name=f"{prefix}_output_norm",
        )(outputs["pooled"])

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


def load_pretrained_property_encoder(
    path: str | Path,
    *,
    max_length: int,
) -> keras.Model:
    """Load one fresh, trainable soft-input property encoder.

    A new model object is returned on every call so ensemble members start from
    identical pretrained weights without sharing mutable model state.
    """

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(
            f"Pretrained property encoder was not found: {source}. "
            "Run property-encoder pretraining before MIC/HC50 training."
        )
    encoder = keras.models.load_model(source, compile=False)
    if len(encoder.inputs) != 2:
        raise ValueError(
            "The pretrained property encoder must have probability and length inputs."
        )
    probability_shape = tuple(encoder.inputs[0].shape)
    length_shape = tuple(encoder.inputs[1].shape)
    expected_probability_shape = (None, max_length, VOCAB_SIZE)
    if probability_shape != expected_probability_shape or length_shape != (None,):
        raise ValueError(
            "The pretrained property encoder input shapes do not match the "
            f"property models: expected {expected_probability_shape} and "
            f"(None,), received {probability_shape} and {length_shape}."
        )
    outputs = encoder.output
    if not isinstance(outputs, Mapping) or "pooled" not in outputs:
        raise ValueError(
            "The pretrained property encoder must expose a 'pooled' output."
        )
    pooled_shape = tuple(outputs["pooled"].shape)
    if (
        len(pooled_shape) != 2
        or pooled_shape[0] is not None
        or pooled_shape[1] is None
    ):
        raise ValueError(
            "The pretrained property encoder 'pooled' output must be rank two."
        )
    encoder.trainable = True
    return encoder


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
    pretrained_encoder: keras.Model | None = None,
    physicochemical_mean: Sequence[float],
    physicochemical_variance: Sequence[float],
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
        pretrained_encoder=pretrained_encoder,
    )
    species_features = layers.Embedding(
        species_count,
        species_embedding_dim,
        name="mic_species_embedding",
    )(species)
    mean = np.asarray(physicochemical_mean, dtype=np.float32)
    variance = np.asarray(physicochemical_variance, dtype=np.float32)
    if (
        mean.shape != (27,) or variance.shape != (27,)
        or not np.all(np.isfinite(mean))
        or not np.all(np.isfinite(variance))
        or np.any(variance < 0)
    ):
        raise ValueError(
            "MIC descriptors require 27 finite training means and "
            "non-negative variances."
        )
    descriptors = SoftPhysicochemicalFeatures(
        max_length, name="mic_physicochemical_features"
    )((probabilities, lengths))
    descriptors = layers.Normalization(
        axis=-1, mean=mean, variance=np.maximum(variance, 1e-6),
        name="mic_physicochemical_normalization",
    )(descriptors)
    feature_inputs = [sequence_features, species_features, descriptors]
    combined = layers.Concatenate(name="mic_conditioned_features")(feature_inputs)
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
    pretrained_encoder: keras.Model | None = None,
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
        pretrained_encoder=pretrained_encoder,
    )
    physicochemical = SoftPhysicochemicalFeatures(
        max_length,
        name="hc50_physicochemical_features",
    )((probabilities, lengths))
    feature_inputs = [sequence_features, physicochemical]
    combined = layers.Concatenate(name="hc50_combined_features")(feature_inputs)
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


def _cnn_sequence_representation(
    probabilities: keras.KerasTensor,
    lengths: keras.KerasTensor,
    *,
    prefix: str,
    max_length: int,
    model_dim: int,
    convolution_filters: int,
    kernel_size: int,
    dropout: float,
) -> keras.KerasTensor:
    """Build a small CNN representation for an independent audit model."""

    mask = LengthMask(max_length, name=f"{prefix}_length_mask")(lengths)
    states = ExpectedTokenEmbedding(
        max_length,
        model_dim,
        name=f"{prefix}_expected_embedding",
    )(probabilities)
    states = ApplyLengthMask(name=f"{prefix}_conv_input_mask")((states, mask))
    states = layers.Conv1D(
        convolution_filters,
        kernel_size,
        padding="same",
        activation="gelu",
        name=f"{prefix}_conv_1",
    )(states)
    states = ApplyLengthMask(name=f"{prefix}_conv_1_mask")((states, mask))
    states = layers.Dropout(dropout, name=f"{prefix}_dropout")(states)
    states = layers.Conv1D(
        convolution_filters,
        kernel_size,
        padding="same",
        activation="gelu",
        name=f"{prefix}_conv_2",
    )(states)
    states = ApplyLengthMask(name=f"{prefix}_conv_2_mask")((states, mask))
    pooled = MaskedMeanPooling(name=f"{prefix}_pooling")(states, mask=mask)
    return layers.LayerNormalization(
        epsilon=1e-6,
        name=f"{prefix}_output_norm",
    )(pooled)


def build_mic_audit_model(
    *,
    max_length: int,
    species_count: int,
    model_dim: int = 32,
    convolution_filters: int = 64,
    kernel_size: int = 5,
    species_embedding_dim: int = 12,
    dense_units: int = 64,
    dropout: float = 0.10,
) -> keras.Model:
    """Build a species-conditioned CNN used only for independent checking."""

    if max_length < 1 or species_count < 2:
        raise ValueError("max_length must be positive and species_count at least two.")
    if kernel_size < 1:
        raise ValueError("kernel_size must be positive.")
    probabilities = keras.Input(
        shape=(max_length, VOCAB_SIZE),
        dtype="float32",
        name="amino_acid_probabilities",
    )
    lengths = keras.Input(shape=(), dtype="int32", name="sequence_lengths")
    species = keras.Input(shape=(), dtype="int32", name="species_index")
    sequence_features = _cnn_sequence_representation(
        probabilities,
        lengths,
        prefix="audit_mic",
        max_length=max_length,
        model_dim=model_dim,
        convolution_filters=convolution_filters,
        kernel_size=kernel_size,
        dropout=dropout,
    )
    species_features = layers.Embedding(
        species_count,
        species_embedding_dim,
        name="audit_mic_species_embedding",
    )(species)
    combined = layers.Concatenate(name="audit_mic_conditioned_features")(
        [sequence_features, species_features]
    )
    combined = layers.Dense(
        dense_units,
        activation="gelu",
        name="audit_mic_dense",
    )(combined)
    combined = layers.Dropout(dropout, name="audit_mic_dense_dropout")(combined)
    output = layers.Dense(1, name="audit_standardized_log10_mic")(combined)
    return keras.Model(
        [probabilities, lengths, species],
        output,
        name="audit_species_conditioned_mic_cnn",
    )


def build_hc50_audit_model(
    *,
    max_length: int,
    model_dim: int = 32,
    convolution_filters: int = 64,
    kernel_size: int = 5,
    dense_units: int = 64,
    dropout: float = 0.10,
) -> keras.Model:
    """Build a sequence CNN used only for independent HC50 checking."""

    if max_length < 1 or kernel_size < 1:
        raise ValueError("max_length and kernel_size must be positive.")
    probabilities = keras.Input(
        shape=(max_length, VOCAB_SIZE),
        dtype="float32",
        name="amino_acid_probabilities",
    )
    lengths = keras.Input(shape=(), dtype="int32", name="sequence_lengths")
    sequence_features = _cnn_sequence_representation(
        probabilities,
        lengths,
        prefix="audit_hc50",
        max_length=max_length,
        model_dim=model_dim,
        convolution_filters=convolution_filters,
        kernel_size=kernel_size,
        dropout=dropout,
    )
    combined = layers.Dense(
        dense_units,
        activation="gelu",
        name="audit_hc50_dense",
    )(sequence_features)
    combined = layers.Dropout(dropout, name="audit_hc50_dense_dropout")(combined)
    output = layers.Dense(1, name="audit_standardized_log10_hc50")(combined)
    return keras.Model(
        [probabilities, lengths],
        output,
        name="audit_hc50_cnn",
    )


def load_mic_rows(
    path: str | Path,
    species: Sequence[str] = DEFAULT_SPECIES,
    *,
    max_length: int = 60,
) -> pd.DataFrame:
    """Load MIC rows, excluding otherwise valid sequences above ``max_length``."""

    if len(species) != len(set(species)):
        raise ValueError("species contains duplicate identifiers.")
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"MIC dataset was not found: {source}")
    frame = pd.read_csv(source)
    required = {"Sequence", "Species", "MIC_uM"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{source} is missing columns: {sorted(missing)}")
    optional = [
        name
        for name in ("Source", "Source_IDs", "SourceRows")
        if name in frame.columns
    ]
    combined = frame.loc[:, [*sorted(required), *optional]].copy()
    combined["Sequence"] = combined["Sequence"].astype(str)
    combined["Species"] = combined["Species"].astype(str)
    combined["MIC_uM"] = pd.to_numeric(combined["MIC_uM"], errors="coerce")
    requested_species = tuple(str(value) for value in species)
    available_species = set(combined["Species"])
    absent = set(requested_species).difference(available_species)
    if absent:
        raise ValueError(f"MIC data are missing species: {sorted(absent)}")
    combined = combined.loc[
        combined["Species"].isin(requested_species)
    ].reset_index(drop=True)
    mic_values = combined["MIC_uM"].to_numpy(dtype=np.float64)
    valid = (
        combined["Sequence"].map(is_standard_sequence)
        & (combined["Sequence"].map(normalize_sequence) == combined["Sequence"])
        & combined["Sequence"].str.len().ge(1)
        & np.isfinite(mic_values)
        & (mic_values > 0.0)
    )
    if not bool(valid.all()):
        raise ValueError(f"MIC data contain {int((~valid).sum())} invalid rows.")
    within_model_length = combined["Sequence"].str.len().le(max_length)
    excluded_over_max_length = int((~within_model_length).sum())
    combined = combined.loc[within_model_length].copy()
    if combined.empty:
        raise ValueError("MIC data contain no rows within the model length limit.")
    duplicate = combined.duplicated(["Sequence", "Species"], keep=False)
    if bool(duplicate.any()):
        raise ValueError(
            "MIC data contain duplicate Sequence+Species keys; resolve them "
            "during property-data preparation."
        )
    combined["Log10MIC_uM"] = np.log10(
        combined["MIC_uM"].to_numpy(dtype=np.float64)
    )
    result = combined.sort_values(["Species", "Sequence"]).reset_index(drop=True)
    result.attrs["excluded_over_max_length"] = excluded_over_max_length
    return result


def load_hc50_rows(
    path: str | Path,
    *,
    max_length: int = 60,
) -> pd.DataFrame:
    """Load HC50 rows, excluding otherwise valid sequences above ``max_length``."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"HC50 dataset was not found: {source}")
    frame = pd.read_csv(source)
    missing = {"Sequence", "HC50_uM"}.difference(frame.columns)
    if missing:
        raise ValueError(f"{source} is missing columns: {sorted(missing)}")
    optional = [
        name
        for name in (
            "Source",
            "Source_IDs",
            "SourceRows",
            "DatasetRole",
            "QMAP_HC50_uM",
            "HemoPI2_HC50_uM",
        )
        if name in frame.columns
    ]
    rows = frame.loc[:, ["Sequence", "HC50_uM", *optional]].copy()
    rows["Sequence"] = rows["Sequence"].astype(str)
    rows["HC50_uM"] = pd.to_numeric(rows["HC50_uM"], errors="coerce")
    for name in ("QMAP_HC50_uM", "HemoPI2_HC50_uM"):
        if name in rows:
            rows[name] = pd.to_numeric(rows[name], errors="coerce")
    hc50 = rows["HC50_uM"].to_numpy(dtype=np.float64)
    valid = (
        rows["Sequence"].map(is_standard_sequence)
        & (rows["Sequence"].map(normalize_sequence) == rows["Sequence"])
        & rows["Sequence"].str.len().ge(1)
        & np.isfinite(hc50)
        & (hc50 > 0.0)
    )
    if not bool(valid.all()):
        raise ValueError(f"HC50 data contain {int((~valid).sum())} invalid rows.")
    within_model_length = rows["Sequence"].str.len().le(max_length)
    excluded_over_max_length = int((~within_model_length).sum())
    rows = rows.loc[within_model_length].copy()
    if rows.empty:
        raise ValueError("HC50 data contain no rows within the model length limit.")
    if bool(rows["Sequence"].duplicated(keep=False).any()):
        raise ValueError(
            "HC50 data contain duplicate Sequence keys; resolve them during "
            "property-data preparation."
        )
    rows["Log10HC50_uM"] = np.log10(
        rows["HC50_uM"].to_numpy(dtype=np.float64)
    )
    result = rows.sort_values("Sequence").reset_index(drop=True)
    result.attrs["excluded_over_max_length"] = excluded_over_max_length
    return result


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
    target_threshold: float | None = None,
    threshold_pair_weight: float = 1.0,
    activity_maximum: float | None = None,
    sequence_lengths: tf.Tensor | None = None,
    length_tolerance: int = 3,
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
    if not math.isfinite(threshold_pair_weight) or threshold_pair_weight < 1.0:
        raise ValueError("threshold_pair_weight must be finite and at least one.")
    if target_threshold is not None:
        if not math.isfinite(target_threshold):
            raise ValueError("Ranking threshold must be finite.")
        low = target <= tf.cast(target_threshold, target.dtype)
        crossing = low[:, None] != low[None, :]
        if activity_maximum is not None:
            if not math.isfinite(activity_maximum) or activity_maximum < target_threshold or sequence_lengths is None or length_tolerance < 0:
                raise ValueError("Hard-pair ranking requires a valid activity limit and lengths.")
            active = target <= tf.cast(activity_maximum, target.dtype)
            lengths = tf.reshape(sequence_lengths, [-1])
            near_length = tf.abs(lengths[:, None] - lengths[None, :]) <= length_tolerance
            crossing = (active[:, None] & active[None, :]) & (~crossing | near_length)
        weights = tf.boolean_mask(tf.where(crossing, tf.cast(threshold_pair_weight, prediction.dtype), tf.ones_like(signed_margin)), mask)
    else:
        weights = tf.ones_like(losses)
    return tf.cond(
        tf.size(losses) > 0,
        lambda: tf.math.divide_no_nan(tf.reduce_sum(losses * weights), tf.reduce_sum(weights)),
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
    ranking_targets_raw: tf.Tensor | None = None,
    ranking_predictions_raw: tf.Tensor | None = None,
    ranking_threshold_raw: float | None = None,
    ranking_threshold_pair_weight: float = 1.0,
    ranking_activity_max_raw: float | None = None,
    ranking_lengths: tf.Tensor | None = None,
    ranking_length_tolerance: int = 3,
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
    if (ranking_targets_raw is None) != (ranking_predictions_raw is None):
        raise ValueError("Raw ranking targets and predictions must be supplied together.")
    if ranking_threshold_raw is not None and ranking_targets_raw is None:
        raise ValueError("Threshold pair weighting requires raw log targets.")
    ranking = pairwise_ranking_loss(
        targets if ranking_targets_raw is None else ranking_targets_raw,
        predictions if ranking_predictions_raw is None else ranking_predictions_raw,
        minimum_target_difference=ranking_minimum_difference,
        group_ids=ranking_group_ids,
        target_threshold=ranking_threshold_raw,
        threshold_pair_weight=ranking_threshold_pair_weight,
        activity_maximum=ranking_activity_max_raw,
        sequence_lengths=ranking_lengths,
        length_tolerance=ranking_length_tolerance,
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
    """Raw and robust MIC/HC50 predictions aligned with one sequence batch."""

    species: tuple[str, ...]
    mic_um_by_species: np.ndarray
    log10_mic_by_species: np.ndarray
    standardized_log10_mic_by_species: np.ndarray
    standardized_mic_uncertainty_by_species: np.ndarray
    log10_mic_uncertainty_by_species: np.ndarray
    broad_log10_mic_score: np.ndarray
    broad_log10_mic_uncertainty: np.ndarray
    robust_log10_mic_by_species: np.ndarray
    robust_broad_log10_mic: np.ndarray
    log10_hc50: np.ndarray
    hc50_um: np.ndarray
    standardized_log10_hc50: np.ndarray
    standardized_hc50_uncertainty: np.ndarray
    log10_hc50_uncertainty: np.ndarray
    robust_log10_hc50: np.ndarray
    mic_target_loss: np.ndarray
    hc50_target_loss: np.ndarray
    mic_support_distance: np.ndarray
    hc50_support_distance: np.ndarray
    mic_ood_penalty: np.ndarray
    hc50_ood_penalty: np.ndarray
    objectives: np.ndarray


def _stable_standard_deviation(values: tf.Tensor, axis: int) -> tf.Tensor:
    mean = tf.reduce_mean(values, axis=axis, keepdims=True)
    variance = tf.reduce_mean(tf.square(values - mean), axis=axis)
    return tf.sqrt(tf.maximum(variance, 0.0) + 1e-12)


def _feature_extractor(model: keras.Model, layer_name: str) -> keras.Model:
    """Return a two-input model exposing one sequence representation."""

    try:
        output = model.get_layer(layer_name).output
    except ValueError as exc:
        raise ValueError(
            f"Model {model.name!r} does not expose support layer {layer_name!r}."
        ) from exc
    return keras.Model(
        model.inputs[:2],
        output,
        name=f"{model.name}_{layer_name}_extractor",
    )


class DifferentiablePropertyPredictor:
    """Load frozen ensembles and expose two robust minimization objectives."""

    def __init__(
        self,
        *,
        mic_model_paths: Sequence[str | Path],
        mic_metadata_path: str | Path,
        hc50_model_paths: Sequence[str | Path] | None = None,
        hc50_model_path: str | Path | None = None,
        hc50_metadata_path: str | Path,
        support_path: str | Path | None = None,
        objective_config: RobustObjectiveConfig | None = None,
        backend: str = "measured",
    ) -> None:
        self.objective_config = objective_config or RobustObjectiveConfig()
        self.mic_model_paths = tuple(
            Path(path).expanduser().resolve() for path in mic_model_paths
        )
        if not self.mic_model_paths:
            raise ValueError("At least one MIC model path is required.")
        if hc50_model_paths is not None and hc50_model_path is not None:
            raise ValueError(
                "Use hc50_model_paths or hc50_model_path, not both."
            )
        selected_hc50_paths: Sequence[str | Path]
        if hc50_model_paths is not None:
            selected_hc50_paths = hc50_model_paths
        elif hc50_model_path is not None:
            selected_hc50_paths = (hc50_model_path,)
        else:
            raise ValueError("At least one HC50 model path is required.")
        self.hc50_model_paths = tuple(
            Path(path).expanduser().resolve() for path in selected_hc50_paths
        )
        if not self.hc50_model_paths:
            raise ValueError("At least one HC50 model path is required.")
        self.hc50_model_path = self.hc50_model_paths[0]
        self.mic_metadata_path = Path(mic_metadata_path).expanduser().resolve()
        self.hc50_metadata_path = Path(hc50_metadata_path).expanduser().resolve()
        self.support_path = (
            None
            if support_path is None
            else Path(support_path).expanduser().resolve()
        )
        if (
            self.objective_config.ood_penalty_weight > 0.0
            and self.support_path is None
        ):
            raise ValueError(
                "support_path is required when ood_penalty_weight is positive."
            )
        paths = (
            *self.mic_model_paths,
            self.mic_metadata_path,
            *self.hc50_model_paths,
            self.hc50_metadata_path,
            *((self.support_path,) if self.support_path is not None else ()),
        )
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Predictor artifacts were not found: {missing}")
        with self.mic_metadata_path.open("r", encoding="utf-8") as handle:
            mic_metadata = json.load(handle)
        with self.hc50_metadata_path.open("r", encoding="utf-8") as handle:
            hc50_metadata = json.load(handle)
        if backend != "measured":
            raise ValueError("Only the measured-label predictor backend is supported.")
        if any(metadata.get("target_kind", "measured_label") != "measured_label"
               for metadata in (mic_metadata, hc50_metadata)):
            raise ValueError("Only measured-label predictor artifacts are supported.")
        self.backend = backend

        self.species = tuple(str(value) for value in mic_metadata["species_order"])
        self.objective_species = tuple(
            str(value)
            for value in mic_metadata.get("objective_species", self.species)
        )
        if not self.objective_species or len(self.objective_species) != len(
            set(self.objective_species)
        ):
            raise ValueError("MIC objective species must be non-empty and unique.")
        unknown_objective_species = set(self.objective_species).difference(
            self.species
        )
        if unknown_objective_species:
            raise ValueError(
                "MIC objective species are absent from the trained model: "
                f"{sorted(unknown_objective_species)}"
            )
        self._objective_species_indices = np.asarray(
            [self.species.index(name) for name in self.objective_species],
            dtype=np.int32,
        )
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
        self.hc50_models = tuple(
            keras.models.load_model(path, compile=False)
            for path in self.hc50_model_paths
        )
        for model in self.mic_models:
            model.trainable = False
        for model in self.hc50_models:
            model.trainable = False

        self._mic_feature_extractors: tuple[keras.Model, ...] = ()
        self._hc50_feature_extractors: tuple[keras.Model, ...] = ()
        self._mic_support: np.ndarray | None = None
        self._hc50_support: np.ndarray | None = None
        self._mic_support_thresholds: np.ndarray | None = None
        self._hc50_support_thresholds: np.ndarray | None = None
        if self.support_path is not None:
            self._load_support_artifact(self.support_path)

        self.cache_signature = {
            "backend": backend,
            "adapter_source_sha256": _sha256_file(Path(__file__).resolve()),
            "mic_model_sha256": [
                _sha256_file(path) for path in self.mic_model_paths
            ],
            "mic_metadata_sha256": _sha256_file(self.mic_metadata_path),
            "hc50_model_sha256": [
                _sha256_file(path) for path in self.hc50_model_paths
            ],
            "hc50_metadata_sha256": _sha256_file(self.hc50_metadata_path),
            "support_sha256": (
                None
                if self.support_path is None
                else _sha256_file(self.support_path)
            ),
            "robust_objectives": asdict(self.objective_config),
            "species_order": self.species,
            "objective_species": self.objective_species,
            "max_length": self.max_length,
            "runtime_versions": {
                "tensorflow": str(tf.__version__),
                "keras": str(keras.__version__),
                "numpy": str(np.__version__),
            },
        }

    def _load_support_artifact(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as artifact:
            required = {
                "mic_reference_embeddings",
                "hc50_reference_embeddings",
                "mic_distance_thresholds",
                "hc50_distance_thresholds",
            }
            missing = required.difference(artifact.files)
            if missing:
                raise ValueError(
                    f"Support artifact is missing arrays: {sorted(missing)}"
                )
            mic_support = np.asarray(
                artifact["mic_reference_embeddings"],
                dtype=np.float32,
            )
            hc50_support = np.asarray(
                artifact["hc50_reference_embeddings"],
                dtype=np.float32,
            )
            mic_thresholds = np.asarray(
                artifact["mic_distance_thresholds"],
                dtype=np.float32,
            )
            hc50_thresholds = np.asarray(
                artifact["hc50_distance_thresholds"],
                dtype=np.float32,
            )
        if mic_support.ndim != 3 or mic_support.shape[0] != len(self.mic_models):
            raise ValueError("MIC support embeddings do not align with MIC models.")
        if (
            hc50_support.ndim != 3
            or hc50_support.shape[0] != len(self.hc50_models)
        ):
            raise ValueError("HC50 support embeddings do not align with HC50 models.")
        if mic_thresholds.shape != (len(self.mic_models),):
            raise ValueError("MIC support thresholds have the wrong shape.")
        if hc50_thresholds.shape != (len(self.hc50_models),):
            raise ValueError("HC50 support thresholds have the wrong shape.")
        arrays = (mic_support, hc50_support, mic_thresholds, hc50_thresholds)
        if not all(np.all(np.isfinite(value)) for value in arrays):
            raise ValueError("Support artifact contains non-finite values.")
        if np.any(mic_thresholds <= 0.0) or np.any(hc50_thresholds <= 0.0):
            raise ValueError("Support distance thresholds must be positive.")
        if (
            mic_support.shape[1] < self.objective_config.support_k
            or hc50_support.shape[1] < self.objective_config.support_k
        ):
            raise ValueError("Support artifact has fewer references than support_k.")
        self._mic_feature_extractors = tuple(
            _feature_extractor(model, "mic_output_norm")
            for model in self.mic_models
        )
        self._hc50_feature_extractors = tuple(
            _feature_extractor(model, "hc50_dense")
            for model in self.hc50_models
        )
        self._mic_support = mic_support
        self._hc50_support = hc50_support
        self._mic_support_thresholds = mic_thresholds
        self._hc50_support_thresholds = hc50_thresholds

    def _member_standardized_mic(
        self,
        probabilities: tf.Tensor,
        lengths: tf.Tensor,
    ) -> tf.Tensor:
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
        members = tf.stack(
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
        return tf.reshape(
            members,
            [len(self.mic_models), -1, species_count],
        )

    def _member_standardized_hc50(
        self,
        probabilities: tf.Tensor,
        lengths: tf.Tensor,
    ) -> tf.Tensor:
        return tf.stack(
            [
                tf.reshape(
                    model([probabilities, lengths], training=False),
                    [-1],
                )
                for model in self.hc50_models
            ],
            axis=0,
        )

    def _support_distance(
        self,
        probabilities: tf.Tensor,
        lengths: tf.Tensor,
        *,
        extractors: Sequence[keras.Model],
        references: np.ndarray | None,
        thresholds: np.ndarray | None,
    ) -> tuple[tf.Tensor, tf.Tensor]:
        count = tf.shape(probabilities)[0]
        if references is None or thresholds is None:
            zeros = tf.zeros([count], dtype=probabilities.dtype)
            return zeros, zeros
        distances: list[tf.Tensor] = []
        excesses: list[tf.Tensor] = []
        for index, extractor in enumerate(extractors):
            features = extractor([probabilities, lengths], training=False)
            features = tf.nn.l2_normalize(features, axis=1)
            reference = tf.convert_to_tensor(
                references[index],
                dtype=features.dtype,
            )
            squared = tf.maximum(
                2.0 - 2.0 * tf.linalg.matmul(
                    features,
                    reference,
                    transpose_b=True,
                ),
                0.0,
            )
            nearest_squared = -tf.math.top_k(
                -squared,
                k=self.objective_config.support_k,
                sorted=False,
            ).values
            distance = tf.reduce_mean(
                tf.sqrt(tf.maximum(nearest_squared, 1e-12)),
                axis=1,
            )
            threshold = tf.cast(thresholds[index], distance.dtype)
            distances.append(distance)
            excesses.append(tf.nn.relu(distance / threshold - 1.0))
        return (
            tf.reduce_mean(tf.stack(distances, axis=0), axis=0),
            tf.reduce_mean(tf.stack(excesses, axis=0), axis=0),
        )

    def objective_components(
        self,
        probabilities: tf.Tensor,
        lengths: tf.Tensor,
    ) -> dict[str, tf.Tensor]:
        """Return raw predictions and robust bounded objective components."""

        mic_member_z = self._member_standardized_mic(probabilities, lengths)
        mic_means = tf.convert_to_tensor(self.mic_means, dtype=mic_member_z.dtype)
        mic_scales = tf.convert_to_tensor(self.mic_scales, dtype=mic_member_z.dtype)
        mic_member_log = (
            mic_member_z * mic_scales[None, None, :]
            + mic_means[None, None, :]
        )
        objective_indices = tf.convert_to_tensor(
            self._objective_species_indices,
            dtype=tf.int32,
        )
        objective_member_log = tf.gather(
            mic_member_log,
            objective_indices,
            axis=2,
        )
        mic_z = tf.reduce_mean(mic_member_z, axis=0)
        mic_z_uncertainty = _stable_standard_deviation(mic_member_z, axis=0)
        mic_log = tf.reduce_mean(mic_member_log, axis=0)
        mic_log_uncertainty = _stable_standard_deviation(
            mic_member_log,
            axis=0,
        )
        robust_mic_log = mic_log + tf.cast(
            self.objective_config.uncertainty_weight,
            mic_log.dtype,
        ) * mic_log_uncertainty
        member_broad_mic = (
            self.mean_weight * tf.reduce_mean(objective_member_log, axis=2)
            + self.weakest_weight * tf.reduce_max(objective_member_log, axis=2)
        )
        broad_mic = tf.reduce_mean(member_broad_mic, axis=0)
        broad_mic_uncertainty = _stable_standard_deviation(
            member_broad_mic,
            axis=0,
        )
        objective_robust_mic_log = tf.gather(
            robust_mic_log,
            objective_indices,
            axis=1,
        )
        robust_broad_mic = (
            self.mean_weight * tf.reduce_mean(objective_robust_mic_log, axis=1)
            + self.weakest_weight * tf.reduce_max(objective_robust_mic_log, axis=1)
        )

        hc50_member_z = self._member_standardized_hc50(
            probabilities,
            lengths,
        )
        hc50_member_log = (
            hc50_member_z * tf.cast(self.hc50_scale, hc50_member_z.dtype)
            + tf.cast(self.hc50_mean, hc50_member_z.dtype)
        )
        hc50_z = tf.reduce_mean(hc50_member_z, axis=0)
        hc50_z_uncertainty = _stable_standard_deviation(
            hc50_member_z,
            axis=0,
        )
        hc50_log = tf.reduce_mean(hc50_member_log, axis=0)
        hc50_log_uncertainty = _stable_standard_deviation(
            hc50_member_log,
            axis=0,
        )
        robust_hc50_log = hc50_log - tf.cast(
            self.objective_config.uncertainty_weight,
            hc50_log.dtype,
        ) * hc50_log_uncertainty

        mic_target = tf.cast(
            math.log10(self.objective_config.mic_target_um),
            mic_log.dtype,
        )
        hc50_target = tf.cast(
            math.log10(self.objective_config.hc50_target_um),
            hc50_log.dtype,
        )
        mic_gap = robust_broad_mic - mic_target
        if self.objective_config.mic_guidance_aggregation == "smooth_worst":
            mic_gap = smooth_worst_log_gap(
                objective_robust_mic_log - mic_target,
                temperature=self.objective_config.mic_worst_temperature,
            )
        mic_target_loss = smooth_target_loss(
            mic_gap,
            scale=self.objective_config.mic_scale,
            temperature=self.objective_config.target_softplus_temperature,
        )
        hc50_log_gap = hc50_target - robust_hc50_log
        if self.objective_config.hc50_saturate_at_target:
            hc50_target_loss = tf.nn.relu(
                hc50_log_gap / self.objective_config.hc50_scale
            )
        else:
            hc50_target_loss = smooth_target_loss(
                hc50_log_gap,
                scale=self.objective_config.hc50_scale,
                temperature=self.objective_config.target_softplus_temperature,
            )

        mic_support_distance, mic_support_excess = self._support_distance(
            probabilities,
            lengths,
            extractors=self._mic_feature_extractors,
            references=self._mic_support,
            thresholds=self._mic_support_thresholds,
        )
        hc50_support_distance, hc50_support_excess = self._support_distance(
            probabilities,
            lengths,
            extractors=self._hc50_feature_extractors,
            references=self._hc50_support,
            thresholds=self._hc50_support_thresholds,
        )
        ood_weight = tf.cast(
            self.objective_config.ood_penalty_weight,
            mic_target_loss.dtype,
        )
        mic_ood_penalty = ood_weight * mic_support_excess
        hc50_ood_penalty = ood_weight * hc50_support_excess
        objectives = tf.stack(
            [
                mic_target_loss + mic_ood_penalty / self.objective_config.mic_scale,
                hc50_target_loss + hc50_ood_penalty / self.objective_config.hc50_scale,
            ],
            axis=1,
        )
        return {
            "mic_z": mic_z,
            "mic_z_uncertainty": mic_z_uncertainty,
            "mic_log": mic_log,
            "mic_log_uncertainty": mic_log_uncertainty,
            "broad_mic": broad_mic,
            "broad_mic_uncertainty": broad_mic_uncertainty,
            "robust_mic_log": robust_mic_log,
            "robust_broad_mic": robust_broad_mic,
            "hc50_z": hc50_z,
            "hc50_z_uncertainty": hc50_z_uncertainty,
            "hc50_log": hc50_log,
            "hc50_log_uncertainty": hc50_log_uncertainty,
            "robust_hc50_log": robust_hc50_log,
            "mic_target_loss": mic_target_loss,
            "hc50_target_loss": hc50_target_loss,
            "mic_support_distance": mic_support_distance,
            "hc50_support_distance": hc50_support_distance,
            "mic_ood_penalty": mic_ood_penalty,
            "hc50_ood_penalty": hc50_ood_penalty,
            "objectives": objectives,
        }

    def standardized_mic_predictions(
        self,
        probabilities: tf.Tensor,
        lengths: tf.Tensor,
    ) -> tf.Tensor:
        """Predict standardized log10 MIC for every configured species."""

        return tf.reduce_mean(
            self._member_standardized_mic(probabilities, lengths),
            axis=0,
        )

    def standardized_hc50_predictions(
        self,
        probabilities: tf.Tensor,
        lengths: tf.Tensor,
    ) -> tf.Tensor:
        """Predict standardized log10 HC50."""

        return tf.reduce_mean(
            self._member_standardized_hc50(probabilities, lengths),
            axis=0,
        )

    def calibrate_objective_scales(
        self,
        *,
        mic_manifest_path: str | Path,
        hc50_manifest_path: str | Path,
        minimum_scale: float = 0.1,
    ) -> dict[str, object]:
        """Fit once on validation sequences, before tracing or candidate caching.

        Each objective uses its own validation split. Sequences present in
        either test split or the same objective's training split are excluded.
        """
        if getattr(self, "objective_calibration", None) is not None:
            raise RuntimeError("Objective scales are frozen after calibration.")
        if not math.isfinite(minimum_scale) or minimum_scale <= 0:
            raise ValueError("minimum_scale must be positive and finite.")
        paths = {
            "mic": Path(mic_manifest_path).resolve(),
            "hc50": Path(hc50_manifest_path).resolve(),
        }
        tables = {}
        for name, path in paths.items():
            columns = pd.read_csv(path, nrows=0).columns
            selected_columns = ["Sequence", "Split"]
            if name == "mic" and "Species" in columns:
                selected_columns.append("Species")
            table = pd.read_csv(path, usecols=selected_columns)
            if table.isna().any().any():
                raise ValueError(f"Missing calibration manifest values in {path}.")
            table["Sequence"] = table["Sequence"].map(normalize_sequence)
            if not set(table["Split"]).issubset({"train", "validation", "test"}):
                raise ValueError(f"Unexpected split labels in {path}.")
            tables[name] = table
        test_sequences = set().union(*(
            set(table.loc[table["Split"] == "test", "Sequence"])
            for table in tables.values()
        ))
        details = {}
        scales = {}
        for name, table in tables.items():
            validation = set(table.loc[table["Split"] == "validation", "Sequence"])
            train = set(table.loc[table["Split"] == "train", "Sequence"])
            if name == "mic" and "Species" in table:
                training_pairs = set(table.loc[
                    table["Split"] == "train", ["Sequence", "Species"]
                ].itertuples(index=False, name=None))
                validation_pairs = set(table.loc[
                    table["Split"] == "validation", ["Sequence", "Species"]
                ].itertuples(index=False, name=None))
                if training_pairs & validation_pairs:
                    raise ValueError("mic validation Sequence+Species pairs overlap training.")
            elif validation & train:
                raise ValueError(f"{name} validation sequences overlap its training split.")
            eligible = validation - test_sequences - train
            sequences = sorted(
                sequence for sequence in eligible
                if is_standard_sequence(sequence) and 0 < len(sequence) <= self.max_length
            )
            if len(sequences) < 2:
                raise ValueError(f"Insufficient eligible {name} validation sequences for IQR.")
            predictions = self.predict(sequences)
            values = (
                predictions.robust_broad_log10_mic if name == "mic"
                else predictions.robust_log10_hc50
            )
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {name} calibration predictions.")
            q25, q75 = np.quantile(values, [0.25, 0.75])
            iqr = float(q75 - q25)
            scales[name] = max(iqr, minimum_scale)
            details[name] = {
                "manifest_path": str(paths[name]),
                "manifest_sha256": _sha256_file(paths[name]),
                "validation_unique_count": len(validation),
                "excluded_test_overlap": len(validation & test_sequences),
                "excluded_train_overlap": len((validation - test_sequences) & train),
                "excluded_invalid_or_length": len(eligible) - len(sequences),
                "calibration_count": len(sequences),
                "sequence_sha256": sha256("\n".join(sequences).encode()).hexdigest(),
                "q25": float(q25), "q75": float(q75), "iqr": iqr,
                "scale": scales[name], "scale_floor_applied": iqr < minimum_scale,
                "sequences": sequences,
            }
        self.objective_config = replace(
            self.objective_config, mic_scale=scales["mic"], hc50_scale=scales["hc50"],
        )
        self.cache_signature["robust_objectives"] = asdict(self.objective_config)
        # Calibration provenance is part of the candidate-cache identity.
        self.cache_signature["objective_calibration"] = {
            name: {key: value for key, value in detail.items() if key != "sequences"}
            for name, detail in details.items()
        }
        self.objective_calibration = {
            "method": "property-specific validation robust-log10 prediction IQR",
            "minimum_scale": minimum_scale,
            "objectives": asdict(self.objective_config),
            "calibration": details,
            "predictor_signature": dict(self.cache_signature),
        }
        return self.objective_calibration

    def guidance_objectives(
        self,
        probabilities: tf.Tensor,
        lengths: tf.Tensor,
    ) -> tf.Tensor:
        """Return robust, fixed-scale Softplus minimization objectives."""

        return self.objective_components(probabilities, lengths)["objectives"]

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
                species=self.species,
                mic_um_by_species=empty_species,
                log10_mic_by_species=empty_species,
                standardized_log10_mic_by_species=empty_species,
                standardized_mic_uncertainty_by_species=empty_species,
                log10_mic_uncertainty_by_species=empty_species,
                broad_log10_mic_score=empty,
                broad_log10_mic_uncertainty=empty,
                robust_log10_mic_by_species=empty_species,
                robust_broad_log10_mic=empty,
                log10_hc50=empty,
                hc50_um=empty,
                standardized_log10_hc50=empty,
                standardized_hc50_uncertainty=empty,
                log10_hc50_uncertainty=empty,
                robust_log10_hc50=empty,
                mic_target_loss=empty,
                hc50_target_loss=empty,
                mic_support_distance=empty,
                hc50_support_distance=empty,
                mic_ood_penalty=empty,
                hc50_ood_penalty=empty,
                objectives=np.empty((0, 2), dtype=np.float32),
            )
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        probabilities, lengths = one_hot_inputs(normalized, self.max_length)
        component_batches: dict[str, list[np.ndarray]] = {}
        for start in range(0, len(normalized), batch_size):
            stop = min(start + batch_size, len(normalized))
            components = self.objective_components(
                tf.convert_to_tensor(probabilities[start:stop], dtype=tf.float32),
                tf.convert_to_tensor(lengths[start:stop], dtype=tf.int32),
            )
            for name, value in components.items():
                component_batches.setdefault(name, []).append(
                    np.asarray(value.numpy(), dtype=np.float32)
                )
        values = {
            name: np.concatenate(parts, axis=0)
            for name, parts in component_batches.items()
        }
        if not all(np.all(np.isfinite(value)) for value in values.values()):
            raise RuntimeError("A property predictor returned a non-finite value.")
        mic_um = np.power(
            10.0,
            np.clip(values["mic_log"], -8.0, 8.0),
        )
        hc50_um = np.power(
            10.0,
            np.clip(values["hc50_log"], -8.0, 8.0),
        )
        return PropertyPrediction(
            species=self.species,
            mic_um_by_species=mic_um.astype(np.float32),
            log10_mic_by_species=values["mic_log"],
            standardized_log10_mic_by_species=values["mic_z"],
            standardized_mic_uncertainty_by_species=values[
                "mic_z_uncertainty"
            ],
            log10_mic_uncertainty_by_species=values["mic_log_uncertainty"],
            broad_log10_mic_score=values["broad_mic"],
            broad_log10_mic_uncertainty=values["broad_mic_uncertainty"],
            robust_log10_mic_by_species=values["robust_mic_log"],
            robust_broad_log10_mic=values["robust_broad_mic"],
            log10_hc50=values["hc50_log"],
            hc50_um=hc50_um.astype(np.float32),
            standardized_log10_hc50=values["hc50_z"],
            standardized_hc50_uncertainty=values["hc50_z_uncertainty"],
            log10_hc50_uncertainty=values["hc50_log_uncertainty"],
            robust_log10_hc50=values["robust_hc50_log"],
            mic_target_loss=values["mic_target_loss"],
            hc50_target_loss=values["hc50_target_loss"],
            mic_support_distance=values["mic_support_distance"],
            hc50_support_distance=values["hc50_support_distance"],
            mic_ood_penalty=values["mic_ood_penalty"],
            hc50_ood_penalty=values["hc50_ood_penalty"],
            objectives=values["objectives"],
        )


__all__ = [
    "DEFAULT_SPECIES",
    "DifferentiablePropertyPredictor",
    "ExpectedTokenEmbedding",
    "LengthMask",
    "PropertyPrediction",
    "RobustObjectiveConfig",
    "SoftPhysicochemicalFeatures",
    "build_hc50_audit_model",
    "build_hc50_model",
    "build_mic_audit_model",
    "build_mic_model",
    "load_hc50_rows",
    "load_mic_rows",
    "load_pretrained_property_encoder",
    "one_hot_inputs",
    "pairwise_ranking_loss",
    "per_species_statistics",
    "regression_loss",
    "regression_metrics",
    "scalar_statistics",
    "similarity_group_split",
]
