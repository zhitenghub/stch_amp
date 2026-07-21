from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.stats import rankdata
from tensorflow import keras
from tensorflow.keras import layers

from ..sequence.fasta_utils import encode_sequences, normalize_sequence
from ..sequence.similarity_groups import kmer_jaccard_groups, merge_group_labels


PROPERTY_NAMES = ("broad_activity_score", "log10_hc50", "p_soluble")


@dataclass(frozen=True)
class PropertySurrogateConfig:
    """Training and validation settings for the latent property surrogate."""

    hidden_dim: int = 128
    bottleneck_dim: int = 64
    dropout: float = 0.10
    learning_rate: float = 3e-4
    pretrain_epochs: int = 40
    batch_size: int = 128
    validation_fraction: float = 0.20
    early_stopping_patience: int = 8
    min_samples: int = 64
    max_samples: int = 4096
    max_fallback_to_sampled_ratio: float = 3.0
    min_sampled_validation_examples: int = 8
    similarity_kmer_size: int = 3
    similarity_jaccard_threshold: float = 0.50
    min_passing_properties: int = 2
    min_property_spearman: float = 0.10
    max_property_normalized_rmse: float = 1.10
    min_noncatastrophic_spearman: float = -0.25
    max_noncatastrophic_normalized_rmse: float = 2.0
    seed: int = 41
    show_progress: bool = False

    def __post_init__(self) -> None:
        for name in (
            "hidden_dim",
            "bottleneck_dim",
            "pretrain_epochs",
            "batch_size",
            "early_stopping_patience",
            "min_samples",
            "max_samples",
            "similarity_kmer_size",
            "min_passing_properties",
            "min_sampled_validation_examples",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive.")
        if self.max_samples < self.min_samples:
            raise ValueError("max_samples must be at least min_samples.")
        if (
            not math.isfinite(self.max_fallback_to_sampled_ratio)
            or self.max_fallback_to_sampled_ratio < 0.0
        ):
            raise ValueError(
                "max_fallback_to_sampled_ratio must be finite and non-negative."
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive and finite.")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be strictly between 0 and 1.")
        if not 0.0 < self.similarity_jaccard_threshold <= 1.0:
            raise ValueError("similarity_jaccard_threshold must be in (0, 1].")
        if self.min_passing_properties > len(PROPERTY_NAMES):
            raise ValueError("min_passing_properties cannot exceed three.")
        for name in (
            "min_property_spearman",
            "min_noncatastrophic_spearman",
        ):
            if not -1.0 <= float(getattr(self, name)) <= 1.0:
                raise ValueError(f"{name} must be in [-1, 1].")
        if self.min_noncatastrophic_spearman > self.min_property_spearman:
            raise ValueError(
                "min_noncatastrophic_spearman cannot exceed min_property_spearman."
            )
        for name in (
            "max_property_normalized_rmse",
            "max_noncatastrophic_normalized_rmse",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite.")
        if (
            self.max_noncatastrophic_normalized_rmse
            < self.max_property_normalized_rmse
        ):
            raise ValueError(
                "max_noncatastrophic_normalized_rmse cannot be stricter than "
                "max_property_normalized_rmse."
            )


@dataclass(frozen=True)
class PropertyDataset:
    """Sequences paired with frozen-predictor property values."""

    sequences: tuple[str, ...]
    values: np.ndarray
    sampled_latents: np.ndarray | None = None
    sampled_latent_mask: np.ndarray | None = None
    latent_origin_ids: tuple[str | None, ...] = ()
    source_decoder_ids: tuple[str | None, ...] = ()

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float32)
        if values.shape != (len(self.sequences), len(PROPERTY_NAMES)):
            raise ValueError("Property values must have shape [N, 3].")
        if not np.all(np.isfinite(values)):
            raise ValueError("Property values contain non-finite entries.")
        object.__setattr__(self, "values", values)
        count = len(self.sequences)
        if self.sampled_latent_mask is None:
            mask = np.full(count, self.sampled_latents is not None, dtype=bool)
        else:
            mask = np.asarray(self.sampled_latent_mask, dtype=bool).copy()
        if mask.shape != (count,):
            raise ValueError("sampled_latent_mask must have shape [N].")
        latents = self.sampled_latents
        if latents is None:
            if np.any(mask):
                raise ValueError("sampled_latent_mask cannot be true without latents.")
        else:
            latents = np.asarray(latents, dtype=np.float32).copy()
            if latents.ndim != 2 or latents.shape[0] != count:
                raise ValueError("sampled_latents must have shape [N, latent_dim].")
            if not np.all(np.isfinite(latents)):
                raise ValueError("sampled_latents contain non-finite entries.")
            latents.setflags(write=False)
        origins = self.latent_origin_ids or (None,) * count
        decoder_ids = self.source_decoder_ids or (None,) * count
        if len(origins) != count or len(decoder_ids) != count:
            raise ValueError("Latent origin and decoder identifiers must have length N.")
        if np.any(mask) and any(
            not decoder_ids[index] for index in np.flatnonzero(mask)
        ):
            raise ValueError("Every sampled latent must identify its source decoder.")
        mask.setflags(write=False)
        object.__setattr__(self, "sampled_latents", latents)
        object.__setattr__(self, "sampled_latent_mask", mask)
        object.__setattr__(self, "latent_origin_ids", tuple(origins))
        object.__setattr__(self, "source_decoder_ids", tuple(decoder_ids))


@dataclass(frozen=True)
class PropertyScaler:
    """Training-split statistics used to standardize the three properties."""

    mean: np.ndarray
    scale: np.ndarray

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float32).reshape(-1)
        scale = np.asarray(self.scale, dtype=np.float32).reshape(-1)
        if mean.shape != (3,) or scale.shape != (3,):
            raise ValueError("Property scaler vectors must have shape [3].")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)):
            raise ValueError("Property scaler contains non-finite values.")
        if np.any(scale <= 0.0):
            raise ValueError("Property scaler values must be positive.")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "scale", scale)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float32) - self.mean) / self.scale

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float32) * self.scale + self.mean

    def to_dict(self) -> dict[str, object]:
        return {
            "property_names": list(PROPERTY_NAMES),
            "mean": self.mean.astype(float).tolist(),
            "scale": self.scale.astype(float).tolist(),
        }


@dataclass(frozen=True)
class SurrogateTrainingData:
    train_sequences: tuple[str, ...]
    validation_sequences: tuple[str, ...]
    train_tokens: np.ndarray
    validation_tokens: np.ndarray
    train_targets: np.ndarray
    validation_targets: np.ndarray
    train_sampled_latents: np.ndarray | None
    validation_sampled_latents: np.ndarray | None
    train_sampled_latent_mask: np.ndarray
    validation_sampled_latent_mask: np.ndarray
    scaler: PropertyScaler
    split_metadata: dict[str, object]


def property_dataset_from_records(
    sequences: Sequence[str],
    records: Sequence[Mapping[str, object]],
    *,
    sampled_latents: np.ndarray | None = None,
    latent_origin_ids: Sequence[str | None] | None = None,
    source_decoder_id: str | None = None,
) -> PropertyDataset:
    """Extract complete official property predictions from evaluator records."""

    if len(sequences) != len(records):
        raise ValueError("sequences and records must have equal length.")
    latent_values = None
    if sampled_latents is not None:
        latent_values = np.asarray(sampled_latents, dtype=np.float32)
        if latent_values.ndim != 2 or latent_values.shape[0] != len(sequences):
            raise ValueError("sampled_latents must align with sequences.")
        if not np.all(np.isfinite(latent_values)):
            raise ValueError("sampled_latents contain non-finite entries.")
        if not source_decoder_id:
            raise ValueError("source_decoder_id is required with sampled_latents.")
    origins = (
        (None,) * len(sequences)
        if latent_origin_ids is None
        else tuple(latent_origin_ids)
    )
    if len(origins) != len(sequences):
        raise ValueError("latent_origin_ids must align with sequences.")

    unique: dict[
        str,
        tuple[tuple[float, float, float], np.ndarray | None, str | None],
    ] = {}
    for index, (sequence, record) in enumerate(zip(sequences, records)):
        if "solrnn_in_domain" in record and not bool(
            record["solrnn_in_domain"]
        ):
            continue
        try:
            activity_key = (
                "broad_activity_score"
                if "broad_activity_score" in record
                else "broad_mic_score"
            )
            broad_activity = float(record[activity_key])
            hc50_um = float(record["hc50_um"])
            p_soluble = float(record["p_soluble"])
        except (KeyError, TypeError, ValueError):
            continue
        if (
            not math.isfinite(broad_activity)
            or not math.isfinite(hc50_um)
            or hc50_um <= 0.0
            or not math.isfinite(p_soluble)
            or not 0.0 <= p_soluble <= 1.0
        ):
            continue
        normalized = normalize_sequence(sequence)
        unique.setdefault(
            normalized,
            (
                (broad_activity, math.log10(hc50_um), p_soluble),
                None if latent_values is None else latent_values[index].copy(),
                origins[index],
            ),
        )
    values = np.asarray(
        [entry[0] for entry in unique.values()], dtype=np.float32
    ).reshape((-1, 3))
    if latent_values is None:
        return PropertyDataset(tuple(unique), values)
    latents = np.asarray(
        [entry[1] for entry in unique.values()], dtype=np.float32
    ).reshape((-1, latent_values.shape[1]))
    return PropertyDataset(
        tuple(unique),
        values,
        sampled_latents=latents,
        sampled_latent_mask=np.ones(len(unique), dtype=bool),
        latent_origin_ids=tuple(entry[2] for entry in unique.values()),
        source_decoder_ids=(str(source_decoder_id),) * len(unique),
    )


def merge_property_datasets(*datasets: PropertyDataset) -> PropertyDataset:
    """Merge by sequence, retaining labels and the newest sampled latent."""

    merged: dict[
        str,
        tuple[np.ndarray, np.ndarray | None, str | None, str | None],
    ] = {}
    latent_dim: int | None = None
    for dataset in datasets:
        if dataset.sampled_latents is not None:
            width = int(dataset.sampled_latents.shape[1])
            if latent_dim is not None and width != latent_dim:
                raise ValueError("Property datasets use inconsistent latent dimensions.")
            latent_dim = width
        for index, (sequence, values) in enumerate(
            zip(dataset.sequences, dataset.values)
        ):
            previous = merged.get(sequence)
            if previous is None:
                merged[sequence] = (values.copy(), None, None, None)
            if bool(dataset.sampled_latent_mask[index]):
                if dataset.sampled_latents is None:
                    raise RuntimeError("Latent mask is true but latent data are missing.")
                merged[sequence] = (
                    merged[sequence][0],
                    dataset.sampled_latents[index].copy(),
                    dataset.latent_origin_ids[index],
                    dataset.source_decoder_ids[index],
                )
    values = np.asarray(
        [entry[0] for entry in merged.values()], dtype=np.float32
    ).reshape((-1, 3))
    if latent_dim is None:
        return PropertyDataset(tuple(merged), values)
    masks = np.asarray(
        [entry[1] is not None for entry in merged.values()], dtype=bool
    )
    latents = np.zeros((len(merged), latent_dim), dtype=np.float32)
    for index, entry in enumerate(merged.values()):
        if entry[1] is not None:
            latents[index] = entry[1]
    return PropertyDataset(
        tuple(merged),
        values,
        sampled_latents=latents,
        sampled_latent_mask=masks,
        latent_origin_ids=tuple(entry[2] for entry in merged.values()),
        source_decoder_ids=tuple(entry[3] for entry in merged.values()),
    )


def _grouped_split(
    groups: np.ndarray,
    *,
    validation_fraction: float,
    seed: int,
    preferred_mask: np.ndarray | None = None,
    min_preferred_validation: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError(
            "Property data form only one similarity group; an independent validation "
            "split cannot be created."
        )
    rng = np.random.default_rng(seed)
    shuffled = unique_groups.copy()
    rng.shuffle(shuffled)
    target_count = max(1, int(round(len(groups) * validation_fraction)))
    validation_groups: list[int] = []
    validation_count = 0
    preferred = (
        np.zeros(len(groups), dtype=bool)
        if preferred_mask is None
        else np.asarray(preferred_mask, dtype=bool)
    )
    if preferred.shape != (len(groups),):
        raise ValueError("preferred_mask must align with groups.")
    if min_preferred_validation < 0:
        raise ValueError("min_preferred_validation cannot be negative.")
    preferred_count = 0
    if min_preferred_validation:
        for group in shuffled:
            group_mask = groups == group
            group_preferred = int(np.count_nonzero(preferred & group_mask))
            if not group_preferred:
                continue
            validation_groups.append(int(group))
            validation_count += int(np.count_nonzero(group_mask))
            preferred_count += group_preferred
            if preferred_count >= min_preferred_validation:
                break
    for group in shuffled:
        if int(group) in validation_groups:
            continue
        group_count = int(np.count_nonzero(groups == group))
        if validation_count >= target_count and validation_groups:
            break
        validation_groups.append(int(group))
        validation_count += group_count
    while len(validation_groups) == len(unique_groups):
        validation_groups.pop()
    validation_mask = np.isin(groups, validation_groups)
    train_indices = np.flatnonzero(~validation_mask)
    validation_indices = np.flatnonzero(validation_mask)
    if not len(train_indices) or not len(validation_indices):
        raise ValueError("Similarity-group property split produced an empty partition.")
    return train_indices, validation_indices


def prepare_surrogate_training_data(
    dataset: PropertyDataset,
    *,
    max_length: int,
    config: PropertySurrogateConfig,
    active_decoder_id: str | None = None,
) -> SurrogateTrainingData:
    """Prepare leakage-resistant data, prioritizing current sampled latents."""

    if len(dataset.sequences) < config.min_samples:
        raise ValueError(
            f"At least {config.min_samples} property-labelled sequences are required; "
            f"received {len(dataset.sequences)}."
        )
    rng = np.random.default_rng(config.seed)
    sampled_mask = np.asarray(dataset.sampled_latent_mask, dtype=bool)
    if active_decoder_id is None:
        current_sampled_mask = np.zeros(len(dataset.sequences), dtype=bool)
    else:
        current_sampled_mask = sampled_mask & np.asarray(
            [decoder_id == active_decoder_id for decoder_id in dataset.source_decoder_ids],
            dtype=bool,
        )
    sampled_indices = np.flatnonzero(current_sampled_mask)
    fallback_indices = np.flatnonzero(~current_sampled_mask)
    if active_decoder_id is not None and not len(sampled_indices):
        raise ValueError(
            "No actual generation latents belong to the active Decoder; g(z) "
            "cannot be validated for latent optimization."
        )
    if len(sampled_indices) > config.max_samples:
        selected = rng.choice(
            sampled_indices,
            size=config.max_samples,
            replace=False,
        )
    else:
        if len(sampled_indices):
            fallback_budget = int(
                math.floor(
                    len(sampled_indices)
                    * config.max_fallback_to_sampled_ratio
                )
            )
        else:
            fallback_budget = config.max_samples
        fallback_count = min(
            len(fallback_indices),
            max(0, config.max_samples - len(sampled_indices)),
            max(0, fallback_budget),
        )
        selected_fallback = (
            fallback_indices
            if fallback_count == len(fallback_indices)
            else rng.choice(
                fallback_indices,
                size=fallback_count,
                replace=False,
            )
        )
        selected = np.concatenate((sampled_indices, selected_fallback))
    if len(selected) < config.min_samples:
        raise ValueError(
            f"Only {len(selected)} surrogate examples remain under the configured "
            f"fallback-to-sampled ratio; {config.min_samples} are required."
        )
    selected = np.sort(selected)
    sequences = tuple(dataset.sequences[index] for index in selected)
    values = dataset.values[selected]
    selected_sampled_mask = current_sampled_mask[selected]
    selected_latents = (
        None
        if dataset.sampled_latents is None
        else dataset.sampled_latents[selected]
    )
    selected_origins = tuple(
        dataset.latent_origin_ids[index] if selected_sampled_mask[row] else None
        for row, index in enumerate(selected)
    )
    grouping = kmer_jaccard_groups(
        sequences,
        kmer_size=config.similarity_kmer_size,
        jaccard_threshold=config.similarity_jaccard_threshold,
    )
    groups = merge_group_labels(grouping.labels, selected_origins)
    train_indices, validation_indices = _grouped_split(
        groups,
        validation_fraction=config.validation_fraction,
        seed=config.seed,
        preferred_mask=selected_sampled_mask,
        min_preferred_validation=(
            min(config.min_sampled_validation_examples, len(sampled_indices))
            if len(sampled_indices)
            else 0
        ),
    )
    if active_decoder_id is not None:
        bounded_partitions: list[np.ndarray] = []
        for partition_indices in (train_indices, validation_indices):
            actual_indices = partition_indices[
                selected_sampled_mask[partition_indices]
            ]
            fallback_indices_in_partition = partition_indices[
                ~selected_sampled_mask[partition_indices]
            ]
            fallback_limit = int(
                math.floor(
                    len(actual_indices)
                    * config.max_fallback_to_sampled_ratio
                )
            )
            if len(fallback_indices_in_partition) > fallback_limit:
                fallback_indices_in_partition = rng.choice(
                    fallback_indices_in_partition,
                    size=fallback_limit,
                    replace=False,
                )
            bounded_partitions.append(
                np.sort(
                    np.concatenate(
                        (actual_indices, fallback_indices_in_partition)
                    )
                )
            )
        train_indices, validation_indices = bounded_partitions
    if len(train_indices) + len(validation_indices) < config.min_samples:
        raise ValueError(
            "Too few surrogate examples remain after enforcing the fallback-to-"
            "sampled ratio independently in training and held-out data."
        )
    train_values = values[train_indices]
    training_sampled_count = int(
        np.count_nonzero(selected_sampled_mask[train_indices])
    )
    validation_sampled_count = int(
        np.count_nonzero(selected_sampled_mask[validation_indices])
    )
    training_fallback_count = int(len(train_indices) - training_sampled_count)
    validation_fallback_count = int(
        len(validation_indices) - validation_sampled_count
    )
    retained_indices = np.concatenate((train_indices, validation_indices))
    if len(sampled_indices) and (
        training_sampled_count < config.min_sampled_validation_examples
        or validation_sampled_count < config.min_sampled_validation_examples
    ):
        raise ValueError(
            "The similarity-group split cannot place enough actual generation "
            "latents in both training and held-out reliability data."
        )
    standard_deviation = train_values.std(axis=0)
    scaler = PropertyScaler(
        train_values.mean(axis=0),
        np.where(standard_deviation > 1e-6, standard_deviation, 1.0),
    )
    train_sequences = tuple(sequences[index] for index in train_indices)
    validation_sequences = tuple(sequences[index] for index in validation_indices)
    return SurrogateTrainingData(
        train_sequences=train_sequences,
        validation_sequences=validation_sequences,
        train_tokens=encode_sequences(train_sequences, max_length=max_length),
        validation_tokens=encode_sequences(
            validation_sequences,
            max_length=max_length,
        ),
        train_targets=scaler.transform(train_values),
        validation_targets=scaler.transform(values[validation_indices]),
        train_sampled_latents=(
            None if selected_latents is None else selected_latents[train_indices]
        ),
        validation_sampled_latents=(
            None if selected_latents is None else selected_latents[validation_indices]
        ),
        train_sampled_latent_mask=selected_sampled_mask[train_indices],
        validation_sampled_latent_mask=selected_sampled_mask[validation_indices],
        scaler=scaler,
        split_metadata={
            "method": "connected amino-acid k-mer Jaccard groups plus latent origins",
            "kmer_size": config.similarity_kmer_size,
            "jaccard_threshold": config.similarity_jaccard_threshold,
            "available_examples": len(dataset.sequences),
            "used_examples": int(len(train_indices) + len(validation_indices)),
            "similarity_groups": int(len(np.unique(groups))),
            "sequence_similarity_groups": grouping.group_count,
            "candidate_similarity_pairs": grouping.candidate_pairs,
            "largest_sequence_similarity_group": grouping.max_group_size,
            "training_examples": int(len(train_indices)),
            "validation_examples": int(len(validation_indices)),
            "actual_generation_latents": int(
                training_sampled_count + validation_sampled_count
            ),
            "training_actual_generation_latents": int(
                training_sampled_count
            ),
            "validation_actual_generation_latents": int(
                validation_sampled_count
            ),
            "training_encoder_fallback_latents": training_fallback_count,
            "validation_encoder_fallback_latents": validation_fallback_count,
            "encoder_fallback_latents": (
                training_fallback_count + validation_fallback_count
            ),
            "training_fallback_to_sampled_ratio": (
                training_fallback_count / training_sampled_count
                if training_sampled_count
                else None
            ),
            "validation_fallback_to_sampled_ratio": (
                validation_fallback_count / validation_sampled_count
                if validation_sampled_count
                else None
            ),
            "stale_decoder_latents_falling_back": int(
                np.count_nonzero(
                    sampled_mask[selected[retained_indices]]
                    & ~selected_sampled_mask[retained_indices]
                )
            ),
            "active_decoder_id": active_decoder_id,
            "sequence_overlap": len(set(train_sequences) & set(validation_sequences)),
        },
    )


def build_property_surrogate(
    latent_dim: int,
    config: PropertySurrogateConfig,
) -> keras.Model:
    """Build the three-output MLP g(z)."""

    latent = keras.Input(shape=(latent_dim,), name="latent_z")
    states = layers.LayerNormalization(name="surrogate_input_norm")(latent)
    states = layers.Dense(
        config.hidden_dim,
        activation="gelu",
        name="surrogate_hidden",
    )(states)
    states = layers.Dropout(config.dropout, name="surrogate_dropout")(states)
    states = layers.Dense(
        config.bottleneck_dim,
        activation="gelu",
        name="surrogate_bottleneck",
    )(states)
    predictions = layers.Dense(3, name="standardized_properties")(states)
    return keras.Model(latent, predictions, name="latent_property_surrogate")


def _encode_means(encoder: keras.Model, tokens: np.ndarray, batch_size: int) -> np.ndarray:
    outputs = encoder.predict(tokens, batch_size=batch_size, verbose=0)
    if not isinstance(outputs, (list, tuple)) or len(outputs) < 1:
        raise RuntimeError("VAE encoder did not return z_mean.")
    return np.asarray(outputs[0], dtype=np.float32)


def _resolve_surrogate_latents(
    encoder: keras.Model,
    tokens: np.ndarray,
    sampled_latents: np.ndarray | None,
    sampled_mask: np.ndarray,
    *,
    batch_size: int,
) -> np.ndarray:
    """Use actual generation latents when available, otherwise Encoder means."""

    encoded = _encode_means(encoder, tokens, batch_size)
    mask = np.asarray(sampled_mask, dtype=bool)
    if mask.shape != (len(encoded),):
        raise ValueError("sampled latent mask does not align with encoded sequences.")
    if not np.any(mask):
        return encoded
    if sampled_latents is None:
        raise ValueError("sampled latents are missing for rows marked as sampled.")
    direct = np.asarray(sampled_latents, dtype=np.float32)
    if direct.shape != encoded.shape:
        raise ValueError("sampled latent shape does not match the current Encoder.")
    resolved = encoded.copy()
    resolved[mask] = direct[mask]
    return resolved


def train_property_surrogate(
    encoder: keras.Model,
    data: SurrogateTrainingData,
    config: PropertySurrogateConfig,
) -> tuple[keras.Model, dict[str, object]]:
    """Train a fresh g(z) while keeping reliability data entirely held out."""

    latent_dim = int(encoder.output_shape[0][-1])
    model = build_property_surrogate(latent_dim, config)
    train_z = _resolve_surrogate_latents(
        encoder,
        data.train_tokens,
        data.train_sampled_latents,
        data.train_sampled_latent_mask,
        batch_size=config.batch_size,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(config.learning_rate),
        loss="mse",
    )
    history = model.fit(
        train_z,
        data.train_targets,
        epochs=config.pretrain_epochs,
        batch_size=config.batch_size,
        shuffle=True,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="loss",
                patience=config.early_stopping_patience,
                restore_best_weights=True,
            )
        ],
        verbose=1 if config.show_progress else 0,
    )
    metrics = evaluate_property_surrogate(encoder, model, data, config)
    metrics["pretrain_epochs_completed"] = len(history.history.get("loss", []))
    return model, metrics


def _correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or float(np.std(left)) <= 1e-12 or float(np.std(right)) <= 1e-12:
        return None
    value = float(np.corrcoef(left, right)[0, 1])
    return value if math.isfinite(value) else None


def _summarize_predictions(
    observed: np.ndarray,
    predicted: np.ndarray,
    *,
    scaler: PropertyScaler,
    config: PropertySurrogateConfig,
) -> dict[str, object]:
    """Summarize three-property fidelity for one validation domain."""

    if observed.shape != predicted.shape or observed.ndim != 2:
        raise ValueError("Observed and predicted properties must share shape [N, 3].")
    if observed.shape[1] != len(PROPERTY_NAMES) or not len(observed):
        raise ValueError("At least one three-property validation row is required.")
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(predicted)):
        raise ValueError("Surrogate validation contains non-finite property values.")

    per_property: dict[str, dict[str, float | int | bool | None]] = {}
    normalized_rmse: list[float] = []
    spearman_values: list[float] = []
    passing_properties: list[str] = []
    catastrophic_properties: list[str] = []
    for index, name in enumerate(PROPERTY_NAMES):
        residual = predicted[:, index] - observed[:, index]
        rmse = float(np.sqrt(np.mean(np.square(residual))))
        pearson = _correlation(observed[:, index], predicted[:, index])
        spearman = _correlation(
            rankdata(observed[:, index]),
            rankdata(predicted[:, index]),
        )
        normalized = rmse / float(scaler.scale[index])
        normalized_rmse.append(normalized)
        if spearman is not None:
            spearman_values.append(spearman)
        passing = bool(
            spearman is not None
            and spearman >= config.min_property_spearman
            and normalized <= config.max_property_normalized_rmse
        )
        noncatastrophic = bool(
            (spearman is None or spearman >= config.min_noncatastrophic_spearman)
            and normalized <= config.max_noncatastrophic_normalized_rmse
        )
        if passing:
            passing_properties.append(name)
        if not noncatastrophic:
            catastrophic_properties.append(name)
        per_property[name] = {
            "n": len(observed),
            "mae": float(np.mean(np.abs(residual))),
            "rmse": rmse,
            "normalized_rmse": normalized,
            "pearson_r": pearson,
            "spearman_r": spearman,
            "passes_reliability_thresholds": passing,
            "noncatastrophic": noncatastrophic,
        }
    return {
        "accepted": bool(
            len(passing_properties) >= config.min_passing_properties
            and not catastrophic_properties
        ),
        "n": len(observed),
        "mean_spearman_r": (
            float(np.mean(spearman_values)) if spearman_values else -1.0
        ),
        "mean_normalized_rmse": float(np.mean(normalized_rmse)),
        "passing_property_count": len(passing_properties),
        "minimum_passing_property_count": config.min_passing_properties,
        "passing_properties": passing_properties,
        "nonpassing_properties": [
            name for name in PROPERTY_NAMES if name not in passing_properties
        ],
        "catastrophic_properties": catastrophic_properties,
        "property_reliability_thresholds": {
            "minimum_spearman_r": config.min_property_spearman,
            "maximum_normalized_rmse": config.max_property_normalized_rmse,
        },
        "property_noncatastrophic_thresholds": {
            "minimum_spearman_r": config.min_noncatastrophic_spearman,
            "maximum_normalized_rmse": config.max_noncatastrophic_normalized_rmse,
        },
        "properties": per_property,
    }


def evaluate_property_surrogate(
    encoder: keras.Model,
    model: keras.Model,
    data: SurrogateTrainingData,
    config: PropertySurrogateConfig,
) -> dict[str, object]:
    """Evaluate surrogate fidelity on held-out similarity groups."""

    validation_z = _resolve_surrogate_latents(
        encoder,
        data.validation_tokens,
        data.validation_sampled_latents,
        data.validation_sampled_latent_mask,
        batch_size=config.batch_size,
    )
    predicted_standardized = np.asarray(
        model.predict(validation_z, batch_size=config.batch_size, verbose=0),
        dtype=np.float32,
    )
    observed = data.scaler.inverse_transform(data.validation_targets)
    predicted = data.scaler.inverse_transform(predicted_standardized)
    metrics = _summarize_predictions(
        observed,
        predicted,
        scaler=data.scaler,
        config=config,
    )
    sampled_mask = np.asarray(data.validation_sampled_latent_mask, dtype=bool)
    sampled_validation_count = int(np.count_nonzero(sampled_mask))
    sampled_total_count = sampled_validation_count + int(
        np.count_nonzero(data.train_sampled_latent_mask)
    )
    sampled_metrics: dict[str, object] | None = None
    sampled_required = sampled_total_count > 0
    if sampled_required:
        if sampled_validation_count < config.min_sampled_validation_examples:
            sampled_metrics = {
                "accepted": False,
                "n": sampled_validation_count,
                "reason": "insufficient_actual_generation_latents_in_validation",
                "minimum_required": config.min_sampled_validation_examples,
            }
        else:
            sampled_metrics = _summarize_predictions(
                observed[sampled_mask],
                predicted[sampled_mask],
                scaler=data.scaler,
                config=config,
            )
        metrics["accepted"] = bool(
            metrics["accepted"] and sampled_metrics["accepted"]
        )
    metrics["actual_generation_latent_validation_required"] = sampled_required
    metrics["actual_generation_latent_validation"] = sampled_metrics
    return metrics


def _json_safe(value: object) -> object:
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def save_property_surrogate(
    model: keras.Model,
    output_dir: str | Path,
    *,
    data: SurrogateTrainingData,
    config: PropertySurrogateConfig,
    metrics: Mapping[str, object],
) -> tuple[Path, Path]:
    """Save g(z), training-only scaling statistics, split details, and metrics."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "property_surrogate.keras"
    metadata_path = output_dir / "property_surrogate_metadata.json"
    model.save(model_path)
    metadata = {
        "model_type": "latent_three_property_surrogate",
        "target_source": "frozen sequence predictors, not experimental measurements",
        "config": asdict(config),
        "scaler": data.scaler.to_dict(),
        "split": data.split_metadata,
        "metrics": dict(metrics),
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(
            _json_safe(metadata),
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    return model_path, metadata_path


__all__ = [
    "PROPERTY_NAMES",
    "PropertyDataset",
    "PropertyScaler",
    "PropertySurrogateConfig",
    "SurrogateTrainingData",
    "build_property_surrogate",
    "evaluate_property_surrogate",
    "merge_property_datasets",
    "prepare_surrogate_training_data",
    "property_dataset_from_records",
    "save_property_surrogate",
    "train_property_surrogate",
]
