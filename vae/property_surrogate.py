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


PROPERTY_NAMES = ("broad_mic_score", "log10_hc50", "p_soluble")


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
    similarity_kmer_size: int = 3
    similarity_jaccard_threshold: float = 0.50
    min_mean_spearman: float = 0.10
    max_mean_normalized_rmse: float = 1.10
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
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive.")
        if self.max_samples < self.min_samples:
            raise ValueError("max_samples must be at least min_samples.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive and finite.")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be strictly between 0 and 1.")
        if not 0.0 <= self.similarity_jaccard_threshold <= 1.0:
            raise ValueError("similarity_jaccard_threshold must be in [0, 1].")
        if not -1.0 <= self.min_mean_spearman <= 1.0:
            raise ValueError("min_mean_spearman must be in [-1, 1].")
        if (
            not math.isfinite(self.max_mean_normalized_rmse)
            or self.max_mean_normalized_rmse <= 0.0
        ):
            raise ValueError("max_mean_normalized_rmse must be positive and finite.")


@dataclass(frozen=True)
class PropertyDataset:
    """Sequences paired with frozen-predictor property values."""

    sequences: tuple[str, ...]
    values: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float32)
        if values.shape != (len(self.sequences), len(PROPERTY_NAMES)):
            raise ValueError("Property values must have shape [N, 3].")
        if not np.all(np.isfinite(values)):
            raise ValueError("Property values contain non-finite entries.")
        object.__setattr__(self, "values", values)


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
    scaler: PropertyScaler
    split_metadata: dict[str, object]


def property_dataset_from_records(
    sequences: Sequence[str],
    records: Sequence[Mapping[str, object]],
) -> PropertyDataset:
    """Extract complete official property predictions from evaluator records."""

    if len(sequences) != len(records):
        raise ValueError("sequences and records must have equal length.")
    unique: dict[str, tuple[float, float, float]] = {}
    for sequence, record in zip(sequences, records):
        try:
            broad_mic = float(record["broad_mic_score"])
            hc50_um = float(record["hc50_um"])
            p_soluble = float(record["p_soluble"])
        except (KeyError, TypeError, ValueError):
            continue
        if (
            not math.isfinite(broad_mic)
            or not math.isfinite(hc50_um)
            or hc50_um <= 0.0
            or not math.isfinite(p_soluble)
            or not 0.0 <= p_soluble <= 1.0
        ):
            continue
        normalized = normalize_sequence(sequence)
        unique.setdefault(
            normalized,
            (broad_mic, math.log10(hc50_um), p_soluble),
        )
    values = np.asarray(tuple(unique.values()), dtype=np.float32).reshape((-1, 3))
    return PropertyDataset(tuple(unique), values)


def merge_property_datasets(*datasets: PropertyDataset) -> PropertyDataset:
    """Merge datasets by sequence while retaining the first frozen prediction."""

    merged: dict[str, np.ndarray] = {}
    for dataset in datasets:
        for sequence, values in zip(dataset.sequences, dataset.values):
            merged.setdefault(sequence, values.copy())
    values = np.asarray(tuple(merged.values()), dtype=np.float32).reshape((-1, 3))
    return PropertyDataset(tuple(merged), values)


def _kmers(sequence: str, size: int) -> frozenset[str]:
    if len(sequence) < size:
        return frozenset((sequence,))
    return frozenset(sequence[index : index + size] for index in range(len(sequence) - size + 1))


def _similarity_groups(
    sequences: Sequence[str],
    *,
    kmer_size: int,
    jaccard_threshold: float,
) -> np.ndarray:
    """Greedily group related sequences using amino-acid k-mer Jaccard overlap."""

    representatives: list[frozenset[str]] = []
    inverted_index: dict[str, set[int]] = {}
    groups = np.empty(len(sequences), dtype=np.int32)
    for index, sequence in enumerate(sequences):
        signature = _kmers(sequence, kmer_size)
        candidates: set[int] = set()
        for kmer in signature:
            candidates.update(inverted_index.get(kmer, ()))
        best_group: int | None = None
        best_similarity = -1.0
        for group in candidates:
            representative = representatives[group]
            union_size = len(signature | representative)
            similarity = len(signature & representative) / max(union_size, 1)
            if similarity >= jaccard_threshold and similarity > best_similarity:
                best_group = group
                best_similarity = similarity
        if best_group is None:
            best_group = len(representatives)
            representatives.append(signature)
            for kmer in signature:
                inverted_index.setdefault(kmer, set()).add(best_group)
        groups[index] = best_group
    return groups


def _grouped_split(
    groups: np.ndarray,
    *,
    validation_fraction: float,
    seed: int,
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
    for group in shuffled:
        group_count = int(np.count_nonzero(groups == group))
        if validation_count >= target_count and validation_groups:
            break
        validation_groups.append(int(group))
        validation_count += group_count
    if len(validation_groups) == len(unique_groups):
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
) -> SurrogateTrainingData:
    """Cap, similarity-split, encode, and standardize surrogate training data."""

    if len(dataset.sequences) < config.min_samples:
        raise ValueError(
            f"At least {config.min_samples} property-labelled sequences are required; "
            f"received {len(dataset.sequences)}."
        )
    rng = np.random.default_rng(config.seed)
    if len(dataset.sequences) > config.max_samples:
        selected = np.sort(
            rng.choice(
                len(dataset.sequences),
                size=config.max_samples,
                replace=False,
            )
        )
    else:
        selected = np.arange(len(dataset.sequences), dtype=np.int64)
    sequences = tuple(dataset.sequences[index] for index in selected)
    values = dataset.values[selected]
    groups = _similarity_groups(
        sequences,
        kmer_size=config.similarity_kmer_size,
        jaccard_threshold=config.similarity_jaccard_threshold,
    )
    train_indices, validation_indices = _grouped_split(
        groups,
        validation_fraction=config.validation_fraction,
        seed=config.seed,
    )
    train_values = values[train_indices]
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
        scaler=scaler,
        split_metadata={
            "method": "greedy amino-acid k-mer Jaccard similarity groups",
            "kmer_size": config.similarity_kmer_size,
            "jaccard_threshold": config.similarity_jaccard_threshold,
            "available_examples": len(dataset.sequences),
            "used_examples": len(sequences),
            "similarity_groups": int(len(np.unique(groups))),
            "training_examples": int(len(train_indices)),
            "validation_examples": int(len(validation_indices)),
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


def train_property_surrogate(
    encoder: keras.Model,
    data: SurrogateTrainingData,
    config: PropertySurrogateConfig,
    *,
    existing_model_path: str | Path | None = None,
) -> tuple[keras.Model, dict[str, object]]:
    """Train g(z) against labels produced by the frozen sequence predictors."""

    latent_dim = int(encoder.output_shape[0][-1])
    if existing_model_path is not None and Path(existing_model_path).is_file():
        model = keras.models.load_model(existing_model_path, compile=False)
        if int(model.input_shape[-1]) != latent_dim or int(model.output_shape[-1]) != 3:
            raise ValueError("Existing surrogate shape does not match the current VAE.")
    else:
        model = build_property_surrogate(latent_dim, config)
    train_z = _encode_means(encoder, data.train_tokens, config.batch_size)
    validation_z = _encode_means(
        encoder,
        data.validation_tokens,
        config.batch_size,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(config.learning_rate),
        loss="mse",
    )
    history = model.fit(
        train_z,
        data.train_targets,
        validation_data=(validation_z, data.validation_targets),
        epochs=config.pretrain_epochs,
        batch_size=config.batch_size,
        shuffle=True,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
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


def evaluate_property_surrogate(
    encoder: keras.Model,
    model: keras.Model,
    data: SurrogateTrainingData,
    config: PropertySurrogateConfig,
) -> dict[str, object]:
    """Evaluate surrogate fidelity on held-out similarity groups."""

    validation_z = _encode_means(
        encoder,
        data.validation_tokens,
        config.batch_size,
    )
    predicted_standardized = np.asarray(
        model.predict(validation_z, batch_size=config.batch_size, verbose=0),
        dtype=np.float32,
    )
    observed = data.scaler.inverse_transform(data.validation_targets)
    predicted = data.scaler.inverse_transform(predicted_standardized)
    per_property: dict[str, dict[str, float | int | None]] = {}
    normalized_rmse: list[float] = []
    spearman_values: list[float] = []
    for index, name in enumerate(PROPERTY_NAMES):
        residual = predicted[:, index] - observed[:, index]
        rmse = float(np.sqrt(np.mean(np.square(residual))))
        pearson = _correlation(observed[:, index], predicted[:, index])
        spearman = _correlation(
            rankdata(observed[:, index]),
            rankdata(predicted[:, index]),
        )
        normalized = rmse / float(data.scaler.scale[index])
        normalized_rmse.append(normalized)
        if spearman is not None:
            spearman_values.append(spearman)
        per_property[name] = {
            "n": len(observed),
            "mae": float(np.mean(np.abs(residual))),
            "rmse": rmse,
            "normalized_rmse": normalized,
            "pearson_r": pearson,
            "spearman_r": spearman,
        }
    mean_spearman = float(np.mean(spearman_values)) if spearman_values else -1.0
    mean_normalized_rmse = float(np.mean(normalized_rmse))
    accepted = bool(
        mean_spearman >= config.min_mean_spearman
        and mean_normalized_rmse <= config.max_mean_normalized_rmse
    )
    return {
        "accepted": accepted,
        "mean_spearman_r": mean_spearman,
        "mean_normalized_rmse": mean_normalized_rmse,
        "minimum_mean_spearman_r": config.min_mean_spearman,
        "maximum_mean_normalized_rmse": config.max_mean_normalized_rmse,
        "properties": per_property,
    }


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
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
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
