"""Pretrain a soft-input peptide encoder with masked amino-acid prediction.

The input is the locally prepared AMPSphere short-peptide CSV. Masked residues
are represented by an all-zero probability vector while explicit sequence
lengths distinguish them from padding. The saved encoder therefore accepts the
same amino-acid probability matrices used by the differentiable MIC and HC50
predictors.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterator

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from ..config_io import load_config, resolve_path
from ..reproducibility import set_global_determinism
from ..sequence.fasta_utils import (
    VOCAB_SIZE,
    encode_sequences,
    is_standard_sequence,
    normalize_sequence,
)
from ..train import exact_sequence_group_split
from ..vae.seq_vae import MaskedMeanPooling, TransformerBlock
from .property_model import ExpectedTokenEmbedding, LengthMask


LOGGER = logging.getLogger(__name__)
PROJECT_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ShortSequenceData:
    """Validated short sequences and input accounting."""

    sequences: tuple[str, ...]
    rows_read: int
    duplicates_removed: int
    minimum_length: int
    maximum_length: int


@dataclass(frozen=True)
class EpochMetrics:
    """Masked-token metrics for one training or validation epoch."""

    loss: float
    accuracy: float
    masked_tokens: int


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_short_sequences(
    path: str | Path,
    *,
    sequence_column: str = "sequence",
    minimum_length: int = 11,
    maximum_length: int = 19,
    max_sequences: int | None = None,
) -> ShortSequenceData:
    """Load, validate, and deduplicate a prepared short-peptide CSV.

    The pretraining file is expected to be a clean local artifact. Invalid
    amino acids and out-of-range lengths therefore raise an error instead of
    being silently filtered.
    """

    path = Path(path)
    if minimum_length < 1 or maximum_length < minimum_length:
        raise ValueError("The configured peptide length range is invalid.")
    if max_sequences is not None and max_sequences < 1:
        raise ValueError("data.max_sequences must be positive when provided.")

    sequences: dict[str, None] = {}
    rows_read = 0
    duplicate_count = 0
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if sequence_column not in (reader.fieldnames or []):
            raise ValueError(
                f"Column {sequence_column!r} was not found in {path}."
            )
        for row_number, row in enumerate(reader, start=2):
            rows_read += 1
            raw_sequence = row.get(sequence_column)
            if raw_sequence is None:
                raise ValueError(
                    f"{path} row {row_number} has no {sequence_column!r} value."
                )
            sequence = normalize_sequence(raw_sequence)
            if not is_standard_sequence(sequence):
                raise ValueError(
                    f"{path} row {row_number} contains a non-standard peptide."
                )
            if not minimum_length <= len(sequence) <= maximum_length:
                raise ValueError(
                    f"{path} row {row_number} has length {len(sequence)}; "
                    f"expected {minimum_length}-{maximum_length} aa."
                )
            if sequence in sequences:
                duplicate_count += 1
                continue
            sequences[sequence] = None
            if max_sequences is not None and len(sequences) >= max_sequences:
                break

    if len(sequences) < 2:
        raise ValueError("At least two distinct short peptides are required.")
    return ShortSequenceData(
        sequences=tuple(sequences),
        rows_read=rows_read,
        duplicates_removed=duplicate_count,
        minimum_length=minimum_length,
        maximum_length=maximum_length,
    )


def mask_token_batch(
    tokens: np.ndarray,
    *,
    mask_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert token IDs to soft inputs and erase selected valid residues.

    Returns probability inputs, sequence lengths, original targets, and a
    Boolean mask identifying positions included in the MLM loss.
    """

    tokens = np.asarray(tokens, dtype=np.int32)
    if tokens.ndim != 2 or tokens.shape[0] == 0:
        raise ValueError("tokens must be a non-empty rank-two array.")
    if not 0.0 < mask_fraction < 1.0:
        raise ValueError("mask_fraction must be in (0, 1).")

    valid = tokens != 0
    lengths = valid.sum(axis=1, dtype=np.int32)
    if np.any(lengths < 1):
        raise ValueError("Every pretraining sequence must contain a valid residue.")

    selected = np.logical_and(
        valid,
        rng.random(tokens.shape) < mask_fraction,
    )
    for row_index, length in enumerate(lengths):
        if not selected[row_index].any():
            selected[row_index, int(rng.integers(0, length))] = True

    probabilities = np.eye(VOCAB_SIZE, dtype=np.float32)[tokens]
    probabilities[~valid] = 0.0
    probabilities[selected] = 0.0
    return probabilities, lengths, tokens.copy(), selected


def masked_amino_acid_loss(
    targets: tf.Tensor,
    logits: tf.Tensor,
    selected: tf.Tensor,
) -> tf.Tensor:
    """Return cross-entropy averaged only over masked valid residues."""

    weights = tf.cast(selected, tf.float32)
    per_token = keras.losses.sparse_categorical_crossentropy(
        targets,
        logits,
        from_logits=True,
    )
    return tf.reduce_sum(per_token * weights) / tf.maximum(
        tf.reduce_sum(weights),
        tf.constant(1.0, dtype=tf.float32),
    )


def masked_amino_acid_accuracy(
    targets: tf.Tensor,
    logits: tf.Tensor,
    selected: tf.Tensor,
) -> tf.Tensor:
    """Return accuracy calculated only at masked valid residues."""

    weights = tf.cast(selected, tf.float32)
    predictions = tf.argmax(logits, axis=-1, output_type=targets.dtype)
    correct = tf.cast(tf.equal(predictions, targets), tf.float32)
    return tf.reduce_sum(correct * weights) / tf.maximum(
        tf.reduce_sum(weights),
        tf.constant(1.0, dtype=tf.float32),
    )


def build_property_encoder(
    *,
    max_length: int,
    model_dim: int = 64,
    num_heads: int = 4,
    feed_forward_dim: int = 128,
    transformer_blocks: int = 2,
    dropout: float = 0.1,
) -> keras.Model:
    """Build the reusable soft-input Transformer peptide encoder."""

    if max_length < 1 or model_dim < 1 or transformer_blocks < 1:
        raise ValueError(
            "max_length, model_dim, and transformer_blocks must be positive."
        )
    if num_heads < 1 or feed_forward_dim < 1:
        raise ValueError("num_heads and feed_forward_dim must be positive.")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be in [0, 1).")

    probabilities = keras.Input(
        shape=(max_length, VOCAB_SIZE),
        dtype="float32",
        name="amino_acid_probabilities",
    )
    lengths = keras.Input(shape=(), dtype="int32", name="sequence_lengths")
    mask = LengthMask(max_length, name="property_length_mask")(lengths)
    states = ExpectedTokenEmbedding(
        max_length,
        model_dim,
        name="property_expected_embedding",
    )(probabilities)
    states = layers.Dropout(
        dropout,
        name="property_embedding_dropout",
    )(states)
    for index in range(transformer_blocks):
        states = TransformerBlock(
            model_dim,
            num_heads,
            feed_forward_dim,
            dropout,
            name=f"property_transformer_{index + 1}",
        )(states, mask=mask)
    states = layers.LayerNormalization(
        epsilon=1e-6,
        name="property_sequence_norm",
    )(states)
    pooled = MaskedMeanPooling(name="property_pooling")(states, mask=mask)
    pooled = layers.LayerNormalization(
        epsilon=1e-6,
        name="property_output_norm",
    )(pooled)
    return keras.Model(
        [probabilities, lengths],
        {"sequence_states": states, "pooled": pooled},
        name="pretrained_property_encoder",
    )


def build_masked_amino_acid_model(encoder: keras.Model) -> keras.Model:
    """Attach a masked-amino-acid prediction head to an encoder."""

    outputs = encoder(encoder.inputs)
    logits = layers.Dense(
        VOCAB_SIZE,
        name="masked_amino_acid_logits",
    )(outputs["sequence_states"])
    return keras.Model(
        encoder.inputs,
        logits,
        name="masked_amino_acid_pretrainer",
    )


def _batch_indices(
    count: int,
    batch_size: int,
    *,
    rng: np.random.Generator | None,
) -> Iterator[np.ndarray]:
    indices = np.arange(count, dtype=np.int32)
    if rng is not None:
        rng.shuffle(indices)
    for start in range(0, count, batch_size):
        yield indices[start : start + batch_size]


def _run_epoch(
    model: keras.Model,
    tokens: np.ndarray,
    *,
    batch_size: int,
    mask_fraction: float,
    rng: np.random.Generator,
    optimizer: keras.optimizers.Optimizer | None,
    gradient_clip_norm: float,
    verbose: int,
) -> EpochMetrics:
    batches = list(
        _batch_indices(
            len(tokens),
            batch_size,
            rng=rng if optimizer is not None else None,
        )
    )
    progress = keras.utils.Progbar(len(batches)) if verbose else None
    total_loss = 0.0
    total_correct = 0.0
    total_masked = 0
    for batch_number, indices in enumerate(batches, start=1):
        probabilities, lengths, targets, selected = mask_token_batch(
            tokens[indices],
            mask_fraction=mask_fraction,
            rng=rng,
        )
        inputs = [
            tf.convert_to_tensor(probabilities, dtype=tf.float32),
            tf.convert_to_tensor(lengths, dtype=tf.int32),
        ]
        target_tensor = tf.convert_to_tensor(targets, dtype=tf.int32)
        selected_tensor = tf.convert_to_tensor(selected, dtype=tf.bool)
        if optimizer is None:
            logits = model(inputs, training=False)
            loss = masked_amino_acid_loss(
                target_tensor,
                logits,
                selected_tensor,
            )
        else:
            with tf.GradientTape() as tape:
                logits = model(inputs, training=True)
                loss = masked_amino_acid_loss(
                    target_tensor,
                    logits,
                    selected_tensor,
                )
            gradients = tape.gradient(loss, model.trainable_weights)
            pairs = [
                (gradient, weight)
                for gradient, weight in zip(gradients, model.trainable_weights)
                if gradient is not None
            ]
            if not pairs:
                raise RuntimeError("The MLM model produced no trainable gradient.")
            clipped, _ = tf.clip_by_global_norm(
                [gradient for gradient, _ in pairs],
                gradient_clip_norm,
            )
            optimizer.apply_gradients(
                zip(clipped, [weight for _, weight in pairs])
            )

        accuracy = masked_amino_acid_accuracy(
            target_tensor,
            logits,
            selected_tensor,
        )
        loss_value = float(loss.numpy())
        accuracy_value = float(accuracy.numpy())
        if not math.isfinite(loss_value) or not math.isfinite(accuracy_value):
            raise RuntimeError("Masked-amino-acid training produced a non-finite metric.")
        masked_count = int(selected.sum())
        total_loss += loss_value * masked_count
        total_correct += accuracy_value * masked_count
        total_masked += masked_count
        if progress is not None:
            progress.update(
                batch_number,
                values=[("loss", loss_value), ("accuracy", accuracy_value)],
            )

    if total_masked < 1:
        raise RuntimeError("No masked residues were evaluated.")
    return EpochMetrics(
        loss=total_loss / total_masked,
        accuracy=total_correct / total_masked,
        masked_tokens=total_masked,
    )


def train_masked_amino_acid_model(
    model: keras.Model,
    train_tokens: np.ndarray,
    validation_tokens: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    mask_fraction: float,
    patience: int,
    min_delta: float,
    gradient_clip_norm: float,
    seed: int,
    verbose: int,
) -> tuple[list[dict[str, float | int]], EpochMetrics]:
    """Train with dynamic training masks and a fixed validation mask."""

    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    if learning_rate <= 0.0 or gradient_clip_norm <= 0.0:
        raise ValueError("learning_rate and gradient_clip_norm must be positive.")
    if patience < 0 or min_delta < 0.0:
        raise ValueError("patience and min_delta must be non-negative.")

    optimizer = keras.optimizers.Adam(learning_rate)
    training_rng = np.random.default_rng(seed)
    validation_mask_seed = seed + 1
    best_validation_loss = math.inf
    best_weights: list[np.ndarray] | None = None
    stale_epochs = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, epochs + 1):
        if verbose:
            LOGGER.info("Epoch %d/%d", epoch, epochs)
        train_metrics = _run_epoch(
            model,
            train_tokens,
            batch_size=batch_size,
            mask_fraction=mask_fraction,
            rng=training_rng,
            optimizer=optimizer,
            gradient_clip_norm=gradient_clip_norm,
            verbose=verbose,
        )
        validation_metrics = _run_epoch(
            model,
            validation_tokens,
            batch_size=batch_size,
            mask_fraction=mask_fraction,
            rng=np.random.default_rng(validation_mask_seed),
            optimizer=None,
            gradient_clip_norm=gradient_clip_norm,
            verbose=0,
        )
        record: dict[str, float | int] = {
            "epoch": epoch,
            "loss": train_metrics.loss,
            "accuracy": train_metrics.accuracy,
            "masked_tokens": train_metrics.masked_tokens,
            "val_loss": validation_metrics.loss,
            "val_accuracy": validation_metrics.accuracy,
            "val_masked_tokens": validation_metrics.masked_tokens,
        }
        history.append(record)
        LOGGER.info(
            "Epoch %d/%d: loss=%.6f accuracy=%.4f "
            "val_loss=%.6f val_accuracy=%.4f",
            epoch,
            epochs,
            train_metrics.loss,
            train_metrics.accuracy,
            validation_metrics.loss,
            validation_metrics.accuracy,
        )
        if validation_metrics.loss < best_validation_loss - min_delta:
            best_validation_loss = validation_metrics.loss
            best_weights = [weight.copy() for weight in model.get_weights()]
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                LOGGER.info("Early stopping after epoch %d.", epoch)
                break

    if best_weights is None:
        raise RuntimeError("Masked-amino-acid training produced no valid checkpoint.")
    model.set_weights(best_weights)
    restored = _run_epoch(
        model,
        validation_tokens,
        batch_size=batch_size,
        mask_fraction=mask_fraction,
        rng=np.random.default_rng(validation_mask_seed),
        optimizer=None,
        gradient_clip_norm=gradient_clip_norm,
        verbose=0,
    )
    return history, restored


def _write_history(
    path: Path,
    history: list[dict[str, float | int]],
) -> None:
    if not history:
        raise ValueError("Cannot write an empty training history.")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def _ensure_artifacts_are_writable(
    output_dir: Path,
    artifact_names: tuple[str, ...],
    *,
    overwrite: bool,
) -> None:
    existing = [
        output_dir / name
        for name in artifact_names
        if (output_dir / name).exists()
    ]
    if existing and not overwrite:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Property pretraining would overwrite existing artifacts: {joined}"
        )


def train_from_config(config_path: str | Path) -> dict[str, object]:
    """Run property-encoder pretraining from one JSON configuration."""

    config, base_dir = load_config(config_path)
    data_config = config["data"]
    model_config = config["model"]
    training_config = config["training"]

    seed = int(training_config.get("seed", 23))
    set_global_determinism(seed, tf)
    output_dir = resolve_path(base_dir, training_config["output_dir"])
    artifact_names = (
        "property_encoder.keras",
        "property_encoder.weights.h5",
        "masked_amino_acid_model.keras",
        "pretraining_log.csv",
        "property_encoder_metadata.json",
    )
    _ensure_artifacts_are_writable(
        output_dir,
        artifact_names,
        overwrite=bool(training_config.get("overwrite", False)),
    )
    input_path = resolve_path(base_dir, data_config["pretrain_csv"])
    minimum_length = int(data_config.get("minimum_length", 11))
    maximum_length = int(data_config.get("maximum_length", 19))
    max_sequences_value = data_config.get("max_sequences")
    max_sequences = (
        None
        if max_sequences_value in (None, 0)
        else int(max_sequences_value)
    )
    loaded = load_short_sequences(
        input_path,
        sequence_column=str(data_config.get("sequence_column", "sequence")),
        minimum_length=minimum_length,
        maximum_length=maximum_length,
        max_sequences=max_sequences,
    )

    validation_fraction = float(training_config.get("validation_fraction", 0.05))
    train_sequences, validation_sequences = exact_sequence_group_split(
        list(loaded.sequences),
        validation_fraction=validation_fraction,
        seed=seed,
    )
    max_length = int(model_config["max_length"])
    if max_length < maximum_length:
        raise ValueError(
            "model.max_length must be at least data.maximum_length."
        )
    train_tokens = encode_sequences(train_sequences, max_length)
    validation_tokens = encode_sequences(validation_sequences, max_length)

    encoder = build_property_encoder(
        max_length=max_length,
        model_dim=int(model_config.get("model_dim", 64)),
        num_heads=int(model_config.get("num_heads", 4)),
        feed_forward_dim=int(model_config.get("feed_forward_dim", 128)),
        transformer_blocks=int(model_config.get("transformer_blocks", 2)),
        dropout=float(model_config.get("dropout", 0.1)),
    )
    mlm_model = build_masked_amino_acid_model(encoder)
    history, restored_validation = train_masked_amino_acid_model(
        mlm_model,
        train_tokens,
        validation_tokens,
        epochs=int(training_config["epochs"]),
        batch_size=int(training_config["batch_size"]),
        learning_rate=float(training_config["learning_rate"]),
        mask_fraction=float(training_config.get("mask_fraction", 0.15)),
        patience=int(training_config["early_stopping_patience"]),
        min_delta=float(training_config["early_stopping_min_delta"]),
        gradient_clip_norm=float(training_config.get("gradient_clip_norm", 1.0)),
        seed=seed,
        verbose=int(training_config.get("verbose", 1)),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    encoder.save(output_dir / "property_encoder.keras")
    encoder.save_weights(output_dir / "property_encoder.weights.h5")
    mlm_model.save(output_dir / "masked_amino_acid_model.keras")
    _write_history(output_dir / "pretraining_log.csv", history)

    best_record = min(history, key=lambda record: float(record["val_loss"]))
    length_distribution = {
        str(length): sum(
            len(sequence) == length for sequence in loaded.sequences
        )
        for length in range(minimum_length, maximum_length + 1)
    }
    metadata: dict[str, object] = {
        "model_type": "soft_input_transformer_masked_amino_acid_encoder",
        "input_csv": str(input_path),
        "input_sha256": _sha256_file(input_path),
        "sequence_column": str(data_config.get("sequence_column", "sequence")),
        "sequence_data": {
            "rows_read": loaded.rows_read,
            "unique_sequences": len(loaded.sequences),
            "duplicates_removed": loaded.duplicates_removed,
            "minimum_length": loaded.minimum_length,
            "maximum_length": loaded.maximum_length,
            "length_distribution": length_distribution,
        },
        "training_sequences": len(train_sequences),
        "validation_sequences": len(validation_sequences),
        "validation_fraction": validation_fraction,
        "validation_split": (
            "stable exact-sequence hash; identical sequences remain together"
        ),
        "training_validation_sequence_overlap": len(
            set(train_sequences).intersection(validation_sequences)
        ),
        "mask_fraction": float(training_config.get("mask_fraction", 0.15)),
        "masking_strategy": (
            "zero-vector erased valid residue; at least one masked residue "
            "per sequence"
        ),
        "validation_mask": f"fixed random seed {seed + 1}",
        "model": {
            "max_length": max_length,
            "vocab_size": VOCAB_SIZE,
            "model_dim": int(model_config.get("model_dim", 64)),
            "num_heads": int(model_config.get("num_heads", 4)),
            "feed_forward_dim": int(
                model_config.get("feed_forward_dim", 128)
            ),
            "transformer_blocks": int(
                model_config.get("transformer_blocks", 2)
            ),
            "dropout": float(model_config.get("dropout", 0.1)),
            "encoder_parameters": int(encoder.count_params()),
        },
        "training": {
            "seed": seed,
            "tensorflow_deterministic_ops": True,
            "epochs_requested": int(training_config["epochs"]),
            "epochs_completed": len(history),
            "batch_size": int(training_config["batch_size"]),
            "learning_rate": float(training_config["learning_rate"]),
            "early_stopping_patience": int(
                training_config["early_stopping_patience"]
            ),
            "early_stopping_min_delta": float(
                training_config["early_stopping_min_delta"]
            ),
            "gradient_clip_norm": float(
                training_config.get("gradient_clip_norm", 1.0)
            ),
        },
        "best_epoch": int(best_record["epoch"]),
        "best_validation_loss": float(best_record["val_loss"]),
        "best_validation_accuracy": float(best_record["val_accuracy"]),
        "restored_validation": asdict(restored_validation),
        "artifacts": {
            "encoder_model": "property_encoder.keras",
            "encoder_weights": "property_encoder.weights.h5",
            "mlm_model": "masked_amino_acid_model.keras",
            "training_log": "pretraining_log.csv",
        },
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
    }
    metadata_path = output_dir / "property_encoder_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)
        handle.write("\n")
    LOGGER.info("Saved property encoder to %s", output_dir / "property_encoder.keras")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pretrain the soft-input property encoder on AMPSphere."
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_DIR / "configs" / "pretrain_properties.json"),
        help="Path to the property-pretraining JSON configuration.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    train_from_config(args.config)


if __name__ == "__main__":
    main()
