"""Train the differentiable antimicrobial-activity and HC50 predictor."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from .config_io import load_config, resolve_path
from .predictors.property_model import (
    DEFAULT_SPECIES,
    HC50_TASK,
    build_property_model,
    load_property_rows,
    masked_task_huber,
    one_hot_inputs,
    property_matrix,
    regression_metrics,
    similarity_group_split,
    standardization_statistics,
    standardize_targets,
)
from .reproducibility import set_global_determinism


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the differentiable Activity/HC50 sequence predictor."
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_DIR / "configs" / "property_model.json"),
        help="Path to config JSON.",
    )
    return parser.parse_args()


def _batched_indices(
    count: int,
    batch_size: int,
    *,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    indices = np.arange(count, dtype=np.int32)
    if rng is not None:
        rng.shuffle(indices)
    return [indices[start : start + batch_size] for start in range(0, count, batch_size)]


def _batch_tensors(
    sequences: Sequence[str],
    targets: np.ndarray,
    mask: np.ndarray,
    indices: np.ndarray,
    *,
    max_length: int,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
    selected = [sequences[int(index)] for index in indices]
    probabilities, lengths = one_hot_inputs(selected, max_length)
    return (
        tf.convert_to_tensor(probabilities, dtype=tf.float32),
        tf.convert_to_tensor(lengths, dtype=tf.int32),
        tf.convert_to_tensor(targets[indices], dtype=tf.float32),
        tf.convert_to_tensor(mask[indices], dtype=tf.float32),
    )


def _evaluate_loss(
    model: keras.Model,
    sequences: Sequence[str],
    targets: np.ndarray,
    mask: np.ndarray,
    *,
    max_length: int,
    batch_size: int,
    huber_delta: float,
) -> float:
    weighted_loss = 0.0
    example_count = 0
    for indices in _batched_indices(len(sequences), batch_size):
        probabilities, lengths, batch_targets, batch_mask = _batch_tensors(
            sequences,
            targets,
            mask,
            indices,
            max_length=max_length,
        )
        predictions = model([probabilities, lengths], training=False)
        loss = masked_task_huber(
            batch_targets,
            predictions,
            batch_mask,
            delta=huber_delta,
        )
        weighted_loss += float(loss.numpy()) * len(indices)
        example_count += len(indices)
    return weighted_loss / max(example_count, 1)


def train_model(
    model: keras.Model,
    train_sequences: Sequence[str],
    train_targets: np.ndarray,
    train_mask: np.ndarray,
    validation_sequences: Sequence[str],
    validation_targets: np.ndarray,
    validation_mask: np.ndarray,
    *,
    max_length: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    huber_delta: float,
    patience: int,
    min_delta: float,
    gradient_clip_norm: float,
    seed: int,
    verbose: int,
) -> list[dict[str, float | int]]:
    """Train with a task-balanced masked Huber loss and early stopping."""

    optimizer = keras.optimizers.Adam(learning_rate)
    rng = np.random.default_rng(seed)
    best_validation = math.inf
    best_weights: list[np.ndarray] | None = None
    stale_epochs = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        batch_losses: list[float] = []
        batches = _batched_indices(len(train_sequences), batch_size, rng=rng)
        progress = (
            keras.utils.Progbar(len(batches), stateful_metrics=["loss"])
            if verbose
            else None
        )
        for batch_index, indices in enumerate(batches, start=1):
            probabilities, lengths, targets, mask = _batch_tensors(
                train_sequences,
                train_targets,
                train_mask,
                indices,
                max_length=max_length,
            )
            with tf.GradientTape() as tape:
                predictions = model([probabilities, lengths], training=True)
                loss = masked_task_huber(
                    targets,
                    predictions,
                    mask,
                    delta=huber_delta,
                )
            gradients = tape.gradient(loss, model.trainable_weights)
            pairs = [
                (gradient, weight)
                for gradient, weight in zip(gradients, model.trainable_weights)
                if gradient is not None
            ]
            if not pairs:
                raise RuntimeError("Property model produced no trainable gradient.")
            clipped, _ = tf.clip_by_global_norm(
                [gradient for gradient, _ in pairs],
                gradient_clip_norm,
            )
            optimizer.apply_gradients(
                zip(clipped, [weight for _, weight in pairs])
            )
            value = float(loss.numpy())
            if not math.isfinite(value):
                raise RuntimeError("Property model produced a non-finite loss.")
            batch_losses.append(value)
            if progress is not None:
                progress.update(batch_index, values=[("loss", value)])
        train_loss = float(np.mean(batch_losses))
        validation_loss = _evaluate_loss(
            model,
            validation_sequences,
            validation_targets,
            validation_mask,
            max_length=max_length,
            batch_size=batch_size,
            huber_delta=huber_delta,
        )
        history.append(
            {
                "epoch": epoch,
                "loss": train_loss,
                "val_loss": validation_loss,
            }
        )
        if verbose:
            print(
                f"Epoch {epoch}/{epochs}: loss={train_loss:.6f} "
                f"val_loss={validation_loss:.6f}"
            )
        if validation_loss < best_validation - min_delta:
            best_validation = validation_loss
            best_weights = [value.copy() for value in model.get_weights()]
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_weights is None:
        raise RuntimeError("Property model training produced no valid checkpoint.")
    model.set_weights(best_weights)
    return history


def _predict_standardized(
    model: keras.Model,
    sequences: Sequence[str],
    *,
    max_length: int,
    batch_size: int,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    for indices in _batched_indices(len(sequences), batch_size):
        selected = [sequences[int(index)] for index in indices]
        probabilities, lengths = one_hot_inputs(selected, max_length)
        outputs.append(
            np.asarray(
                model.predict(
                    [probabilities, lengths],
                    batch_size=len(indices),
                    verbose=0,
                ),
                dtype=np.float32,
            )
        )
    return np.concatenate(outputs, axis=0)


def _split_metrics(
    model: keras.Model,
    sequences: Sequence[str],
    raw_targets: np.ndarray,
    *,
    task_names: Sequence[str],
    means: np.ndarray,
    scales: np.ndarray,
    max_length: int,
    batch_size: int,
) -> dict[str, object]:
    standardized = _predict_standardized(
        model,
        sequences,
        max_length=max_length,
        batch_size=batch_size,
    )
    predictions = standardized * scales + means
    result: dict[str, object] = {}
    for column, task_name in enumerate(task_names):
        observed = np.isfinite(raw_targets[:, column])
        result[task_name] = regression_metrics(
            raw_targets[observed, column],
            predictions[observed, column],
        )
        result[task_name]["scale"] = (
            "log10(HC50_uM)" if task_name == HC50_TASK else "source Activity"
        )
    return result


def _write_history(path: Path, history: Sequence[dict[str, float | int]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "loss", "val_loss"])
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    args = parse_args()
    config, base_dir = load_config(args.config)
    data_config = config["data"]
    split_config = config["split"]
    model_config = config["model"]
    training_config = config["training"]
    aggregation_config = config.get("aggregation", {})
    seed = int(training_config.get("seed", 29))
    set_global_determinism(seed, tf)

    species = tuple(data_config.get("species", DEFAULT_SPECIES))
    task_names = (*species, HC50_TASK)
    max_length = int(model_config["max_length"])
    hc50_paths = [
        resolve_path(base_dir, path) for path in data_config["hc50_csvs"]
    ]
    rows = load_property_rows(
        activity_data_dir=resolve_path(base_dir, data_config["activity_data_dir"]),
        hc50_paths=hc50_paths,
        species=species,
        max_length=max_length,
    )
    splits = similarity_group_split(
        rows,
        train_fraction=float(split_config.get("train_fraction", 0.8)),
        validation_fraction=float(split_config.get("validation_fraction", 0.1)),
        test_fraction=float(split_config.get("test_fraction", 0.1)),
        seed=int(split_config.get("seed", seed)),
        kmer_size=int(split_config.get("similarity_kmer_size", 3)),
        jaccard_threshold=float(
            split_config.get("similarity_jaccard_threshold", 0.5)
        ),
    )
    matrices = {
        name: property_matrix(frame, task_names)
        for name, frame in splits.items()
    }
    train_sequences, train_raw = matrices["train"]
    validation_sequences, validation_raw = matrices["validation"]
    means, scales = standardization_statistics(train_raw)
    train_targets, train_mask = standardize_targets(train_raw, means, scales)
    validation_targets, validation_mask = standardize_targets(
        validation_raw,
        means,
        scales,
    )

    model = build_property_model(
        max_length=max_length,
        task_count=len(task_names),
        model_dim=int(model_config.get("model_dim", 64)),
        num_heads=int(model_config.get("num_heads", 4)),
        feed_forward_dim=int(model_config.get("feed_forward_dim", 128)),
        transformer_blocks=int(model_config.get("transformer_blocks", 2)),
        dense_units=int(model_config.get("dense_units", 128)),
        dropout=float(model_config.get("dropout", 0.1)),
    )
    history = train_model(
        model,
        train_sequences,
        train_targets,
        train_mask,
        validation_sequences,
        validation_targets,
        validation_mask,
        max_length=max_length,
        epochs=int(training_config.get("epochs", 100)),
        batch_size=int(training_config.get("batch_size", 128)),
        learning_rate=float(training_config.get("learning_rate", 3e-4)),
        huber_delta=float(training_config.get("huber_delta", 1.0)),
        patience=int(training_config.get("early_stopping_patience", 12)),
        min_delta=float(training_config.get("early_stopping_min_delta", 1e-4)),
        gradient_clip_norm=float(training_config.get("gradient_clip_norm", 1.0)),
        seed=seed,
        verbose=int(training_config.get("verbose", 1)),
    )

    metrics = {
        name: _split_metrics(
            model,
            sequences,
            raw_targets,
            task_names=task_names,
            means=means,
            scales=scales,
            max_length=max_length,
            batch_size=int(training_config.get("batch_size", 128)),
        )
        for name, (sequences, raw_targets) in matrices.items()
    }
    output_dir = resolve_path(base_dir, training_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "property_model.keras"
    metadata_path = output_dir / "metadata.json"
    model.save(model_path)
    _write_history(output_dir / "training_log.csv", history)
    split_manifest = pd.concat(splits.values(), ignore_index=True)
    split_manifest.to_csv(output_dir / "split_manifest.csv", index=False)
    grouping = dict(splits["train"].attrs.get("similarity_grouping", {}))
    metadata = {
        "model_type": "differentiable_soft_sequence_transformer",
        "objective_count": 2,
        "objective_semantics": {
            "F1": "negative broad standardized source Activity; minimize",
            "F2": "negative predicted log10(HC50_uM); minimize",
        },
        "activity_semantics": (
            "Source Activity is larger-is-stronger and is not called raw MIC."
        ),
        "hc50_semantics": "Higher HC50_uM indicates lower hemolytic activity.",
        "species_order": list(species),
        "task_order": list(task_names),
        "max_length": max_length,
        "normalization": {
            "fit_split": "train only",
            "mean": [float(value) for value in means],
            "std": [float(value) for value in scales],
        },
        "broad_spectrum_aggregation": {
            "mean_weight": float(aggregation_config.get("mean_weight", 0.7)),
            "weakest_weight": float(
                aggregation_config.get("weakest_weight", 0.3)
            ),
            "formula": (
                "broad = mean_weight * mean(z_Activity) + "
                "weakest_weight * min(z_Activity)"
            ),
        },
        "data": {
            "activity_data_dir": str(
                resolve_path(base_dir, data_config["activity_data_dir"])
            ),
            "hc50_csvs": [str(path) for path in hc50_paths],
            "rows": int(len(rows)),
            "unique_sequences": int(rows["Sequence"].nunique()),
            "target_rows": {
                task: int(np.count_nonzero(rows["Task"] == task))
                for task in task_names
            },
        },
        "split": {
            "method": "connected amino-acid k-mer Jaccard similarity groups",
            "seed": int(split_config.get("seed", seed)),
            "similarity_kmer_size": int(
                split_config.get("similarity_kmer_size", 3)
            ),
            "similarity_jaccard_threshold": float(
                split_config.get("similarity_jaccard_threshold", 0.5)
            ),
            **grouping,
            "unique_sequences": {
                name: len(sequences) for name, (sequences, _) in matrices.items()
            },
            "rows": {name: int(len(frame)) for name, frame in splits.items()},
        },
        "training": {
            "seed": seed,
            "epochs_requested": int(training_config.get("epochs", 100)),
            "epochs_completed": len(history),
            "best_validation_loss": float(
                min(float(row["val_loss"]) for row in history)
            ),
            "loss": "per-target balanced masked Huber",
            "tensorflow_deterministic_ops": True,
        },
        "metrics": metrics,
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"Saved property model to {model_path}")
    print(f"Saved similarity-independent metrics to {metadata_path}")


if __name__ == "__main__":
    main()


__all__ = ["train_model"]
