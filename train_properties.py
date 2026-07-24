"""Train independent differentiable MIC and HC50 sequence predictors."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from .config_io import load_config, resolve_path
from .predictors.property_model import (
    DEFAULT_SPECIES,
    build_hc50_model,
    build_mic_model,
    load_hc50_rows,
    load_mic_rows,
    one_hot_inputs,
    per_species_statistics,
    regression_loss,
    regression_metrics,
    scalar_statistics,
    similarity_group_split,
)
from .reproducibility import set_global_determinism


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train species-conditioned MIC and independent HC50 models."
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
    return [
        indices[start : start + batch_size]
        for start in range(0, count, batch_size)
    ]


def _model_batch(
    rows: pd.DataFrame,
    indices: np.ndarray,
    *,
    max_length: int,
    species_to_index: Mapping[str, int] | None,
) -> tuple[list[tf.Tensor], tf.Tensor, tf.Tensor | None, tf.Tensor]:
    selected = rows.iloc[indices]
    probabilities, lengths = one_hot_inputs(
        selected["Sequence"].astype(str).tolist(),
        max_length,
    )
    inputs = [
        tf.convert_to_tensor(probabilities, dtype=tf.float32),
        tf.convert_to_tensor(lengths, dtype=tf.int32),
    ]
    ranking_groups: tf.Tensor | None = None
    if species_to_index is not None:
        species_indices = np.asarray(
            [species_to_index[str(value)] for value in selected["Species"]],
            dtype=np.int32,
        )
        ranking_groups = tf.convert_to_tensor(species_indices, dtype=tf.int32)
        inputs.append(ranking_groups)
    targets = tf.convert_to_tensor(
        selected["StandardizedTarget"].to_numpy(dtype=np.float32),
        dtype=tf.float32,
    )
    weights = tf.convert_to_tensor(
        selected.get(
            "SampleWeight",
            pd.Series(np.ones(len(selected)), index=selected.index),
        ).to_numpy(dtype=np.float32),
        dtype=tf.float32,
    )
    return inputs, targets, ranking_groups, weights


def _evaluate_loss(
    model: keras.Model,
    rows: pd.DataFrame,
    *,
    max_length: int,
    batch_size: int,
    species_to_index: Mapping[str, int] | None,
    huber_delta: float,
    ranking_weight: float,
    ranking_minimum_difference: float,
) -> tuple[float, float, float]:
    totals = np.zeros(3, dtype=np.float64)
    count = 0
    for indices in _batched_indices(len(rows), batch_size):
        inputs, targets, ranking_groups, weights = _model_batch(
            rows,
            indices,
            max_length=max_length,
            species_to_index=species_to_index,
        )
        predictions = model(inputs, training=False)
        losses = regression_loss(
            targets,
            predictions,
            huber_delta=huber_delta,
            ranking_weight=ranking_weight,
            ranking_minimum_difference=ranking_minimum_difference,
            ranking_group_ids=ranking_groups,
            sample_weights=weights,
        )
        totals += np.asarray([float(value.numpy()) for value in losses]) * len(indices)
        count += len(indices)
    return tuple(float(value / max(count, 1)) for value in totals)


def train_regressor(
    model: keras.Model,
    train_rows: pd.DataFrame,
    validation_rows: pd.DataFrame,
    *,
    max_length: int,
    species_to_index: Mapping[str, int] | None,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    huber_delta: float,
    ranking_weight: float,
    ranking_minimum_difference: float,
    patience: int,
    min_delta: float,
    gradient_clip_norm: float,
    seed: int,
    verbose: int,
) -> list[dict[str, float | int]]:
    """Train one scalar regressor with early stopping."""

    optimizer = keras.optimizers.Adam(learning_rate)
    rng = np.random.default_rng(seed)
    best_validation = math.inf
    best_weights: list[np.ndarray] | None = None
    stale_epochs = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        batch_losses: list[tuple[float, float, float]] = []
        batches = _batched_indices(len(train_rows), batch_size, rng=rng)
        progress = (
            keras.utils.Progbar(len(batches), stateful_metrics=["loss"])
            if verbose
            else None
        )
        for batch_index, indices in enumerate(batches, start=1):
            inputs, targets, ranking_groups, weights = _model_batch(
                train_rows,
                indices,
                max_length=max_length,
                species_to_index=species_to_index,
            )
            with tf.GradientTape() as tape:
                predictions = model(inputs, training=True)
                losses = regression_loss(
                    targets,
                    predictions,
                    huber_delta=huber_delta,
                    ranking_weight=ranking_weight,
                    ranking_minimum_difference=ranking_minimum_difference,
                    ranking_group_ids=ranking_groups,
                    sample_weights=weights,
                )
                loss = losses[0]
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
            optimizer.apply_gradients(zip(clipped, [weight for _, weight in pairs]))
            values = tuple(float(value.numpy()) for value in losses)
            if not all(math.isfinite(value) for value in values):
                raise RuntimeError("Property model produced a non-finite loss.")
            batch_losses.append(values)
            if progress is not None:
                progress.update(batch_index, values=[("loss", values[0])])

        train_losses = np.asarray(batch_losses, dtype=np.float64).mean(axis=0)
        validation_losses = _evaluate_loss(
            model,
            validation_rows,
            max_length=max_length,
            batch_size=batch_size,
            species_to_index=species_to_index,
            huber_delta=huber_delta,
            ranking_weight=ranking_weight,
            ranking_minimum_difference=ranking_minimum_difference,
        )
        record = {
            "epoch": epoch,
            "loss": float(train_losses[0]),
            "huber_loss": float(train_losses[1]),
            "ranking_loss": float(train_losses[2]),
            "val_loss": validation_losses[0],
            "val_huber_loss": validation_losses[1],
            "val_ranking_loss": validation_losses[2],
        }
        history.append(record)
        if verbose:
            print(
                f"Epoch {epoch}/{epochs}: loss={record['loss']:.6f} "
                f"val_loss={record['val_loss']:.6f}"
            )
        if record["val_loss"] < best_validation - min_delta:
            best_validation = float(record["val_loss"])
            best_weights = [value.copy() for value in model.get_weights()]
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_weights is None:
        raise RuntimeError("Property training produced no valid checkpoint.")
    model.set_weights(best_weights)
    return history


def _predict_standardized(
    model: keras.Model,
    rows: pd.DataFrame,
    *,
    max_length: int,
    batch_size: int,
    species_to_index: Mapping[str, int] | None,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    for indices in _batched_indices(len(rows), batch_size):
        inputs, _, _, _ = _model_batch(
            rows,
            indices,
            max_length=max_length,
            species_to_index=species_to_index,
        )
        outputs.append(
            np.asarray(model(inputs, training=False), dtype=np.float32).reshape(-1)
        )
    return np.concatenate(outputs) if outputs else np.empty(0, dtype=np.float32)


def _predict_standardized_ensemble(
    models: Sequence[keras.Model],
    rows: pd.DataFrame,
    *,
    max_length: int,
    batch_size: int,
    species_to_index: Mapping[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    member_predictions = np.stack(
        [
            _predict_standardized(
                model,
                rows,
                max_length=max_length,
                batch_size=batch_size,
                species_to_index=species_to_index,
            )
            for model in models
        ],
        axis=0,
    )
    return member_predictions.mean(axis=0), member_predictions.std(axis=0)


def _mic_metrics(
    models: Sequence[keras.Model],
    rows: pd.DataFrame,
    *,
    species: Sequence[str],
    means: np.ndarray,
    scales: np.ndarray,
    max_length: int,
    batch_size: int,
) -> dict[str, object]:
    species_to_index = {name: index for index, name in enumerate(species)}
    standardized, standardized_uncertainty = _predict_standardized_ensemble(
        models,
        rows,
        max_length=max_length,
        batch_size=batch_size,
        species_to_index=species_to_index,
    )
    species_indices = np.asarray(
        [species_to_index[str(value)] for value in rows["Species"]],
        dtype=np.int32,
    )
    predictions = standardized * scales[species_indices] + means[species_indices]
    observed = rows["Log10MIC_uM"].to_numpy(dtype=np.float64)
    result: dict[str, object] = {
        "overall": regression_metrics(observed, predictions),
        "by_species": {},
        "scale": "log10(MIC_uM); lower is stronger",
        "mean_standardized_ensemble_std": float(
            standardized_uncertainty.mean()
        ),
    }
    for name in species:
        mask = rows["Species"].to_numpy(dtype=str) == name
        result["by_species"][name] = regression_metrics(
            observed[mask],
            predictions[mask],
        )
    return result


def _hc50_metrics(
    model: keras.Model,
    rows: pd.DataFrame,
    *,
    mean: float,
    scale: float,
    max_length: int,
    batch_size: int,
) -> dict[str, object]:
    standardized = _predict_standardized(
        model,
        rows,
        max_length=max_length,
        batch_size=batch_size,
        species_to_index=None,
    )
    predictions = standardized * scale + mean
    return {
        **regression_metrics(
            rows["Log10HC50_uM"].to_numpy(dtype=np.float64),
            predictions,
        ),
        "scale": "log10(HC50_uM); higher is safer",
    }


def _write_history(
    path: Path,
    history: Sequence[dict[str, float | int]],
) -> None:
    if not history:
        raise ValueError("Training history cannot be empty.")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def _write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def _similarity_config(config: Mapping[str, object]) -> dict[str, float | int]:
    return {
        "seed": int(config["seed"]),
        "kmer_size": int(config["similarity_kmer_size"]),
        "jaccard_threshold": float(config["similarity_jaccard_threshold"]),
    }


def _prepare_mic_splits(
    rows: pd.DataFrame,
    *,
    species: Sequence[str],
    split_config: Mapping[str, object],
) -> dict[str, pd.DataFrame]:
    splits = similarity_group_split(
        rows,
        fractions={
            "train": float(split_config["train_fraction"]),
            "validation": float(split_config["validation_fraction"]),
            "test": float(split_config["test_fraction"]),
        },
        required_column="Species",
        **_similarity_config(split_config),
    )
    means, scales = per_species_statistics(splits["train"], species)
    species_to_index = {name: index for index, name in enumerate(species)}
    training_counts = splits["train"]["Species"].value_counts()
    unscaled_weights = {
        name: 1.0 / float(training_counts[name]) for name in species
    }
    normalization = sum(
        unscaled_weights[str(value)] for value in splits["train"]["Species"]
    ) / len(splits["train"])
    species_weights = {
        name: value / normalization for name, value in unscaled_weights.items()
    }
    for frame in splits.values():
        indices = np.asarray(
            [species_to_index[str(value)] for value in frame["Species"]],
            dtype=np.int32,
        )
        frame["StandardizedTarget"] = (
            frame["Log10MIC_uM"].to_numpy(dtype=np.float32) - means[indices]
        ) / scales[indices]
        frame["SampleWeight"] = frame["Species"].map(species_weights).astype(float)
    splits["train"].attrs["normalization"] = (means, scales)
    splits["train"].attrs["species_weights"] = species_weights
    return splits


def _prepare_hc50_splits(
    rows: pd.DataFrame,
    *,
    split_config: Mapping[str, object],
) -> dict[str, pd.DataFrame]:
    splits = similarity_group_split(
        rows,
        fractions={
            "train": float(split_config["train_fraction"]),
            "validation": float(split_config["validation_fraction"]),
        },
        **_similarity_config(split_config),
    )
    mean, scale = scalar_statistics(splits["train"]["Log10HC50_uM"])
    for frame in splits.values():
        frame["StandardizedTarget"] = (
            frame["Log10HC50_uM"].to_numpy(dtype=np.float32) - mean
        ) / scale
    splits["train"].attrs["normalization"] = (mean, scale)
    return splits


def _training_arguments(config: Mapping[str, object]) -> dict[str, object]:
    return {
        "epochs": int(config["epochs"]),
        "batch_size": int(config["batch_size"]),
        "learning_rate": float(config["learning_rate"]),
        "huber_delta": float(config["huber_delta"]),
        "ranking_weight": float(config["ranking_weight"]),
        "ranking_minimum_difference": float(
            config["ranking_minimum_difference"]
        ),
        "patience": int(config["early_stopping_patience"]),
        "min_delta": float(config["early_stopping_min_delta"]),
        "gradient_clip_norm": float(config["gradient_clip_norm"]),
        "seed": int(config["seed"]),
        "verbose": int(config["verbose"]),
    }


def main() -> None:
    args = parse_args()
    config, base_dir = load_config(args.config)
    data_config = config["data"]
    split_config = config["split"]
    model_config = config["model"]
    training_config = config["training"]
    aggregation = config["aggregation"]
    seed = int(training_config["seed"])
    hc50_seed = int(training_config.get("hc50_seed", seed))
    set_global_determinism(seed, tf)

    mean_weight = float(aggregation["mean_weight"])
    weakest_weight = float(aggregation["weakest_weight"])
    if (
        mean_weight < 0.0
        or weakest_weight < 0.0
        or not math.isclose(mean_weight + weakest_weight, 1.0)
    ):
        raise ValueError("Broad-spectrum aggregation weights must sum to one.")
    species = tuple(data_config.get("species", DEFAULT_SPECIES))
    max_length = int(model_config["max_length"])
    output_dir = resolve_path(base_dir, training_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    mic_rows = load_mic_rows(
        resolve_path(base_dir, data_config["mic_data_dir"]),
        species,
        max_length=max_length,
    )
    mic_splits = _prepare_mic_splits(
        mic_rows,
        species=species,
        split_config=split_config["mic"],
    )
    mic_means, mic_scales = mic_splits["train"].attrs["normalization"]
    mic_species_weights = mic_splits["train"].attrs["species_weights"]
    species_to_index = {name: index for index, name in enumerate(species)}
    mic_seeds = tuple(
        int(value)
        for value in training_config.get("mic_ensemble_seeds", [seed])
    )
    if not mic_seeds or len(mic_seeds) != len(set(mic_seeds)):
        raise ValueError("mic_ensemble_seeds must contain unique integer seeds.")
    mic_models: list[keras.Model] = []
    mic_histories: list[list[dict[str, float | int]]] = []
    mic_model_paths: list[Path] = []
    for member_index, member_seed in enumerate(mic_seeds, start=1):
        print(
            f"Training MIC ensemble member {member_index}/{len(mic_seeds)} "
            f"with seed {member_seed}"
        )
        set_global_determinism(member_seed, tf)
        mic_model = build_mic_model(
            max_length=max_length,
            species_count=len(species),
            **model_config["mic"],
        )
        training_arguments = _training_arguments(training_config)
        training_arguments["seed"] = member_seed
        history = train_regressor(
            mic_model,
            mic_splits["train"],
            mic_splits["validation"],
            max_length=max_length,
            species_to_index=species_to_index,
            **training_arguments,
        )
        model_path = output_dir / f"mic_model_seed_{member_seed}.keras"
        mic_model.save(model_path)
        _write_history(
            output_dir / f"mic_training_log_seed_{member_seed}.csv",
            history,
        )
        mic_models.append(mic_model)
        mic_histories.append(history)
        mic_model_paths.append(model_path)
    mic_metrics = {
        name: _mic_metrics(
            mic_models,
            frame,
            species=species,
            means=mic_means,
            scales=mic_scales,
            max_length=max_length,
            batch_size=int(training_config["batch_size"]),
        )
        for name, frame in mic_splits.items()
    }
    mic_manifest = pd.concat(mic_splits.values(), ignore_index=True)
    mic_manifest.to_csv(output_dir / "mic_split_manifest.csv", index=False)
    mic_rows.to_csv(output_dir / "normalized_mic.csv", index=False)
    mic_grouping = dict(
        mic_splits["train"].attrs.get("similarity_grouping", {})
    )
    mic_metadata = {
        "model_type": (
            "species_conditioned_differentiable_transformer_ensemble"
        ),
        "target": "log10(MIC_uM)",
        "target_conversion": "log10(MIC_uM) = -source Activity",
        "target_direction": "lower is stronger",
        "species_order": list(species),
        "max_length": max_length,
        "normalization": {
            "fit_split": "train only",
            "mean_by_species": [float(value) for value in mic_means],
            "std_by_species": [float(value) for value in mic_scales],
        },
        "broad_spectrum_aggregation": {
            "mean_weight": mean_weight,
            "weakest_weight": weakest_weight,
            "formula": (
                "mean_weight * mean(standardized log10 MIC) + "
                "weakest_weight * max(standardized log10 MIC)"
            ),
        },
        "data": {
            "source_dir": str(resolve_path(base_dir, data_config["mic_data_dir"])),
            "rows": int(len(mic_rows)),
            "rows_by_species": {
                name: int(np.count_nonzero(mic_rows["Species"] == name))
                for name in species
            },
            "mic_um_range": [
                float(mic_rows["MIC_uM"].min()),
                float(mic_rows["MIC_uM"].max()),
            ],
        },
        "split": {
            "method": "connected amino-acid k-mer Jaccard similarity groups",
            **_similarity_config(split_config["mic"]),
            **mic_grouping,
            "rows": {
                name: int(len(frame)) for name, frame in mic_splits.items()
            },
        },
        "training": {
            "epochs_requested": int(training_config["epochs"]),
            "ensemble_size": len(mic_models),
            "member_seeds": list(mic_seeds),
            "members": [
                {
                    "seed": member_seed,
                    "model_file": model_path.name,
                    "epochs_completed": len(history),
                    "best_validation_loss": float(
                        min(row["val_loss"] for row in history)
                    ),
                }
                for member_seed, model_path, history in zip(
                    mic_seeds,
                    mic_model_paths,
                    mic_histories,
                )
            ],
            "loss": "Huber + same-species pairwise ranking",
            "species_balance": {
                "method": "inverse training-row count, normalized to mean one",
                "sample_weight_by_species": {
                    name: float(mic_species_weights[name]) for name in species
                },
            },
            "ranking_weight": float(training_config["ranking_weight"]),
        },
        "metrics": mic_metrics,
    }
    _write_json(output_dir / "mic_metadata.json", mic_metadata)

    hc50_train_rows = load_hc50_rows(
        resolve_path(base_dir, data_config["hc50_train_csv"]),
        max_length=max_length,
    )
    hc50_test_rows = load_hc50_rows(
        resolve_path(base_dir, data_config["hc50_test_csv"]),
        max_length=max_length,
    )
    overlap = set(hc50_train_rows["Sequence"]).intersection(
        hc50_test_rows["Sequence"]
    )
    if overlap:
        raise ValueError(
            "The official HC50 independent set overlaps the training source."
        )
    hc50_splits = _prepare_hc50_splits(
        hc50_train_rows,
        split_config=split_config["hc50"],
    )
    hc50_mean, hc50_scale = hc50_splits["train"].attrs["normalization"]
    hc50_test_rows["StandardizedTarget"] = (
        hc50_test_rows["Log10HC50_uM"].to_numpy(dtype=np.float32) - hc50_mean
    ) / hc50_scale
    set_global_determinism(hc50_seed, tf)
    hc50_model = build_hc50_model(
        max_length=max_length,
        **model_config["hc50"],
    )
    hc50_training_arguments = _training_arguments(training_config)
    hc50_training_arguments["seed"] = hc50_seed
    hc50_history = train_regressor(
        hc50_model,
        hc50_splits["train"],
        hc50_splits["validation"],
        max_length=max_length,
        species_to_index=None,
        **hc50_training_arguments,
    )
    hc50_metrics = {
        name: _hc50_metrics(
            hc50_model,
            frame,
            mean=hc50_mean,
            scale=hc50_scale,
            max_length=max_length,
            batch_size=int(training_config["batch_size"]),
        )
        for name, frame in {
            **hc50_splits,
            "independent_test": hc50_test_rows,
        }.items()
    }
    hc50_model_path = output_dir / "hc50_model.keras"
    hc50_model.save(hc50_model_path)
    _write_history(output_dir / "hc50_training_log.csv", hc50_history)
    hc50_manifest = pd.concat(hc50_splits.values(), ignore_index=True)
    hc50_manifest.to_csv(output_dir / "hc50_split_manifest.csv", index=False)
    hc50_train_rows.to_csv(output_dir / "normalized_hc50_train.csv", index=False)
    hc50_test_rows.to_csv(output_dir / "normalized_hc50_test.csv", index=False)
    hc50_grouping = dict(
        hc50_splits["train"].attrs.get("similarity_grouping", {})
    )
    hc50_metadata = {
        "model_type": "independent_differentiable_transformer_physicochemical",
        "target": "log10(HC50_uM)",
        "target_direction": "higher is safer",
        "max_length": max_length,
        "normalization": {
            "fit_split": "training source train split only",
            "mean": float(hc50_mean),
            "std": float(hc50_scale),
        },
        "features": {
            "sequence": "learned amino-acid embedding and small Transformer",
            "differentiable_physicochemical": [
                "amino-acid composition",
                "mean hydrophobicity",
                "net charge",
                "hydrophobic fraction",
                "aromatic fraction",
                "positive fraction",
                "alpha-helical hydrophobic moment",
                "normalized length",
            ],
        },
        "data": {
            "training_source": str(
                resolve_path(base_dir, data_config["hc50_train_csv"])
            ),
            "independent_test_source": str(
                resolve_path(base_dir, data_config["hc50_test_csv"])
            ),
            "training_source_rows": int(len(hc50_train_rows)),
            "independent_test_rows": int(len(hc50_test_rows)),
            "exact_sequence_overlap": 0,
        },
        "split": {
            "method": "connected amino-acid k-mer Jaccard similarity groups",
            **_similarity_config(split_config["hc50"]),
            **hc50_grouping,
            "rows": {
                name: int(len(frame)) for name, frame in hc50_splits.items()
            },
            "independent_test": "official HemoPI2 independent dataset",
        },
        "training": {
            "epochs_requested": int(training_config["epochs"]),
            "epochs_completed": len(hc50_history),
            "best_validation_loss": float(
                min(row["val_loss"] for row in hc50_history)
            ),
            "loss": "Huber + pairwise ranking",
            "ranking_weight": float(training_config["ranking_weight"]),
            "seed": hc50_seed,
        },
        "metrics": hc50_metrics,
    }
    _write_json(output_dir / "hc50_metadata.json", hc50_metadata)

    summary = {
        "objective_count": 2,
        "objectives": [
            "broad-spectrum log10 MIC; minimize",
            "log10 HC50; maximize",
        ],
        "mic_models": [str(path) for path in mic_model_paths],
        "mic_metadata": str(output_dir / "mic_metadata.json"),
        "hc50_model": str(hc50_model_path),
        "hc50_metadata": str(output_dir / "hc50_metadata.json"),
    }
    _write_json(output_dir / "training_summary.json", summary)
    print(f"Saved {len(mic_model_paths)} MIC predictors to {output_dir}")
    print(f"Saved HC50 predictor to {hc50_model_path}")


if __name__ == "__main__":
    main()


__all__ = ["train_regressor"]
