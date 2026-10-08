"""Train independent differentiable MIC and HC50 sequence predictors."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from collections import deque
from hashlib import sha256
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from .config_io import load_config, resolve_path
from .predictors.property_model import (
    DEFAULT_SPECIES,
    SoftPhysicochemicalFeatures,
    build_hc50_model,
    build_mic_model,
    load_hc50_rows,
    load_mic_rows,
    load_pretrained_property_encoder,
    one_hot_inputs,
    per_species_statistics,
    regression_loss,
    regression_metrics,
    scalar_statistics,
    similarity_group_split,
)
from .reproducibility import configure_visible_gpus, set_global_determinism
from .sequence.sequence_constraints import net_charge


PROJECT_DIR = Path(__file__).resolve().parent


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train species-conditioned MIC and independent HC50 models."
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_DIR / "configs" / "property_model.json"),
        help="Path to config JSON.",
    )
    parser.add_argument("--member", choices=("mic", "hc50"), help=argparse.SUPPRESS)
    parser.add_argument("--member-seed", type=int, help=argparse.SUPPRESS)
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


def _balanced_mic_batched_indices(
    rows: pd.DataFrame,
    batch_size: int,
    *,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Sample equal-count species batches for MIC training with replacement."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if "Species" not in rows:
        raise ValueError("Balanced MIC batches require a Species column.")
    species = tuple(sorted(str(value) for value in rows["Species"].unique()))
    if not species:
        raise ValueError("Balanced MIC batches require at least one species.")
    if batch_size < len(species):
        raise ValueError("batch_size must be at least the number of MIC species.")

    batches = math.ceil(len(rows) / batch_size)
    base_count, remainder = divmod(batch_size, len(species))
    per_species = {
        name: base_count + int(index < remainder)
        for index, name in enumerate(species)
    }
    sampled: dict[str, np.ndarray] = {}
    for name in species:
        indices = np.flatnonzero(rows["Species"].to_numpy() == name)
        if not len(indices):
            raise ValueError(f"Balanced MIC batches are missing species {name!r}.")
        sampled[name] = rng.choice(
            indices,
            size=batches * per_species[name],
            replace=True,
        )

    result: list[np.ndarray] = []
    for batch_index in range(batches):
        indices = np.concatenate(
            [
                sampled[name][
                    batch_index * per_species[name] :
                    (batch_index + 1) * per_species[name]
                ]
                for name in species
            ]
        )
        rng.shuffle(indices)
        result.append(indices.astype(np.int32, copy=False))
    return result


def _activity_mic_batches(
    rows: pd.DataFrame, batch_size: int, *, rng: np.random.Generator,
    fractions: Sequence[float],
) -> list[pd.DataFrame]:
    """Sample species/activity strata and distinct groups with inverse draw weights.

    Each group contributes at most one row per species/activity stratum. The
    importance weights restore the original row distribution in expectation;
    the existing self-normalized Huber mean has finite-batch ratio bias.
    """
    required = {"Species", "RankingTarget", "SimilarityGroup"}
    if not required.issubset(rows):
        raise ValueError("Activity batches require species, raw targets and groups.")
    proportions = np.asarray(fractions, dtype=float)
    if proportions.shape != (3,) or not np.isfinite(proportions).all() or np.any(proportions <= 0) or not np.isclose(proportions.sum(), 1):
        raise ValueError("Activity fractions must be three positive values summing to one.")
    working = rows.reset_index(drop=True).copy()
    working.attrs = {}
    species = sorted(working.Species.unique())
    if batch_size < 4 * len(species):
        raise ValueError("Activity batches require at least four rows per species.")
    pools = {}
    for name in species:
        selected = working.loc[working.Species.eq(name)]
        bins = np.digitize(selected.RankingTarget.to_numpy(), [1., math.log10(20.)], right=True)
        for region in range(3):
            groups = [np.asarray(indices, dtype=np.int32) for indices in
                      selected.loc[bins == region].groupby("SimilarityGroup", sort=True).groups.values()]
            pools[name, region] = groups
    result = []
    for _ in range(math.ceil(len(rows) / batch_size)):
        chosen_indices = []
        inverse_probabilities = []
        for index, name in enumerate(species):
            count = batch_size // len(species) + int(index < batch_size % len(species))
            counts = np.floor(count * proportions).astype(int)
            for region in np.argsort(-(count * proportions - counts))[:count - counts.sum()]:
                counts[region] += 1
            if np.any(counts == 0):
                raise ValueError("Every activity stratum must receive at least one batch row.")
            for region, amount in enumerate(counts):
                groups = pools[name, region]
                if len(groups) < amount:
                    raise ValueError(f"Too few independent training groups for {name}, activity stratum {region}: {len(groups)} < {amount}.")
                for group_index in rng.choice(len(groups), size=amount, replace=False):
                    group = groups[int(group_index)]
                    chosen_indices.append(int(group[int(rng.integers(len(group)))]))
                    # Marginal probability of a uniformly chosen batch row.
                    probability = (amount / batch_size) / (len(groups) * len(group))
                    inverse_probabilities.append(1. / (len(rows) * probability))
        batch = working.iloc[chosen_indices].copy().reset_index(drop=True)
        base = batch.SampleWeight.to_numpy() if "SampleWeight" in batch else np.ones(len(batch))
        batch["SampleWeight"] = base * np.asarray(inverse_probabilities)
        result.append(batch.iloc[rng.permutation(len(batch))].reset_index(drop=True))
    return result


def _model_batch(
    rows: pd.DataFrame,
    indices: np.ndarray,
    *,
    max_length: int,
    species_to_index: Mapping[str, int] | None,
) -> tuple[
    list[tf.Tensor], tf.Tensor, tf.Tensor | None, tf.Tensor,
    tf.Tensor | None, tf.Tensor | None, tf.Tensor | None,
]:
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
    if {"RankingTarget", "RankingMean", "RankingScale"}.issubset(selected.columns):
        raw_targets = tf.convert_to_tensor(
            selected["RankingTarget"].to_numpy(dtype=np.float32), dtype=tf.float32,
        )
        raw_means = tf.convert_to_tensor(
            selected["RankingMean"].to_numpy(dtype=np.float32), dtype=tf.float32,
        )
        raw_scales = tf.convert_to_tensor(
            selected["RankingScale"].to_numpy(dtype=np.float32), dtype=tf.float32,
        )
    else:
        raw_targets = raw_means = raw_scales = None
    return inputs, targets, ranking_groups, weights, raw_targets, raw_means, raw_scales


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
    soft_input_consistency_weight: float,
    soft_input_consistency_epsilon: float,
) -> tuple[float, float, float, float]:
    totals = np.zeros(4, dtype=np.float64)
    count = 0
    for indices in _batched_indices(len(rows), batch_size):
        (inputs, targets, ranking_groups, weights, raw_targets,
         raw_means, raw_scales) = _model_batch(
            rows,
            indices,
            max_length=max_length,
            species_to_index=species_to_index,
        )
        losses = _regression_with_consistency(
            model,
            inputs,
            targets,
            huber_delta=huber_delta,
            ranking_weight=ranking_weight,
            ranking_minimum_difference=ranking_minimum_difference,
            ranking_group_ids=ranking_groups,
            sample_weights=weights,
            consistency_weight=soft_input_consistency_weight,
            consistency_epsilon=soft_input_consistency_epsilon,
            training=False,
            ranking_targets_raw=raw_targets,
            ranking_means=raw_means,
            ranking_scales=raw_scales,
        )
        totals += np.asarray([float(value.numpy()) for value in losses]) * len(indices)
        count += len(indices)
    return tuple(float(value / max(count, 1)) for value in totals)


def _soften_model_inputs(
    inputs: Sequence[tf.Tensor],
    *,
    epsilon: float,
) -> list[tf.Tensor]:
    """Slightly smooth valid one-hot residues while keeping padding at zero."""

    if len(inputs) not in (2, 3):
        raise ValueError("Property model inputs must contain two or three tensors.")
    if not 0.0 < epsilon < 1.0:
        raise ValueError("soft_input_consistency_epsilon must be in (0, 1).")
    probabilities = tf.convert_to_tensor(inputs[0], dtype=tf.float32)
    lengths = tf.convert_to_tensor(inputs[1], dtype=tf.int32)
    valid_mask = tf.sequence_mask(
        lengths,
        maxlen=tf.shape(probabilities)[1],
        dtype=probabilities.dtype,
    )
    canonical_uniform = tf.concat(
        [
            tf.zeros(1, dtype=probabilities.dtype),
            tf.fill(
                [probabilities.shape[-1] - 1],
                tf.cast(
                    1.0 / float(probabilities.shape[-1] - 1),
                    probabilities.dtype,
                ),
            ),
        ],
        axis=0,
    )
    softened = (
        (1.0 - epsilon) * probabilities
        + epsilon * canonical_uniform[None, None, :]
    )
    result = [softened * valid_mask[:, :, None], lengths]
    result.extend(inputs[2:])
    return result


def _regression_with_consistency(
    model: keras.Model,
    inputs: Sequence[tf.Tensor],
    targets: tf.Tensor,
    *,
    huber_delta: float,
    ranking_weight: float,
    ranking_minimum_difference: float,
    ranking_group_ids: tf.Tensor | None,
    sample_weights: tf.Tensor | None,
    consistency_weight: float,
    consistency_epsilon: float,
    training: bool,
    ranking_targets_raw: tf.Tensor | None = None,
    ranking_means: tf.Tensor | None = None,
    ranking_scales: tf.Tensor | None = None,
    ranking_threshold_raw: float | None = None,
    ranking_threshold_pair_weight: float = 1.0,
    ranking_activity_max_raw: float | None = None,
    ranking_lengths: tf.Tensor | None = None,
    ranking_length_tolerance: int = 3,
) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
    """Return supervised loss plus soft-input prediction consistency."""

    predictions = model(inputs, training=training)
    ranking_predictions_raw = None
    if ranking_targets_raw is not None:
        if ranking_means is None or ranking_scales is None:
            raise ValueError("Raw ranking labels require per-row mean and scale.")
        ranking_predictions_raw = (
            tf.reshape(predictions, [-1]) * ranking_scales + ranking_means
        )
    elif ranking_means is not None or ranking_scales is not None:
        raise ValueError("Raw ranking normalization requires raw ranking labels.")
    total, huber, ranking = regression_loss(
        targets,
        predictions,
        huber_delta=huber_delta,
        ranking_weight=ranking_weight,
        ranking_minimum_difference=ranking_minimum_difference,
        ranking_group_ids=ranking_group_ids,
        sample_weights=sample_weights,
        ranking_targets_raw=ranking_targets_raw,
        ranking_predictions_raw=ranking_predictions_raw,
        ranking_threshold_raw=ranking_threshold_raw,
        ranking_threshold_pair_weight=ranking_threshold_pair_weight,
        ranking_activity_max_raw=ranking_activity_max_raw,
        ranking_lengths=ranking_lengths,
        ranking_length_tolerance=ranking_length_tolerance,
    )
    if consistency_weight > 0.0:
        softened_inputs = _soften_model_inputs(
            inputs,
            epsilon=consistency_epsilon,
        )
        softened_predictions = model(softened_inputs, training=training)
        consistency = tf.reduce_mean(
            tf.square(
                tf.reshape(predictions, [-1])
                - tf.reshape(softened_predictions, [-1])
            )
        )
        total += tf.cast(consistency_weight, total.dtype) * consistency
    else:
        consistency = tf.constant(0.0, dtype=total.dtype)
    return total, huber, ranking, consistency


def _mic_activity_training_weights(
    rows: pd.DataFrame, *, threshold_um: float, low_activity_weight: float,
) -> pd.DataFrame:
    """Upweight low measured MIC and keep each species' mean weight equal to one."""
    if not math.isfinite(threshold_um) or threshold_um <= 0.0:
        raise ValueError("MIC activity threshold must be positive and finite.")
    if not math.isfinite(low_activity_weight) or low_activity_weight < 1.0:
        raise ValueError("Low-MIC weight must be finite and at least one.")
    if not {"Species", "RankingTarget"}.issubset(rows):
        raise ValueError("MIC activity weights require species and raw log targets.")
    weighted = rows.copy()
    base = weighted.get("SampleWeight", pd.Series(1.0, index=weighted.index)).astype(float)
    factor = np.where(weighted["RankingTarget"].to_numpy() <= math.log10(threshold_um), low_activity_weight, 1.0)
    weighted["SampleWeight"] = base.to_numpy() * factor
    for species in weighted["Species"].unique():
        selected = weighted["Species"] == species
        weighted.loc[selected, "SampleWeight"] /= float(weighted.loc[selected, "SampleWeight"].mean())
    return weighted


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
    soft_input_consistency_weight: float = 0.05,
    soft_input_consistency_epsilon: float = 0.05,
    balanced_mic_batches: bool = False,
    mic_focus_species: Sequence[str] = (),
    mic_focus_min_length: int = 15,
    mic_focus_max_length: int = 30,
    mic_focus_repeat_count: int = 0,
    checkpoint_metric: str = "val_loss",
    mic_activity_threshold_um: float = 10.0,
    mic_low_activity_weight: float = 1.0,
    mic_threshold_pair_weight: float = 1.0,
    mic_activity_batch_fractions: Sequence[float] = (),
    mic_hard_pair_weight: float = 1.0,
    mic_pair_length_tolerance: int = 3,
) -> list[dict[str, float | int]]:
    """Train one scalar regressor with early stopping."""

    if (
        not math.isfinite(soft_input_consistency_weight)
        or soft_input_consistency_weight < 0.0
    ):
        raise ValueError(
            "soft_input_consistency_weight must be finite and non-negative."
        )
    if soft_input_consistency_weight > 0.0 and not (
        0.0 < soft_input_consistency_epsilon < 1.0
    ):
        raise ValueError(
            "soft_input_consistency_epsilon must be in (0, 1) when enabled."
        )
    if checkpoint_metric not in {"val_loss", "focused_spearman"}:
        raise ValueError("Unsupported MIC checkpoint metric.")
    if mic_focus_repeat_count not in (0, 1, 2):
        raise ValueError("mic_focus_repeat_count must be 0, 1, or 2.")
    if (mic_focus_repeat_count or checkpoint_metric == "focused_spearman") and not (
        1 <= mic_focus_min_length <= mic_focus_max_length <= max_length
    ):
        raise ValueError("MIC focus length range is invalid.")
    focus_species = tuple(str(name) for name in mic_focus_species)
    if (mic_focus_repeat_count or checkpoint_metric == "focused_spearman") and (
        species_to_index is None or not focus_species
        or not set(focus_species).issubset(species_to_index)
    ):
        raise ValueError("MIC focus requires named species present in the model.")
    focused_validation = validation_rows.iloc[0:0]
    if checkpoint_metric == "focused_spearman":
        validation_mask = validation_rows["Species"].isin(focus_species)
        validation_mask &= validation_rows["Sequence"].str.len().between(
            mic_focus_min_length, mic_focus_max_length,
        )
        focused_validation = validation_rows.loc[validation_mask]
        if any(
            (focused_validation["Species"] == name).sum() < 20
            for name in focus_species
        ):
            raise ValueError("Too few focus validation rows for checkpoint selection.")
    if mic_focus_repeat_count:
        training_mask = train_rows["Species"].isin(focus_species)
        training_mask &= train_rows["Sequence"].str.len().between(
            mic_focus_min_length, mic_focus_max_length,
        )
        focused_train = train_rows.loc[training_mask]
        if focused_train.empty:
            raise ValueError("No MIC focus rows are available for training.")
        train_rows = pd.concat(
            [train_rows, *([focused_train] * mic_focus_repeat_count)],
            ignore_index=True,
        )
    optimizer = keras.optimizers.Adam(learning_rate)
    trainable_variables = list(model.trainable_weights)
    activity_batches = bool(mic_activity_batch_fractions)
    if activity_batches and (species_to_index is None or balanced_mic_batches or mic_low_activity_weight != 1.0 or mic_threshold_pair_weight != 1.0):
        raise ValueError("Activity stratification requires MIC training without other batch/activity weighting.")
    if not math.isfinite(mic_hard_pair_weight) or mic_hard_pair_weight < 1 or mic_pair_length_tolerance < 0:
        raise ValueError("Invalid hard-pair weight or length tolerance.")
    if not math.isfinite(mic_threshold_pair_weight) or mic_threshold_pair_weight < 1.0:
        raise ValueError("MIC threshold-pair weight must be finite and at least one.")
    activity_weighting = species_to_index is not None and mic_low_activity_weight != 1.0
    threshold_weighting = species_to_index is not None and mic_threshold_pair_weight != 1.0
    if activity_weighting:
        train_rows = _mic_activity_training_weights(
            train_rows, threshold_um=mic_activity_threshold_um, low_activity_weight=mic_low_activity_weight,
        )
    if threshold_weighting and ("RankingTarget" not in train_rows or not math.isfinite(mic_activity_threshold_um) or mic_activity_threshold_um <= 0.0):
        raise ValueError("Threshold ranking requires raw measured log MIC and a positive threshold.")
    rng = np.random.default_rng(seed)
    use_balanced_batches = balanced_mic_batches and species_to_index is not None
    if use_balanced_batches:
        validation_rows = validation_rows.copy()
        validation_rows["SampleWeight"] = 1.0
    best_validation = math.inf
    best_weights: list[np.ndarray] | None = None
    stale_epochs = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        batch_losses: list[tuple[float, float, float, float]] = []
        batches = (
            _activity_mic_batches(train_rows, batch_size, rng=rng, fractions=mic_activity_batch_fractions)
            if activity_batches else (
            _balanced_mic_batched_indices(train_rows, batch_size, rng=rng)
            if use_balanced_batches
            else _batched_indices(len(train_rows), batch_size, rng=rng)
            )
        )
        progress = (
            keras.utils.Progbar(len(batches), stateful_metrics=["loss"])
            if verbose
            else None
        )
        for batch_index, indices in enumerate(batches, start=1):
            batch_rows = indices if activity_batches else train_rows
            batch_indices = np.arange(len(batch_rows)) if activity_batches else indices
            (inputs, targets, ranking_groups, weights, raw_targets,
             raw_means, raw_scales) = _model_batch(
                batch_rows,
                batch_indices,
                max_length=max_length,
                species_to_index=species_to_index,
            )
            if use_balanced_batches and not activity_weighting:
                weights = tf.ones_like(weights)
            with tf.GradientTape() as tape:
                losses = _regression_with_consistency(
                    model,
                    inputs,
                    targets,
                    huber_delta=huber_delta,
                    ranking_weight=ranking_weight,
                    ranking_minimum_difference=ranking_minimum_difference,
                    ranking_group_ids=ranking_groups,
                    sample_weights=weights,
                    consistency_weight=soft_input_consistency_weight,
                    consistency_epsilon=soft_input_consistency_epsilon,
                    training=True,
                    ranking_targets_raw=raw_targets,
                    ranking_means=raw_means,
                    ranking_scales=raw_scales,
                    ranking_threshold_raw=math.log10(mic_activity_threshold_um) if threshold_weighting or activity_batches else None,
                    ranking_threshold_pair_weight=mic_hard_pair_weight if activity_batches else (mic_threshold_pair_weight if threshold_weighting else 1.0),
                    ranking_activity_max_raw=math.log10(20.) if activity_batches else None,
                    ranking_lengths=inputs[1] if activity_batches else None,
                    ranking_length_tolerance=mic_pair_length_tolerance,
                )
                loss = losses[0]
            gradients = tape.gradient(loss, trainable_variables)
            pairs = [
                (gradient, weight)
                for gradient, weight in zip(gradients, trainable_variables)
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
            soft_input_consistency_weight=soft_input_consistency_weight,
            soft_input_consistency_epsilon=soft_input_consistency_epsilon,
        )
        record = {
            "epoch": epoch,
            "loss": float(train_losses[0]),
            "huber_loss": float(train_losses[1]),
            "ranking_loss": float(train_losses[2]),
            "consistency_loss": float(train_losses[3]),
            "val_loss": validation_losses[0],
            "val_huber_loss": validation_losses[1],
            "val_ranking_loss": validation_losses[2],
            "val_consistency_loss": validation_losses[3],
        }
        if activity_batches:
            sampled = pd.concat(batches, ignore_index=True)
            region = np.digitize(sampled.RankingTarget.to_numpy(), [1., math.log10(20.)], right=True)
            for index in range(3):
                record[f"activity_stratum_{index}_rows"] = int(np.count_nonzero(region == index))
            record["importance_weight_min"] = float(sampled.SampleWeight.min())
            record["importance_weight_max"] = float(sampled.SampleWeight.max())
            record["max_family_per_species_batch"] = int(max(
                int(batch.groupby(["Species", "SimilarityGroup"]).size().max()) for batch in batches
            ))
        selection_value = float(record["val_loss"])
        if checkpoint_metric == "focused_spearman":
            predictions = _predict_standardized(
                model, focused_validation, max_length=max_length,
                batch_size=batch_size, species_to_index=species_to_index,
            )
            correlations = []
            for name in focus_species:
                mask = focused_validation["Species"].to_numpy() == name
                metrics = regression_metrics(
                    focused_validation.loc[mask, "StandardizedTarget"].to_numpy(),
                    predictions[mask],
                )
                correlation = metrics["spearman_r"]
                if correlation is None:
                    raise RuntimeError("Focused validation Spearman is undefined.")
                correlations.append(float(correlation))
            record["val_focus_spearman"] = float(np.mean(correlations))
            selection_value = -float(record["val_focus_spearman"])
        history.append(record)
        if verbose:
            print(
                f"Epoch {epoch}/{epochs}: loss={record['loss']:.6f} "
                f"val_loss={record['val_loss']:.6f}"
            )
        if selection_value < best_validation - min_delta:
            best_validation = selection_value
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
        inputs, _, _, _, _, _, _ = _model_batch(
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
    species_to_index: Mapping[str, int] | None,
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


def _stratified_regression_metrics(
    rows: pd.DataFrame,
    observed: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, object]:
    """Report predictor error in length and estimated-charge regions."""

    if len(rows) != len(observed) or len(rows) != len(predictions):
        raise ValueError("Rows, observations and predictions must align.")
    lengths = rows["Sequence"].astype(str).str.len().to_numpy(dtype=np.int32)
    charges = np.asarray(
        [net_charge(sequence) for sequence in rows["Sequence"].astype(str)],
        dtype=np.float64,
    )
    length_masks = {
        "5-10": (lengths >= 5) & (lengths <= 10),
        "11-19": (lengths >= 11) & (lengths <= 19),
        "20-29": (lengths >= 20) & (lengths <= 29),
        "30-35": (lengths >= 30) & (lengths <= 35),
        "36-40": (lengths >= 36) & (lengths <= 40),
        "41-60": (lengths >= 41) & (lengths <= 60),
    }
    charge_masks = {
        "<=0": charges <= 0.0,
        "(0,4]": (charges > 0.0) & (charges <= 4.0),
        "(4,8]": (charges > 4.0) & (charges <= 8.0),
        ">8": charges > 8.0,
    }
    return {
        "by_length_aa": {
            name: regression_metrics(observed[mask], predictions[mask])
            for name, mask in length_masks.items()
        },
        "by_net_charge": {
            name: regression_metrics(observed[mask], predictions[mask])
            for name, mask in charge_masks.items()
        },
        "net_charge_definition": "K + R + 0.1H - D - E",
    }


def _mic_metrics(
    models: Sequence[keras.Model],
    rows: pd.DataFrame,
    *,
    species: Sequence[str],
    model_species: Sequence[str] | None = None,
    means: np.ndarray,
    scales: np.ndarray,
    max_length: int,
    batch_size: int,
    include_stratified: bool = False,
) -> dict[str, object]:
    prediction_species = tuple(model_species or species)
    species_to_index = {
        name: index for index, name in enumerate(prediction_species)
    }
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
    if include_stratified:
        result["stratified"] = _stratified_regression_metrics(
            rows,
            observed,
            predictions,
        )
    return result


def _hc50_metrics(
    models: Sequence[keras.Model],
    rows: pd.DataFrame,
    *,
    mean: float,
    scale: float,
    max_length: int,
    batch_size: int,
    include_stratified: bool = False,
) -> dict[str, object]:
    standardized, standardized_uncertainty = _predict_standardized_ensemble(
        models,
        rows,
        max_length=max_length,
        batch_size=batch_size,
        species_to_index=None,
    )
    predictions = standardized * scale + mean
    observed = rows["Log10HC50_uM"].to_numpy(dtype=np.float64)
    result: dict[str, object] = {
        **regression_metrics(
            observed,
            predictions,
        ),
        "scale": "log10(HC50_uM); higher is safer",
        "mean_standardized_ensemble_std": float(
            standardized_uncertainty.mean()
        ),
    }
    if include_stratified:
        result["stratified"] = _stratified_regression_metrics(
            rows,
            observed,
            predictions,
        )
    return result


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


def _concat_without_attrs(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate frames without comparing NumPy-valued pandas attrs."""

    plain_frames: list[pd.DataFrame] = []
    for frame in frames:
        plain = frame.copy()
        plain.attrs = {}
        plain_frames.append(plain)
    return pd.concat(plain_frames, ignore_index=True)


def _similarity_config(config: Mapping[str, object]) -> dict[str, float | int]:
    return {
        "seed": int(config["seed"]),
        "kmer_size": int(config["similarity_kmer_size"]),
        "jaccard_threshold": float(config["similarity_jaccard_threshold"]),
    }


def _official_mic_splits(
    rows: pd.DataFrame,
    *,
    species: Sequence[str],
    manifest: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Apply fixed MIC roles, preserving optional cross-species sequence groups."""

    required_columns = {"Sequence", "Species", "Role"}
    missing = required_columns.difference(manifest.columns)
    if missing:
        raise ValueError(
            f"esAMPMIC split manifest is missing columns: {sorted(missing)}"
        )
    if bool(manifest.duplicated(["Sequence", "Species"], keep=False).any()):
        raise ValueError("esAMPMIC split manifest contains duplicate keys.")
    allowed_roles = {"train", "validation", "test"}
    observed_roles = set(manifest["Role"].astype(str))
    if observed_roles != allowed_roles:
        raise ValueError(
            "esAMPMIC split manifest must contain train, validation, and test roles."
        )
    has_groups = "SimilarityGroup" in manifest.columns
    manifest_columns = ["Sequence", "Species", "Role"]
    if has_groups:
        manifest_columns.append("SimilarityGroup")
    assigned = rows.merge(
        manifest.loc[:, manifest_columns],
        on=["Sequence", "Species"],
        how="left",
        validate="one_to_one",
    )
    if bool(assigned["Role"].isna().any()):
        missing_count = int(assigned["Role"].isna().sum())
        raise ValueError(
            f"esAMPMIC split manifest is missing {missing_count} labeled rows."
        )
    if has_groups:
        if assigned["SimilarityGroup"].isna().any():
            raise ValueError("MIC split manifest has missing similarity groups.")
        sequence_roles = assigned.groupby("Sequence")["Role"].nunique()
        group_roles = assigned.groupby("SimilarityGroup")["Role"].nunique()
        sequence_groups = assigned.groupby("Sequence")["SimilarityGroup"].nunique()
        if (sequence_roles > 1).any() or (group_roles > 1).any() or (sequence_groups > 1).any():
            raise ValueError("MIC similarity groups or sequences cross split roles.")
    else:
        sequence_to_group = {
            sequence: index
            for index, sequence in enumerate(sorted(assigned["Sequence"].unique()))
        }
        assigned["SimilarityGroup"] = assigned["Sequence"].map(sequence_to_group)
    assigned["Split"] = assigned["Role"]
    assigned = assigned.drop(columns="Role")
    splits = {
        role: assigned.loc[assigned["Split"] == role].reset_index(drop=True)
        for role in ("train", "validation", "test")
    }
    required_species = set(str(value) for value in species)
    for role, frame in splits.items():
        missing_species = required_species.difference(frame["Species"].astype(str))
        if missing_species:
            raise ValueError(
                f"esAMPMIC {role} split is missing species: {sorted(missing_species)}"
            )
    role_sequences = {
        role: set(frame["Sequence"].astype(str)) for role, frame in splits.items()
    }
    splits["train"].attrs["benchmark"] = {
        "method": (
            "cross-species similarity-group MIC pilot split"
            if has_groups else
            "esAMPMIC official strain-specific train/validation/test splits"
        ),
        "test_rows": int(len(splits["test"])),
        "cross_species_exact_sequence_overlap": {
            "train_validation": len(
                role_sequences["train"].intersection(role_sequences["validation"])
            ),
            "train_test": len(
                role_sequences["train"].intersection(role_sequences["test"])
            ),
            "validation_test": len(
                role_sequences["validation"].intersection(role_sequences["test"])
            ),
        },
        "interpretation": (
            "sequence-similarity-group-held-out across all species"
            if has_groups else "strain-held-out; not strictly sequence-unseen"
        ),
    }
    return splits


def _prepare_mic_splits(
    rows: pd.DataFrame,
    *,
    species: Sequence[str],
    benchmark_manifest: pd.DataFrame,
    split_config: Mapping[str, object],
    auxiliary_rows: pd.DataFrame | None = None,
    auxiliary_species: Sequence[str] = (),
    auxiliary_total_weight: float = 0.0,
) -> dict[str, pd.DataFrame]:
    """Prepare fixed target splits and optional development-only auxiliary rows."""

    target_species = tuple(species)
    auxiliary_species = tuple(auxiliary_species)
    model_species = (*target_species, *auxiliary_species)
    if len(model_species) != len(set(model_species)):
        raise ValueError("Target and auxiliary MIC species must be unique.")
    if auxiliary_rows is None and auxiliary_species:
        raise ValueError("auxiliary_species requires auxiliary_rows.")
    if auxiliary_rows is not None and not auxiliary_species:
        raise ValueError("auxiliary_rows requires auxiliary_species.")
    if auxiliary_rows is not None and not 0.0 < auxiliary_total_weight < 1.0:
        raise ValueError(
            "auxiliary_total_weight must be in (0, 1) when auxiliary rows are used."
        )
    manifest_roles = set(benchmark_manifest["Role"].astype(str))
    if manifest_roles == {"train", "validation", "test"}:
        if auxiliary_rows is not None:
            raise ValueError(
                "esAMPMIC official splits do not support auxiliary MIC rows."
            )
        splits = _official_mic_splits(
            rows,
            species=target_species,
            manifest=benchmark_manifest,
        )
    else:
        splits = _benchmark_aware_splits(
            rows,
            benchmark_manifest=benchmark_manifest,
            split_config=split_config,
            required_column="Species",
        )
    if auxiliary_rows is not None:
        held_sequences = set(splits["validation"]["Sequence"]).union(
            splits["test"]["Sequence"]
        )
        auxiliary_assigned = auxiliary_rows.merge(
            benchmark_manifest.loc[:, ["Sequence", "Role"]],
            on="Sequence",
            how="left",
            validate="many_to_one",
        )
        if bool(auxiliary_assigned["Role"].isna().any()):
            missing_count = int(auxiliary_assigned["Role"].isna().sum())
            raise ValueError(
                "QMAP split manifest is missing "
                f"{missing_count} auxiliary MIC rows."
            )
        auxiliary_train = auxiliary_assigned.loc[
            auxiliary_assigned["Role"].eq("development")
            & ~auxiliary_assigned["Sequence"].isin(held_sequences)
        ].drop(columns="Role").copy()
        if auxiliary_train.empty:
            raise ValueError("No auxiliary MIC rows remain after leakage exclusion.")
        missing_auxiliary_species = set(auxiliary_species).difference(
            auxiliary_train["Species"].astype(str)
        )
        if missing_auxiliary_species:
            raise ValueError(
                "Auxiliary MIC training rows are missing species: "
                f"{sorted(missing_auxiliary_species)}"
            )
        next_group = int(splits["train"]["SimilarityGroup"].max()) + 1
        auxiliary_train["SimilarityGroup"] = np.arange(
            next_group,
            next_group + len(auxiliary_train),
            dtype=np.int32,
        )
        auxiliary_train["Split"] = "train_auxiliary"
        splits["train"] = _concat_without_attrs(
            (splits["train"], auxiliary_train)
        )
        splits["train"].attrs["auxiliary_training"] = {
            "method": (
                "QMAP development-only auxiliary rows; exact target validation "
                "and test sequence exclusion"
            ),
            "rows": int(len(auxiliary_train)),
            "rows_by_species": {
                name: int(np.count_nonzero(auxiliary_train["Species"] == name))
                for name in auxiliary_species
            },
            "total_weight": float(auxiliary_total_weight),
        }
    means, scales = per_species_statistics(splits["train"], model_species)
    species_to_index = {name: index for index, name in enumerate(model_species)}
    training_counts = splits["train"]["Species"].value_counts()
    if auxiliary_rows is None:
        unscaled_weights = {
            name: 1.0 / float(training_counts[name]) for name in model_species
        }
    else:
        target_total_weight = 1.0 - auxiliary_total_weight
        unscaled_weights = {
            name: (
                target_total_weight / len(target_species)
                if name in target_species
                else auxiliary_total_weight / len(auxiliary_species)
            ) / float(training_counts[name])
            for name in model_species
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
    splits["train"].attrs["model_species"] = model_species
    return splits


def _mic_physicochemical_statistics(
    training_rows: pd.DataFrame, *, max_length: int,
) -> dict[str, object]:
    """Fit descriptor statistics on unique training peptides only."""
    sequences = tuple(training_rows["Sequence"].drop_duplicates())
    if not sequences:
        raise ValueError("MIC descriptor normalization requires training sequences.")
    probabilities, lengths = one_hot_inputs(sequences, max_length)
    values = np.asarray(
        SoftPhysicochemicalFeatures(max_length)((probabilities, lengths)),
        dtype=np.float64,
    )
    return {
        "fit_split": "unique training sequences only",
        "sequence_count": len(sequences),
        "mean": values.mean(axis=0).tolist(),
        "variance": np.maximum(values.var(axis=0), 1e-6).tolist(),
        "variance_floor": 1e-6,
        "feature_order": [
            *list("ACDEFGHIKLMNPQRSTVWY"),
            "mean_hydrophobicity", "approximate_net_charge",
            "hydrophobic_fraction", "aromatic_fraction", "positive_fraction",
            "hydrophobic_moment_100_degrees", "normalized_length",
        ],
    }


def _prepare_hc50_splits(
    rows: pd.DataFrame,
    *,
    split_config: Mapping[str, object],
) -> dict[str, pd.DataFrame]:
    """Use HemoPI2 official independent tests and grouped development splits.

    QMAP labels and roles must never determine HC50 targets or membership.
    Test sequences remain excluded before fitting normalization or bootstrapping.
    """
    required = {"Sequence", "Source", "DatasetRole", "HC50_uM", "Log10HC50_uM"}
    if not required.issubset(rows.columns):
        raise ValueError("Rebuild HC50 labels: HemoPI2 Source and DatasetRole are required.")
    if set(rows["Source"]) != {"HemoPI2"} or "QMAP_HC50_uM" in rows:
        raise ValueError("HC50 accepts HemoPI2 data only; archive mixed-source labels.")
    if rows["Sequence"].duplicated().any():
        raise ValueError("HC50 sequences must not repeat across dataset roles.")
    if set(rows["DatasetRole"]) != {"development", "test"}:
        raise ValueError("HemoPI2 requires development and official independent test roles.")
    if split_config.get("source_calibration"):
        raise ValueError("HC50 source calibration is retired; use the HemoPI2 configuration.")
    development = rows.loc[rows["DatasetRole"] == "development"].copy()
    test = rows.loc[rows["DatasetRole"] == "test"].copy().reset_index(drop=True)
    splits = similarity_group_split(
        development,
        fractions={
            "train": float(split_config["train_fraction"]),
            "validation": float(split_config["validation_fraction"]),
        },
        **_similarity_config(split_config),
    )
    test["Split"] = "test"
    test["SimilarityGroup"] = -1
    splits["test"] = test
    mean, scale = scalar_statistics(splits["train"]["Log10HC50_uM"])
    for frame in splits.values():
        frame["SelectedSource"] = "HemoPI2"
        frame["SampleWeight"] = 1.0
        frame["StandardizedTarget"] = (
            frame["Log10HC50_uM"].to_numpy(dtype=np.float32) - mean
        ) / scale
    splits["train"].attrs["normalization"] = (mean, scale)
    splits["train"].attrs["benchmark"] = {
        "method": "HemoPI2 official independent test; grouped development train/validation",
        "test_rows": len(test),
    }
    return splits


def _benchmark_aware_splits(
    rows: pd.DataFrame,
    *,
    benchmark_manifest: pd.DataFrame,
    split_config: Mapping[str, object],
    required_column: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Use a fixed QMAP test set, then split its allowed development pool."""

    required_manifest_columns = {"Sequence", "Role"}
    missing = required_manifest_columns.difference(benchmark_manifest.columns)
    if missing:
        raise ValueError(
            f"QMAP split manifest is missing columns: {sorted(missing)}"
        )
    if bool(benchmark_manifest["Sequence"].duplicated(keep=False).any()):
        raise ValueError("QMAP split manifest contains duplicate sequences.")
    allowed_roles = {"development", "excluded_similar", "test"}
    observed_roles = set(benchmark_manifest["Role"].astype(str))
    unknown_roles = observed_roles.difference(allowed_roles)
    if unknown_roles:
        raise ValueError(f"QMAP split manifest has invalid roles: {unknown_roles}")

    assigned = rows.merge(
        benchmark_manifest.loc[:, ["Sequence", "Role"]],
        on="Sequence",
        how="left",
        validate="many_to_one",
    )
    if bool(assigned["Role"].isna().any()):
        missing_count = int(assigned["Role"].isna().sum())
        raise ValueError(
            f"QMAP split manifest is missing {missing_count} labeled rows."
        )
    development = assigned.loc[assigned["Role"] == "development"].drop(
        columns="Role"
    )
    test = assigned.loc[assigned["Role"] == "test"].drop(columns="Role")
    if development.empty or test.empty:
        raise ValueError("QMAP split must provide development and test labels.")
    splits = similarity_group_split(
        development,
        fractions={
            "train": float(split_config["train_fraction"]),
            "validation": float(split_config["validation_fraction"]),
        },
        required_column=required_column,
        **_similarity_config(split_config),
    )
    if required_column is not None:
        required_values = set(rows[required_column].astype(str))
        test_values = set(test[required_column].astype(str))
        missing_test_values = required_values.difference(test_values)
        if missing_test_values:
            raise ValueError(
                "QMAP test split is missing configured species: "
                f"{sorted(missing_test_values)}"
            )
    test = test.reset_index(drop=True)
    test["SimilarityGroup"] = -1
    test["Split"] = "test"
    split_metadata = {
        "method": "QMAP fixed test split with >=0.60 identity exclusion",
        "excluded_similar_rows": int(
            np.count_nonzero(assigned["Role"] == "excluded_similar")
        ),
        "test_rows": int(len(test)),
    }
    splits["train"].attrs["benchmark"] = split_metadata
    splits["test"] = test
    return splits


def _bootstrap_similarity_groups(
    rows: pd.DataFrame,
    *,
    seed: int,
    required_column: str | None = None,
) -> pd.DataFrame:
    """Sample complete similarity groups with replacement."""

    if "SimilarityGroup" not in rows:
        raise ValueError("SimilarityGroup is required for cluster bootstrap.")
    group_ids = np.asarray(sorted(rows["SimilarityGroup"].unique()))
    if not len(group_ids):
        raise ValueError("At least one similarity group is required.")
    group_values = rows["SimilarityGroup"].to_numpy()
    positions_by_group = {
        group_id: np.flatnonzero(group_values == group_id)
        for group_id in group_ids
    }
    required_values = (
        set(rows[required_column].astype(str))
        if required_column is not None
        else set()
    )
    rng = np.random.default_rng(seed)
    for _ in range(128):
        selected = rng.choice(group_ids, size=len(group_ids), replace=True)
        sampled_positions = np.concatenate(
            [positions_by_group[group_id] for group_id in selected]
        )
        sampled = rows.iloc[sampled_positions].reset_index(drop=True)
        sampled.attrs.clear()
        if required_column is None or set(
            sampled[required_column].astype(str)
        ) == required_values:
            sampled.attrs["bootstrap"] = {
                "seed": seed,
                "source_group_count": int(len(group_ids)),
                "sampled_group_draws": int(len(selected)),
                "unique_sampled_groups": int(len(np.unique(selected))),
                "rows": int(len(sampled)),
            }
            return sampled
    raise RuntimeError("Cluster bootstrap could not retain every required group value.")


def _select_support_sequences(
    rows: pd.DataFrame,
    *,
    count: int,
    seed: int,
) -> tuple[str, ...]:
    """Select diverse labeled training sequences for a support reference."""

    if count < 1:
        raise ValueError("Support reference count must be positive.")
    unique = rows.loc[:, ["Sequence", "SimilarityGroup"]].drop_duplicates(
        "Sequence"
    )
    if unique.empty:
        raise ValueError("Support reference data are empty.")
    rng = np.random.default_rng(seed)
    group_ids = np.asarray(sorted(unique["SimilarityGroup"].unique()))
    rng.shuffle(group_ids)
    selected_indices: list[int] = []
    for group_id in group_ids:
        candidates = unique.index[
            unique["SimilarityGroup"] == group_id
        ].to_numpy(dtype=np.int64)
        selected_indices.append(int(rng.choice(candidates)))
        if len(selected_indices) >= count:
            break
    if len(selected_indices) < min(count, len(unique)):
        selected_set = set(selected_indices)
        remaining = np.asarray(
            [index for index in unique.index if index not in selected_set],
            dtype=np.int64,
        )
        rng.shuffle(remaining)
        needed = min(count, len(unique)) - len(selected_indices)
        selected_indices.extend(int(index) for index in remaining[:needed])
    return tuple(
        unique.loc[index, "Sequence"]
        for index in selected_indices
    )


def _feature_embeddings(
    model: keras.Model,
    sequences: Sequence[str],
    *,
    layer_name: str,
    max_length: int,
    batch_size: int,
) -> np.ndarray:
    """Extract unit-normalized sequence representations from one model."""

    extractor = keras.Model(
        model.inputs[:2],
        model.get_layer(layer_name).output,
    )
    values: list[np.ndarray] = []
    for start in range(0, len(sequences), batch_size):
        selected = sequences[start : start + batch_size]
        probabilities, lengths = one_hot_inputs(selected, max_length)
        batch = np.asarray(
            extractor([probabilities, lengths], training=False),
            dtype=np.float32,
        )
        values.append(batch)
    embeddings = np.concatenate(values, axis=0)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


def _knn_distances(
    queries: np.ndarray,
    references: np.ndarray,
    *,
    k: int,
) -> np.ndarray:
    """Return the mean Euclidean distance to the k nearest references."""

    if queries.ndim != 2 or references.ndim != 2:
        raise ValueError("Queries and references must be two-dimensional.")
    if queries.shape[1] != references.shape[1]:
        raise ValueError("Query and reference embedding widths differ.")
    if not 1 <= k <= len(references):
        raise ValueError("k must not exceed the number of references.")
    squared = np.maximum(
        2.0 - 2.0 * np.matmul(queries, references.T),
        0.0,
    )
    nearest = np.partition(squared, kth=k - 1, axis=1)[:, :k]
    return np.sqrt(nearest).mean(axis=1)


def _build_support_artifact(
    path: Path,
    *,
    mic_models: Sequence[keras.Model],
    hc50_models: Sequence[keras.Model],
    mic_train: pd.DataFrame,
    mic_calibration: pd.DataFrame,
    hc50_train: pd.DataFrame,
    hc50_calibration: pd.DataFrame,
    max_length: int,
    batch_size: int,
    reference_count: int,
    k: int,
    quantile: float,
    seed: int,
) -> dict[str, object]:
    """Save labeled-data embedding references and calibrated distances."""

    if not 0.5 < quantile < 1.0:
        raise ValueError("Support distance quantile must be between 0.5 and 1.")
    mic_references = _select_support_sequences(
        mic_train,
        count=reference_count,
        seed=seed,
    )
    hc50_references = _select_support_sequences(
        hc50_train,
        count=reference_count,
        seed=seed + 1,
    )
    mic_calibration_sequences = tuple(
        mic_calibration["Sequence"].drop_duplicates().astype(str)
    )
    hc50_calibration_sequences = tuple(
        hc50_calibration["Sequence"].drop_duplicates().astype(str)
    )
    if not mic_calibration_sequences or not hc50_calibration_sequences:
        raise ValueError("Support calibration sequences cannot be empty.")

    mic_reference_embeddings: list[np.ndarray] = []
    mic_thresholds: list[float] = []
    for model in mic_models:
        references = _feature_embeddings(
            model,
            mic_references,
            layer_name="mic_output_norm",
            max_length=max_length,
            batch_size=batch_size,
        )
        calibration = _feature_embeddings(
            model,
            mic_calibration_sequences,
            layer_name="mic_output_norm",
            max_length=max_length,
            batch_size=batch_size,
        )
        distances = _knn_distances(calibration, references, k=k)
        mic_reference_embeddings.append(references)
        mic_thresholds.append(
            max(float(np.quantile(distances, quantile)), 1e-6)
        )

    hc50_reference_embeddings: list[np.ndarray] = []
    hc50_thresholds: list[float] = []
    for model in hc50_models:
        references = _feature_embeddings(
            model,
            hc50_references,
            layer_name="hc50_dense",
            max_length=max_length,
            batch_size=batch_size,
        )
        calibration = _feature_embeddings(
            model,
            hc50_calibration_sequences,
            layer_name="hc50_dense",
            max_length=max_length,
            batch_size=batch_size,
        )
        distances = _knn_distances(calibration, references, k=k)
        hc50_reference_embeddings.append(references)
        hc50_thresholds.append(
            max(float(np.quantile(distances, quantile)), 1e-6)
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        mic_reference_embeddings=np.stack(mic_reference_embeddings),
        hc50_reference_embeddings=np.stack(hc50_reference_embeddings),
        mic_distance_thresholds=np.asarray(mic_thresholds, dtype=np.float32),
        hc50_distance_thresholds=np.asarray(hc50_thresholds, dtype=np.float32),
    )
    return {
        "file": str(path),
        "reference_source": "property-specific labeled training splits",
        "calibration_source": {
            "mic": "similarity-group MIC validation split",
            "hc50": "similarity-group HC50 validation split",
        },
        "embedding_layers": {
            "mic": "mic_output_norm",
            "hc50": "hc50_dense",
        },
        "mic_reference_count": len(mic_references),
        "hc50_reference_count": len(hc50_references),
        "k": k,
        "distance_quantile": quantile,
        "mic_distance_thresholds": mic_thresholds,
        "hc50_distance_thresholds": hc50_thresholds,
    }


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
        "soft_input_consistency_weight": float(
            config.get("soft_input_consistency_weight", 0.05)
        ),
        "soft_input_consistency_epsilon": float(
            config.get("soft_input_consistency_epsilon", 0.05)
        ),
        "balanced_mic_batches": bool(config.get("balanced_mic_batches", False)),
        "mic_focus_species": tuple(config.get("mic_focus_species", ())),
        "mic_focus_min_length": int(config.get("mic_focus_min_length", 15)),
        "mic_focus_max_length": int(config.get("mic_focus_max_length", 30)),
        "mic_focus_repeat_count": int(config.get("mic_focus_repeat_count", 0)),
        "checkpoint_metric": str(config.get("checkpoint_metric", "val_loss")),
        "mic_activity_threshold_um": float(config.get("mic_activity_threshold_um", 10.0)),
        "mic_low_activity_weight": float(config.get("mic_low_activity_weight", 1.0)),
        "mic_threshold_pair_weight": float(config.get("mic_threshold_pair_weight", 1.0)),
        "mic_activity_batch_fractions": tuple(config.get("mic_activity_batch_fractions", ())),
        "mic_hard_pair_weight": float(config.get("mic_hard_pair_weight", 1.0)),
        "mic_pair_length_tolerance": int(config.get("mic_pair_length_tolerance", 3)),
    }


def _initialize_trainable_weights(
    target_model: keras.Model,
    source_path: Path,
) -> dict[str, object]:
    """Initialize trainable variables while retaining target data statistics."""

    source_model = keras.models.load_model(source_path, compile=False)
    copied_variables = 0
    for target_layer in target_model.layers:
        target_variables = target_layer.trainable_weights
        if not target_variables:
            continue
        try:
            source_layer = source_model.get_layer(target_layer.name)
        except ValueError as error:
            raise ValueError(
                f"Initialization model lacks layer {target_layer.name!r}: "
                f"{source_path}"
            ) from error
        source_variables = source_layer.trainable_weights
        if len(source_variables) != len(target_variables):
            raise ValueError(
                f"Layer {target_layer.name!r} has incompatible trainable "
                f"variable counts in {source_path}."
            )
        for source_variable, target_variable in zip(
            source_variables,
            target_variables,
            strict=True,
        ):
            if source_variable.shape != target_variable.shape:
                raise ValueError(
                    f"Layer {target_layer.name!r} has incompatible variable "
                    f"shapes in {source_path}: {source_variable.shape} versus "
                    f"{target_variable.shape}."
                )
            target_variable.assign(source_variable)
            copied_variables += 1
    if copied_variables == 0:
        raise ValueError(f"No trainable variables were copied from {source_path}.")
    return {
        "source_model": str(source_path),
        "source_sha256": _sha256_file(source_path),
        "copied_trainable_variables": copied_variables,
        "retained_target_non_trainable_variables": True,
    }


def _qmap_pretraining_splits(
    config: Mapping[str, object], base_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Prepare QMAP splits excluding exact downstream held-out sequences."""
    model_config = config["model"]
    source = model_config["mic_pretraining"]
    species = tuple(config["data"].get("species", DEFAULT_SPECIES))
    rows = load_mic_rows(
        resolve_path(base_dir, source["mic_csv"]), species,
        max_length=int(model_config["max_length"]),
    )
    downstream = pd.read_csv(resolve_path(base_dir, config["data"]["split_manifest"]))
    if set(downstream["Role"].astype(str)) != {"train", "validation", "test"}:
        raise ValueError("QMAP pretraining requires the downstream official MIC split.")
    held_out = set(downstream.loc[
        downstream["Role"].isin(["validation", "test"]), "Sequence"
    ].astype(str).str.strip().str.upper())
    rows = rows.loc[~rows["Sequence"].isin(held_out)].copy()
    manifest = pd.read_csv(resolve_path(base_dir, source["split_manifest"]))
    return _prepare_mic_splits(
        rows, species=species, benchmark_manifest=manifest,
        split_config=config["split"]["mic"],
    )


def _pretrain_qmap_member(
    config: Mapping[str, object], base_dir: Path, seed: int, output_path: Path,
) -> None:
    """Train a fresh QMAP MIC member before downstream fine-tuning."""
    output_root = resolve_path(base_dir, config["training"]["output_dir"])
    if not output_path.resolve().is_relative_to(output_root.resolve()):
        raise ValueError("Fresh QMAP weights must be saved inside this run's property output.")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite QMAP pretraining weights: {output_path}")
    splits = _qmap_pretraining_splits(config, base_dir)
    model_config = config["model"]
    training = config["training"]
    max_length = int(model_config["max_length"])
    species = tuple(config["data"].get("species", DEFAULT_SPECIES))
    statistics = _mic_physicochemical_statistics(splits["train"], max_length=max_length)
    model = build_mic_model(
        max_length=max_length, species_count=len(species), pretrained_encoder=None,
        physicochemical_mean=statistics["mean"],
        physicochemical_variance=statistics["variance"], **model_config["mic"],
    )
    train_rows = splits["train"]
    if training.get("bootstrap_similarity_groups", True):
        train_rows = _bootstrap_similarity_groups(train_rows, seed=seed, required_column="Species")
    arguments = _training_arguments(training)
    arguments["seed"] = seed
    arguments["mic_focus_repeat_count"] = 0
    arguments["checkpoint_metric"] = "val_loss"
    print(f"Training QMAP MIC seed={seed} from random initialization", flush=True)
    history = train_regressor(
        model, train_rows, splits["validation"], max_length=max_length,
        species_to_index={name: index for index, name in enumerate(species)}, **arguments,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(output_path)
    _write_history(output_path.parent / f"mic_training_log_seed_{seed}.csv", history)
    _concat_without_attrs(tuple(splits.values())).to_csv(
        output_path.parent / f"mic_split_manifest_seed_{seed}.csv", index=False,
    )


def _train_member(config: Mapping[str, object], base_dir: Path, kind: str, seed: int) -> None:
    """Train one measured-label ensemble member in a process restricted to one GPU."""

    devices = configure_visible_gpus(tf)
    set_global_determinism(seed, tf)
    print(
        f"Training {kind} seed={seed}; "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}; devices={devices}",
        flush=True,
    )
    data = config["data"]
    if data.get("mode", "measured") != "measured":
        raise ValueError("Only measured-label property training is supported.")
    model_config = config["model"]
    training = config["training"]
    max_length = int(model_config["max_length"])
    species = tuple(data.get("species", DEFAULT_SPECIES))
    auxiliary_species = tuple(data.get("auxiliary_species", ()))
    model_species = (*species, *auxiliary_species)
    pretrained = model_config.get("pretrained_encoder_path")
    encoder = (
        load_pretrained_property_encoder(resolve_path(base_dir, pretrained), max_length=max_length)
        if pretrained else None
    )
    if kind == "mic":
        if (model_config.get("mic_pretraining") is not None):
            initial_path = resolve_path(base_dir, model_config["mic_initial_model_paths"][str(seed)])
            _pretrain_qmap_member(config, base_dir, seed, initial_path)
            set_global_determinism(seed, tf)
        manifest = pd.read_csv(resolve_path(base_dir, data["split_manifest"]))
        rows = load_mic_rows(
            resolve_path(base_dir, data["mic_csv"]), species, max_length=max_length,
        )
        auxiliary_rows = (
            load_mic_rows(
                resolve_path(base_dir, data["mic_csv"]),
                auxiliary_species,
                max_length=max_length,
            )
            if auxiliary_species
            else None
        )
        splits = _prepare_mic_splits(
            rows, species=species, benchmark_manifest=manifest,
            split_config=config["split"]["mic"],
            auxiliary_rows=auxiliary_rows,
            auxiliary_species=auxiliary_species,
            auxiliary_total_weight=float(data.get("auxiliary_total_weight", 0.0)),
        )
        statistics = _mic_physicochemical_statistics(splits["train"], max_length=max_length)
        model = build_mic_model(
            max_length=max_length,
            species_count=len(model_species),
            pretrained_encoder=encoder,
            physicochemical_mean=statistics["mean"],
            physicochemical_variance=statistics["variance"],
            **model_config["mic"],
        )
        initialization_paths = model_config.get("mic_initial_model_paths", {})
        if not isinstance(initialization_paths, Mapping):
            raise ValueError("model.mic_initial_model_paths must be an object.")
        initialization_value = initialization_paths.get(str(seed))
        if initialization_value is None:
            if model_config.get("mic_pretraining") is not None or initialization_paths:
                raise ValueError(f"No MIC initialization model is configured for seed {seed}.")
            print(f"Training MIC seed={seed} from random initialization", flush=True)
        else:
            if not isinstance(initialization_value, str) or not initialization_value.strip():
                raise ValueError(f"MIC initialization path for seed {seed} must be a string.")
            initialization_path = resolve_path(base_dir, initialization_value)
            if not initialization_path.is_file():
                raise FileNotFoundError(
                    f"MIC initialization model was not found: {initialization_path}"
                )
            initialization = _initialize_trainable_weights(model, initialization_path)
            print(
                f"Initialized MIC seed={seed} from {initialization_path}; "
                f"copied {initialization['copied_trainable_variables']} trainable variables",
                flush=True,
            )
        species_to_index = {
            name: index for index, name in enumerate(model_species)
        }
    else:
        rows = load_hc50_rows(resolve_path(base_dir, data["hc50_csv"]), max_length=max_length)
        splits = _prepare_hc50_splits(
            rows, split_config=config["split"]["hc50"],
        )
        model = build_hc50_model(
            max_length=max_length, pretrained_encoder=encoder,
            **model_config["hc50"],
        )
        species_to_index = None
    train_rows = splits["train"]
    if training.get("bootstrap_similarity_groups", True):
        train_rows = _bootstrap_similarity_groups(
            train_rows, seed=seed, required_column="Species" if kind == "mic" else None,
        )
    arguments = _training_arguments(training)
    arguments["seed"] = seed
    history = train_regressor(
        model, train_rows, splits["validation"], max_length=max_length,
        species_to_index=species_to_index, **arguments,
    )
    output = resolve_path(base_dir, training["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    model.save(output / f"{kind}_model_seed_{seed}.keras")
    _write_history(output / f"{kind}_training_log_seed_{seed}.csv", history)


def _run_member_jobs(
    config_path: str, config: Mapping[str, object], base_dir: Path,
) -> None:
    """Schedule isolated model jobs, at most one per visible GPU; reap on failure."""

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        [value.strip() for value in visible.split(",") if value.strip() and value.strip() != "-1"]
        if visible is not None
        else [str(index) for index, _ in enumerate(tf.config.list_physical_devices("GPU"))]
    )
    devices = devices or ["-1"]
    if len(devices) != len(set(devices)):
        raise ValueError("CUDA_VISIBLE_DEVICES must not repeat a GPU.")
    training = config["training"]
    jobs = deque()
    for kind in ("mic", "hc50"):
        seeds = tuple(int(value) for value in training.get(f"{kind}_ensemble_seeds", [training["seed"]]))
        if not seeds or len(seeds) != len(set(seeds)):
            raise ValueError(f"{kind}_ensemble_seeds must contain unique integer seeds.")
        for seed in seeds:
            directory = resolve_path(base_dir, training["output_dir"])
            model_path = directory / f"{kind}_model_seed_{seed}.keras"
            history_path = directory / f"{kind}_training_log_seed_{seed}.csv"
            jobs.append((kind, seed))
    output = resolve_path(base_dir, training["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    active: dict[str, tuple[subprocess.Popen, Path]] = {}
    try:
        while jobs or active:
            for device in devices:
                if device in active or not jobs:
                    continue
                kind, seed = jobs.popleft()
                log_path = output / f"{kind}_worker_seed_{seed}.log"
                environment = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
                # Bound CPU pools as well: four TF processes must not each claim every core.
                environment.setdefault("TF_NUM_INTRAOP_THREADS", "2")
                environment.setdefault("TF_NUM_INTEROP_THREADS", "2")
                with log_path.open("w", encoding="utf-8") as log:
                    process = subprocess.Popen(
                        [
                            sys.executable, "-m", "stch_amp.train_properties",
                            "--config", str(Path(config_path).resolve()),
                            "--member", kind, "--member-seed", str(seed),
                        ],
                        env=environment, stdout=log, stderr=subprocess.STDOUT,
                    )
                active[device] = (process, log_path)
                print(f"Started {kind} seed={seed} on GPU {device}; log={log_path}", flush=True)
            for device, (process, log_path) in list(active.items()):
                result = process.poll()
                if result is None:
                    continue
                if result != 0:
                    raise RuntimeError(f"Property worker on GPU {device} exited {result}; see {log_path}")
                print(f"Completed GPU {device}: {log_path.name}", flush=True)
                del active[device]
            if active:
                time.sleep(0.2)
    finally:
        for process, _ in active.values():
            if process.poll() is None:
                process.terminate()
        for process, _ in active.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main() -> None:
    args = parse_args()
    config, base_dir = load_config(args.config)
    if args.member is not None:
        if args.member_seed is None:
            raise ValueError("--member requires --member-seed.")
        _train_member(config, base_dir, args.member, args.member_seed)
        return
    if config["data"].get("mode", "measured") != "measured":
        raise ValueError("Only measured-label property training is supported.")
    _run_member_jobs(args.config, config, base_dir)
    configure_visible_gpus(tf)
    data_config = config["data"]
    split_config = config["split"]
    model_config = config["model"]
    training_config = config["training"]
    aggregation = config["aggregation"]
    seed = int(training_config["seed"])
    bootstrap_groups = bool(
        training_config.get("bootstrap_similarity_groups", True)
    )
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
    auxiliary_species = tuple(data_config.get("auxiliary_species", ()))
    model_species = (*species, *auxiliary_species)
    if len(model_species) != len(set(model_species)):
        raise ValueError("Target and auxiliary MIC species must be unique.")
    objective_species = tuple(
        str(value) for value in aggregation.get("objective_species", species)
    )
    if not objective_species or len(objective_species) != len(
        set(objective_species)
    ):
        raise ValueError("aggregation.objective_species must be non-empty and unique.")
    unknown_objective_species = set(objective_species).difference(species)
    if unknown_objective_species:
        raise ValueError(
            "aggregation.objective_species must be a subset of data.species: "
            f"{sorted(unknown_objective_species)}"
        )
    max_length = int(model_config["max_length"])
    pretrained_encoder_value = model_config.get("pretrained_encoder_path")
    pretrained_encoder_path = None
    pretrained_encoder_record = None
    if pretrained_encoder_value is not None:
        if not isinstance(pretrained_encoder_value, str) or not (
            pretrained_encoder_value.strip()
        ):
            raise ValueError(
                "model.pretrained_encoder_path must name the pretrained "
                "property_encoder.keras artifact."
            )
        pretrained_encoder_path = resolve_path(
            base_dir,
            pretrained_encoder_value,
        )
        if not pretrained_encoder_path.is_file():
            raise FileNotFoundError(
                f"Pretrained property encoder was not found: "
                f"{pretrained_encoder_path}. Run property-encoder pretraining first."
            )
        pretrained_encoder_metadata_path = (
            pretrained_encoder_path.parent / "property_encoder_metadata.json"
        )
        pretrained_encoder_record = {
            "model_file": str(pretrained_encoder_path),
            "model_sha256": _sha256_file(pretrained_encoder_path),
            "metadata_file": (
                str(pretrained_encoder_metadata_path)
                if pretrained_encoder_metadata_path.is_file()
                else None
            ),
            "metadata_sha256": (
                _sha256_file(pretrained_encoder_metadata_path)
                if pretrained_encoder_metadata_path.is_file()
                else None
            ),
            "ensemble_initialization": (
                "fresh model load for every MIC and HC50 ensemble member"
            ),
            "supervised_training": "encoder and property-specific head are fine-tuned",
        }
    mic_initial_model_values = model_config.get("mic_initial_model_paths", {})
    if not isinstance(mic_initial_model_values, Mapping):
        raise ValueError("model.mic_initial_model_paths must be an object.")
    mic_seeds = tuple(
        int(value)
        for value in training_config.get("mic_ensemble_seeds", [seed])
    )
    expected_initialization_keys = {str(value) for value in mic_seeds}
    if set(mic_initial_model_values) != expected_initialization_keys and not (
        model_config.get("mic_pretraining") is None and not mic_initial_model_values
    ):
        raise ValueError(
            "model.mic_initial_model_paths must be empty for random initialization "
            "or contain exactly the configured MIC ensemble seeds: "
            f"{sorted(expected_initialization_keys)}."
        )
    mic_initialization_record = {}
    if mic_initial_model_values:
        for member_seed in mic_seeds:
            initialization_value = mic_initial_model_values[str(member_seed)]
            if not isinstance(initialization_value, str) or not initialization_value.strip():
                raise ValueError(
                    f"MIC initialization path for seed {member_seed} must be a string."
                )
            initialization_path = resolve_path(base_dir, initialization_value)
            if not initialization_path.is_file():
                raise FileNotFoundError(
                    f"QMAP MIC initialization model was not found: {initialization_path}"
                )
            mic_initialization_record[str(member_seed)] = {
                "model_file": str(initialization_path),
                "model_sha256": _sha256_file(initialization_path),
            }
    if model_config.get("mic_pretraining") is not None:
        mic_initialization_mode = "qmap_pretrained"
    elif mic_initialization_record:
        mic_initialization_mode = "existing_model"
    else:
        mic_initialization_mode = "random"
    output_dir = resolve_path(base_dir, training_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    benchmark_manifest_path = resolve_path(base_dir, data_config["split_manifest"])
    if not benchmark_manifest_path.is_file():
        raise FileNotFoundError(
            f"MIC split manifest was not found: {benchmark_manifest_path}. "
            "Run property-data preparation first."
        )
    benchmark_manifest = pd.read_csv(benchmark_manifest_path)
    mic_rows = load_mic_rows(
        resolve_path(base_dir, data_config["mic_csv"]),
        species,
        max_length=max_length,
    )
    auxiliary_mic_rows = (
        load_mic_rows(
            resolve_path(base_dir, data_config["mic_csv"]),
            auxiliary_species,
            max_length=max_length,
        )
        if auxiliary_species
        else None
    )
    mic_excluded_over_max_length = int(
        mic_rows.attrs.get("excluded_over_max_length", 0)
    )
    mic_splits = _prepare_mic_splits(
        mic_rows,
        species=species,
        benchmark_manifest=benchmark_manifest,
        split_config=split_config["mic"],
        auxiliary_rows=auxiliary_mic_rows,
        auxiliary_species=auxiliary_species,
        auxiliary_total_weight=float(data_config.get("auxiliary_total_weight", 0.0)),
    )
    mic_means, mic_scales = mic_splits["train"].attrs["normalization"]
    mic_descriptor_statistics = _mic_physicochemical_statistics(
        mic_splits["train"], max_length=max_length,
    )
    mic_species_weights = mic_splits["train"].attrs["species_weights"]
    species_to_index = {name: index for index, name in enumerate(model_species)}
    if not mic_seeds or len(mic_seeds) != len(set(mic_seeds)):
        raise ValueError("mic_ensemble_seeds must contain unique integer seeds.")
    mic_models: list[keras.Model] = []
    mic_histories: list[list[dict[str, float | int]]] = []
    mic_model_paths: list[Path] = []
    mic_bootstrap: list[dict[str, object]] = []
    for member_index, member_seed in enumerate(mic_seeds, start=1):
        print(
            f"Loading trained MIC ensemble member {member_index}/{len(mic_seeds)} "
            f"with seed {member_seed}"
        )
        model_path = output_dir / f"mic_model_seed_{member_seed}.keras"
        mic_model = keras.models.load_model(model_path, compile=False)
        member_train_rows = (
            _bootstrap_similarity_groups(
                mic_splits["train"],
                seed=member_seed,
                required_column="Species",
            )
            if bootstrap_groups
            else mic_splits["train"]
        )
        history = pd.read_csv(output_dir / f"mic_training_log_seed_{member_seed}.csv").to_dict("records")
        mic_models.append(mic_model)
        mic_histories.append(history)
        mic_model_paths.append(model_path)
        mic_bootstrap.append(
            dict(
                member_train_rows.attrs.get(
                    "bootstrap",
                    {
                        "seed": member_seed,
                        "method": "disabled",
                        "rows": int(len(member_train_rows)),
                    },
                )
            )
        )
    mic_evaluation_splits = {
        name: frame for name, frame in mic_splits.items()
    }
    mic_metrics = {
        name: _mic_metrics(
            mic_models,
            frame,
            species=species,
            model_species=model_species,
            means=mic_means,
            scales=mic_scales,
            max_length=max_length,
            batch_size=int(training_config["batch_size"]),
            include_stratified=name == "test",
        )
        for name, frame in mic_evaluation_splits.items()
    }
    mic_manifest = _concat_without_attrs(tuple(mic_splits.values()))
    mic_manifest.to_csv(output_dir / "mic_split_manifest.csv", index=False)
    mic_rows.to_csv(output_dir / "normalized_mic.csv", index=False)
    mic_grouping = dict(
        mic_splits["train"].attrs.get("similarity_grouping", {})
    )
    mic_benchmark = dict(mic_splits["train"].attrs.get("benchmark", {}))
    mic_metadata = {
        "data_mode": "measured",
        "target_kind": "measured_label",
        "physicochemical_features": mic_descriptor_statistics,
        "model_type": (
            "species_conditioned_differentiable_transformer_ensemble"
        ),
        "pretrained_encoder": pretrained_encoder_record,
        "target_provenance": (
            "measured MIC labels"
        ),
        "qmap_initialization": {
            "enabled": bool(mic_initialization_record),
            "members": mic_initialization_record,
            "transfer": "trainable variables only" if mic_initialization_record else "none",
            "normalization": (
                "refit on esAMPMIC train split"
            ),
            "fine_tuning": (
                "esAMPMIC train with validation early stopping"
                if mic_initialization_record
                else "not applicable; trained on esAMPMIC from random weights"
            ),
        },
        "mic_initialization_mode": mic_initialization_mode,
        "target": "log10(MIC_uM)",
        "target_conversion": "log10 of explicit MIC in micromolar",
        "target_direction": "lower is stronger",
        "species_order": list(model_species),
        "objective_species": list(objective_species),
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
                "mean_weight * mean(log10 MIC_uM) + "
                "weakest_weight * max(log10 MIC_uM)"
            ),
        },
        "data": {
            "source_csv": str(resolve_path(base_dir, data_config["mic_csv"])),
            "rows": int(len(mic_rows)) + (
                0 if auxiliary_mic_rows is None else int(len(auxiliary_mic_rows))
            ),
            "excluded_over_max_length": mic_excluded_over_max_length,
            "rows_by_species": {
                name: int(
                    np.count_nonzero(mic_rows["Species"] == name)
                    + (
                        0
                        if auxiliary_mic_rows is None
                        else np.count_nonzero(auxiliary_mic_rows["Species"] == name)
                    )
                )
                for name in model_species
            },
            "mic_um_range": [
                float(mic_rows["MIC_uM"].min()),
                float(mic_rows["MIC_uM"].max()),
            ],
        },
        "split": {
            "method": (
                "QMAP fixed test split with >=0.60 global-identity exclusion; "
                "development train/validation use connected k-mer groups"
            ),
            "manifest": str(benchmark_manifest_path),
            **_similarity_config(split_config["mic"]),
            **mic_grouping,
            **mic_benchmark,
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
                    "bootstrap": bootstrap,
                }
                for member_seed, model_path, history, bootstrap in zip(
                    mic_seeds,
                    mic_model_paths,
                    mic_histories,
                    mic_bootstrap,
                )
            ],
            "loss": (
                "Huber + same-species pairwise ranking + "
                "soft-input consistency"
            ),
            "species_balance": {
                "method": (
                    "equal-count species batches with unit sample weights"
                    if training_config.get("balanced_mic_batches", False)
                    else "inverse training-row count, normalized to mean one"
                ),
                "sample_weight_by_species": {
                    name: (
                        1.0
                        if training_config.get("balanced_mic_batches", False)
                        else float(mic_species_weights[name])
                    )
                    for name in model_species
                },
            },
            "auxiliary_training": dict(
                mic_splits["train"].attrs.get("auxiliary_training", {})
            ),
            "ranking_weight": float(training_config["ranking_weight"]),
            "soft_input_consistency_weight": float(
                training_config.get("soft_input_consistency_weight", 0.05)
            ),
            "soft_input_consistency_epsilon": float(
                training_config.get("soft_input_consistency_epsilon", 0.05)
            ),
        },
        "metrics": mic_metrics,
    }

    hc50_rows = load_hc50_rows(
        resolve_path(base_dir, data_config["hc50_csv"]),
        max_length=max_length,
    )
    hc50_excluded_over_max_length = int(
        hc50_rows.attrs.get("excluded_over_max_length", 0)
    )
    hc50_splits = _prepare_hc50_splits(
        hc50_rows,
        split_config=split_config["hc50"],
    )
    hc50_mean, hc50_scale = hc50_splits["train"].attrs["normalization"]
    hc50_seeds = tuple(
        int(value)
        for value in training_config.get("hc50_ensemble_seeds", [seed])
    )
    if not hc50_seeds or len(hc50_seeds) != len(set(hc50_seeds)):
        raise ValueError("hc50_ensemble_seeds must contain unique integer seeds.")
    hc50_models: list[keras.Model] = []
    hc50_histories: list[list[dict[str, float | int]]] = []
    hc50_model_paths: list[Path] = []
    hc50_bootstrap: list[dict[str, object]] = []
    for member_index, member_seed in enumerate(hc50_seeds, start=1):
        print(
            f"Loading trained HC50 ensemble member {member_index}/{len(hc50_seeds)} "
            f"with seed {member_seed}"
        )
        model_path = output_dir / f"hc50_model_seed_{member_seed}.keras"
        hc50_model = keras.models.load_model(model_path, compile=False)
        member_train_rows = (
            _bootstrap_similarity_groups(
                hc50_splits["train"],
                seed=member_seed,
            )
            if bootstrap_groups
            else hc50_splits["train"]
        )
        history = pd.read_csv(output_dir / f"hc50_training_log_seed_{member_seed}.csv").to_dict("records")
        hc50_models.append(hc50_model)
        hc50_histories.append(history)
        hc50_model_paths.append(model_path)
        hc50_bootstrap.append(
            dict(
                member_train_rows.attrs.get(
                    "bootstrap",
                    {
                        "seed": member_seed,
                        "method": "disabled",
                        "rows": int(len(member_train_rows)),
                    },
                )
            )
        )
    hc50_evaluation_splits = {
        name: frame for name, frame in hc50_splits.items()
    }
    hc50_metrics = {
        name: _hc50_metrics(
            hc50_models,
            frame,
            mean=hc50_mean,
            scale=hc50_scale,
            max_length=max_length,
            batch_size=int(training_config["batch_size"]),
            include_stratified=name == "test",
        )
        for name, frame in hc50_evaluation_splits.items()
    }
    hc50_manifest = _concat_without_attrs(tuple(hc50_splits.values()))
    hc50_manifest.to_csv(output_dir / "hc50_split_manifest.csv", index=False)
    hc50_rows.to_csv(output_dir / "normalized_hc50.csv", index=False)
    hc50_grouping = dict(
        hc50_splits["train"].attrs.get("similarity_grouping", {})
    )
    hc50_benchmark = dict(
        hc50_splits["train"].attrs.get("benchmark", {})
    )
    hc50_metadata = {
        "dataset": "HemoPI2",
        "data_mode": "measured",
        "target_kind": "measured_label",
                "target_provenance": (
            "HemoPI2 measured HC50 labels"
        ),
        "model_type": (
            "differentiable_transformer_physicochemical_ensemble"
        ),
        "pretrained_encoder": pretrained_encoder_record,
        "target": "log10(HC50_uM)",
        "target_direction": "higher is safer",
        "max_length": max_length,
        "normalization": {
            "fit_split": "HemoPI2 training split only",
            "mean": float(hc50_mean),
            "std": float(hc50_scale),
        },
        "features": {
            "sequence": (
                "Soft-input Transformer with property-specific supervised training"
            ),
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
            "source_csv": str(resolve_path(base_dir, data_config["hc50_csv"])),
            "rows": int(len(hc50_rows)),
            "excluded_over_max_length": hc50_excluded_over_max_length,
            "source_selection": (
                "HemoPI2 original HC50 labels only; no source calibration"
            ),
        },
        "split": {
            "method": (
                "HemoPI2 official independent test; development train/validation "
                "use connected k-mer groups"
            ),
            "manifest": "DatasetRole in source_csv",
            **_similarity_config(split_config["hc50"]),
            **hc50_grouping,
            **hc50_benchmark,
            "rows": {
                name: int(len(frame)) for name, frame in hc50_splits.items()
            },
            "test": "HemoPI2 official independent_dataset.csv",
        },
        "training": {
            "epochs_requested": int(training_config["epochs"]),
            "ensemble_size": len(hc50_models),
            "member_seeds": list(hc50_seeds),
            "members": [
                {
                    "seed": member_seed,
                    "model_file": model_path.name,
                    "epochs_completed": len(history),
                    "best_validation_loss": float(
                        min(row["val_loss"] for row in history)
                    ),
                    "bootstrap": bootstrap,
                }
                for member_seed, model_path, history, bootstrap in zip(
                    hc50_seeds,
                    hc50_model_paths,
                    hc50_histories,
                    hc50_bootstrap,
                )
            ],
            "loss": "Huber + pairwise ranking + soft-input consistency",
            "ranking_weight": float(training_config["ranking_weight"]),
            "soft_input_consistency_weight": float(
                training_config.get("soft_input_consistency_weight", 0.05)
            ),
            "soft_input_consistency_epsilon": float(
                training_config.get("soft_input_consistency_epsilon", 0.05)
            ),
        },
        "metrics": hc50_metrics,
    }

    support_path = output_dir / "property_support.npz"
    support_metadata = _build_support_artifact(
        support_path,
        mic_models=mic_models,
        hc50_models=hc50_models,
        mic_train=mic_splits["train"],
        mic_calibration=mic_splits["validation"],
        hc50_train=hc50_splits["train"],
        hc50_calibration=hc50_splits["validation"],
        max_length=max_length,
        batch_size=int(training_config["batch_size"]),
        reference_count=int(training_config.get("support_reference_count", 1024)),
        k=int(training_config.get("support_k", 5)),
        quantile=float(training_config.get("support_distance_quantile", 0.95)),
        seed=int(training_config.get("support_seed", seed + 101)),
    )
    _write_json(output_dir / "property_support_metadata.json", support_metadata)
    mic_metadata["support_region"] = support_metadata
    hc50_metadata["support_region"] = support_metadata
    _write_json(output_dir / "mic_metadata.json", mic_metadata)
    _write_json(output_dir / "hc50_metadata.json", hc50_metadata)

    summary = {
        "objective_count": 2,
        "objectives": [
            "broad-spectrum log10 MIC; minimize",
            "log10 HC50; maximize",
        ],
        "mic_models": [str(path) for path in mic_model_paths],
        "mic_metadata": str(output_dir / "mic_metadata.json"),
        "hc50_models": [str(path) for path in hc50_model_paths],
        "hc50_metadata": str(output_dir / "hc50_metadata.json"),
        "support_artifact": str(support_path),
        "pretrained_property_encoder": pretrained_encoder_record,
        "qmap_mic_initialization": mic_initialization_record,
        "mic_initialization_mode": mic_initialization_mode,
        "cnn_audit_enabled": False,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    _write_json(output_dir / "training_summary.json", summary)
    print(f"Saved {len(mic_model_paths)} MIC predictors to {output_dir}")
    print(f"Saved {len(hc50_model_paths)} HC50 predictors to {output_dir}")


if __name__ == "__main__":
    main()


__all__ = ["train_regressor"]
