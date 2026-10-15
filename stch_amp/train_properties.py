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
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from .config_io import file_digest, load_config, read_json, resolve_path, write_json
from .predictors.property_model import (
    DEFAULT_SPECIES,
    build_hc50_model,
    load_hc50_rows,
    load_mic_rows,
    mic_pair_ranking_metrics,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train species-conditioned MIC and independent HC50 models."
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_DIR / "configs" / "property_model.json"),
        help="Path to config JSON.",
    )
    parser.add_argument("--member", choices=("hc50",), help=argparse.SUPPRESS)
    parser.add_argument("--member-seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--prott5-mic", action="store_true", help="Train frozen-ProtT5 MIC heads using the existing measured-label splits.")
    parser.add_argument("--source-experiment", type=Path, help="Completed experiment supplying the frozen HC50 ensemble.")
    parser.add_argument("--output-dir", type=Path, help="Separate directory for the ProtT5 MIC experiment.")
    parser.add_argument("--prott5-finalize", action="store_true", help="Finalize an existing complete set of ProtT5 heads without retraining.")
    parser.add_argument("--prott5-lora-from", type=Path, help="Short supervised LoRA adaptation of a completed frozen-ProtT5 baseline.")
    args = parser.parse_args()
    if args.prott5_finalize and not args.prott5_mic:
        parser.error("--prott5-finalize requires --prott5-mic")
    if (args.output_dir is not None or args.source_experiment is not None) and not (args.prott5_mic or args.prott5_lora_from):
        parser.error("ProtT5 output/source options require a ProtT5 training mode")
    return args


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
    embedding_store = rows.attrs.get("prott5_embeddings")
    if embedding_store is not None:
        inputs[0] = tf.convert_to_tensor(
            embedding_store.lookup(selected["Sequence"].astype(str)), dtype=tf.float32,
        )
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
    ranking_pair_mode: str = "all",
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
        ranking_pair_mode=ranking_pair_mode,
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


def _mic_ranking_rows(
    rows: pd.DataFrame, *, species_to_index: Mapping[str, int],
    means: np.ndarray, scales: np.ndarray,
) -> pd.DataFrame:
    """Attach measured pair labels using the existing train-only normalization."""
    if not {"Log10MIC_uM", "Species", "StandardizedTarget"}.issubset(rows):
        raise ValueError("Low-MIC pair training requires measured log MIC labels.")
    indices = np.asarray([species_to_index[str(name)] for name in rows["Species"]])
    mean = np.asarray(means)[indices]
    scale = np.asarray(scales)[indices]
    target = rows["Log10MIC_uM"].to_numpy(dtype=np.float64)
    if (
        not np.isfinite(target).all() or not np.isfinite(mean).all()
        or not np.isfinite(scale).all() or np.any(scale <= 0.0)
    ):
        raise ValueError("Low-MIC labels and normalization must be finite with positive scales.")
    if not np.allclose((target - mean) / scale, rows["StandardizedTarget"], atol=1e-5):
        raise ValueError("Low-MIC normalization differs from the regression targets.")
    result = rows.copy()
    result["RankingTarget"] = target
    result["RankingMean"] = mean
    result["RankingScale"] = scale
    return result


def _mic_local_difference_pairs(
    rows: pd.DataFrame, *, minimum_identity: float = 0.9,
    minimum_fold_difference: float = 2.0, maximum_active_um: float = 20.0,
) -> pd.DataFrame:
    """Find distinct same-species measured pairs; returned indices address rows.

    Only equal-length substitution neighbours are used. Duplicate bootstrap
    rows are collapsed for the auxiliary pairs, without changing regression.
    No held-out rows or external predictions enter this function.
    """
    if not (0 < minimum_identity < 1) or not math.isfinite(minimum_fold_difference) or minimum_fold_difference <= 1:
        raise ValueError("Local pairs require identity in (0,1) and a fold difference >1.")
    if not math.isfinite(maximum_active_um) or maximum_active_um <= 0:
        raise ValueError("Local pair activity limit must be finite and positive.")
    required = {"Sequence", "Species", "Log10MIC_uM"}
    if not required.issubset(rows):
        raise ValueError("Local pairs require measured sequence, species and log MIC.")
    working = rows.reset_index(drop=True).copy()
    if not np.isfinite(working.Log10MIC_uM.to_numpy(float)).all():
        raise ValueError("Local pair measured labels must be finite.")
    conflicts = working.groupby(["Species", "Sequence"]).Log10MIC_uM.nunique()
    if (conflicts > 1).any():
        raise ValueError("Conflicting measured labels for the same sequence/species.")
    working = working.drop_duplicates(["Species", "Sequence"])
    result = []
    minimum_gap = math.log10(minimum_fold_difference)
    active_limit = math.log10(maximum_active_um)
    for (species, length), group in working.groupby(["Species", working.Sequence.str.len()], sort=True):
        sequences = group.Sequence.tolist()
        labels = group.Log10MIC_uM.to_numpy(float)
        indices = group.index.to_numpy()
        encoded = np.asarray([list(s) for s in sequences])
        maximum_changes = math.floor(length * (1 - minimum_identity) + 1e-8)
        for i in range(len(group) - 1):
            changes = (encoded[i + 1:] != encoded[i]).sum(axis=1)
            eligible = (changes > 0) & (changes <= maximum_changes)
            eligible &= np.abs(labels[i + 1:] - labels[i]) >= minimum_gap - 1e-8
            eligible &= np.minimum(labels[i + 1:], labels[i]) <= active_limit + 1e-8
            for j in np.flatnonzero(eligible) + i + 1:
                result.append({"left_index": int(indices[i]), "right_index": int(indices[j]),
                               "Species": str(species), "left_sequence": sequences[i],
                               "right_sequence": sequences[j], "length": int(length),
                               "substitutions": int(changes[j - i - 1]),
                               "measured_log10_difference": float(labels[j] - labels[i])})
    return pd.DataFrame(result, columns=["left_index", "right_index", "Species", "left_sequence",
        "right_sequence", "length", "substitutions", "measured_log10_difference"])


def _local_difference_loss(
    predictions: tf.Tensor, targets: tf.Tensor, *, huber_delta: float,
) -> tf.Tensor:
    """Huber error of right-minus-left differences in standardized log MIC.

    Inputs have equal even length: all left rows, followed by all right rows.
    Standardization uses each species' train-only scale, as in regression.
    """
    predictions = tf.reshape(predictions, [-1])
    targets = tf.cast(tf.reshape(targets, [-1]), predictions.dtype)
    tf.debugging.assert_equal(tf.size(predictions), tf.size(targets))
    tf.debugging.assert_positive(tf.size(targets))
    tf.debugging.assert_equal(tf.size(targets) % 2, 0)
    midpoint = tf.size(targets) // 2
    errors = ((predictions[midpoint:] - predictions[:midpoint])
              - (targets[midpoint:] - targets[:midpoint]))
    absolute = tf.abs(errors)
    delta = tf.cast(huber_delta, errors.dtype)
    return tf.reduce_mean(tf.where(absolute <= delta, .5 * tf.square(errors),
                                  delta * (absolute - .5 * delta)))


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
    mic_ranking_pair_mode: str = "all",
    mic_ranking_maximum_um: float = 20.0,
    mic_ranking_minimum_log_difference: float = 0.15,
    mic_normalization: tuple[np.ndarray, np.ndarray] | None = None,
    mic_local_difference_weight: float = 0.0,
    mic_local_pair_batch_size: int = 32,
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
    if not math.isfinite(mic_local_difference_weight) or mic_local_difference_weight < 0:
        raise ValueError("Local difference weight must be finite and non-negative.")
    local_pairs = pd.DataFrame()
    local_rng = np.random.default_rng(seed + 49157)
    if mic_local_difference_weight:
        if species_to_index is None or ranking_weight != 0 or mic_ranking_pair_mode != "all":
            raise ValueError("Local difference training replaces MIC ranking, with measured labels only.")
        if mic_activity_batch_fractions:
            raise ValueError("Local difference training cannot change activity sampling.")
        if balanced_mic_batches or mic_focus_repeat_count or mic_low_activity_weight != 1:
            raise ValueError("Local difference training requires unchanged regression sampling.")
        if mic_local_pair_batch_size < len(species_to_index):
            raise ValueError("Local pair batch size must cover every species.")
        local_pairs = _mic_local_difference_pairs(train_rows)
        missing = set(species_to_index) - set(local_pairs.Species)
        if missing:
            raise ValueError(f"No eligible measured local pairs for species: {sorted(missing)}")
    optimizer = keras.optimizers.Adam(learning_rate)
    trainable_variables = list(model.trainable_weights)
    activity_batches = bool(mic_activity_batch_fractions)
    if mic_ranking_pair_mode not in {"all", "low_mic_length_matched"}:
        raise ValueError("Unsupported MIC ranking pair mode.")
    matched_pairs = (
        species_to_index is not None
        and mic_ranking_pair_mode == "low_mic_length_matched"
    )
    regression_validation_rows = validation_rows
    if matched_pairs:
        if (
            activity_batches or balanced_mic_batches or mic_focus_repeat_count
            or mic_low_activity_weight != 1.0 or mic_threshold_pair_weight != 1.0
            or mic_hard_pair_weight != 1.0
        ):
            raise ValueError("Low-MIC pair-only training cannot also change sampling or pair weights.")
        if (
            not math.isfinite(mic_ranking_maximum_um) or mic_ranking_maximum_um <= 0.0
            or not math.isfinite(mic_ranking_minimum_log_difference)
            or mic_ranking_minimum_log_difference <= 0.0
        ):
            raise ValueError("Low-MIC pair limits must be positive and finite.")
        normalization = mic_normalization
        if normalization is None:
            normalization = train_rows.attrs.get("normalization")
        if normalization is None:
            raise ValueError("Low-MIC pairs require existing train-only normalization.")
        means, scales = normalization
        train_rows = _mic_ranking_rows(
            train_rows, species_to_index=species_to_index, means=means, scales=scales,
        )
        validation_rows = _mic_ranking_rows(
            validation_rows, species_to_index=species_to_index, means=means, scales=scales,
        )
    pair_mode = "low_mic_length_matched" if matched_pairs else "all"
    pair_minimum_difference = (
        mic_ranking_minimum_log_difference if matched_pairs
        else ranking_minimum_difference
    )
    pair_activity_limit = math.log10(mic_ranking_maximum_um) if matched_pairs else None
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
        local_losses = []
        training_pair_count = 0
        batches_without_pairs = 0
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
            if matched_pairs:
                selected_rows = batch_rows.iloc[batch_indices]
                pair_counts = mic_pair_ranking_metrics(
                    selected_rows, selected_rows["Log10MIC_uM"].to_numpy(),
                    maximum_mic_um=mic_ranking_maximum_um,
                    minimum_log_difference=mic_ranking_minimum_log_difference,
                    length_tolerance=mic_pair_length_tolerance,
                )
                count = sum(
                    value["all_lengths"]["n_pairs"] for value in pair_counts.values()
                )
                training_pair_count += count
                batches_without_pairs += int(count == 0)
            pair_inputs = pair_targets = None
            if not local_pairs.empty:
                chosen = []
                names = sorted(species_to_index)
                for index, name in enumerate(names):
                    pool = local_pairs.loc[local_pairs.Species.eq(name)]
                    pair_count = mic_local_pair_batch_size // len(names) + int(index < mic_local_pair_batch_size % len(names))
                    chosen.append(pool.iloc[local_rng.integers(len(pool), size=pair_count)])
                sampled_pairs = pd.concat(chosen, ignore_index=True)
                pair_indices = np.concatenate([sampled_pairs.left_index, sampled_pairs.right_index]).astype(np.int32)
                pair_inputs, pair_targets, *_ = _model_batch(
                    train_rows, pair_indices, max_length=max_length, species_to_index=species_to_index)
            with tf.GradientTape() as tape:
                losses = _regression_with_consistency(
                    model,
                    inputs,
                    targets,
                    huber_delta=huber_delta,
                    ranking_weight=ranking_weight,
                    ranking_minimum_difference=pair_minimum_difference,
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
                    ranking_activity_max_raw=(
                        pair_activity_limit if matched_pairs
                        else (math.log10(20.) if activity_batches else None)
                    ),
                    ranking_lengths=inputs[1] if activity_batches or matched_pairs else None,
                    ranking_length_tolerance=mic_pair_length_tolerance,
                    ranking_pair_mode=pair_mode,
                )
                loss = losses[0]
                if pair_inputs is not None:
                    local_loss = _local_difference_loss(model(pair_inputs, training=True), pair_targets,
                                                        huber_delta=huber_delta)
                    loss += tf.cast(mic_local_difference_weight, loss.dtype) * local_loss
                    losses = (loss, *losses[1:])
                    local_losses.append(float(local_loss.numpy()))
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
            regression_validation_rows,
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
        if local_losses:
            record["local_difference_loss"] = float(np.mean(local_losses))
            record["training_local_pair_draws"] = len(batches) * mic_local_pair_batch_size
        if matched_pairs:
            record["training_low_mic_pairs"] = training_pair_count
            record["training_batches_without_low_mic_pairs"] = batches_without_pairs
            if training_pair_count == 0:
                raise RuntimeError("No eligible low-MIC training pairs occurred in this epoch.")
            standardized = _predict_standardized(
                model, validation_rows, max_length=max_length,
                batch_size=batch_size, species_to_index=species_to_index,
            )
            raw_predictions = (
                standardized * validation_rows["RankingScale"].to_numpy()
                + validation_rows["RankingMean"].to_numpy()
            )
            validation_pair_metrics = mic_pair_ranking_metrics(
                validation_rows, raw_predictions,
                maximum_mic_um=mic_ranking_maximum_um,
                minimum_log_difference=mic_ranking_minimum_log_difference,
                length_tolerance=mic_pair_length_tolerance,
            )
            for name, scopes in validation_pair_metrics.items():
                prefix = f"val_mic_species_{species_to_index[name]}"
                for scope, metrics in scopes.items():
                    record[f"{prefix}_{scope}_pair_count"] = metrics["n_pairs"]
                    if metrics["pair_accuracy"] is not None:
                        record[f"{prefix}_{scope}_pair_accuracy"] = metrics["pair_accuracy"]
                selected = validation_rows["Species"].eq(name).to_numpy()
                record[f"{prefix}_mae_log10_um"] = float(np.mean(np.abs(
                    raw_predictions[selected] - validation_rows.loc[selected, "Log10MIC_uM"].to_numpy()
                )))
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
) -> dict[str, pd.DataFrame]:
    """Prepare target-species splits with train-only normalization and weights."""

    model_species = tuple(species)
    if len(model_species) != len(set(model_species)):
        raise ValueError("MIC species must be unique.")
    manifest_roles = set(benchmark_manifest["Role"].astype(str))
    if manifest_roles == {"train", "validation", "test"}:
        splits = _official_mic_splits(
            rows,
            species=model_species,
            manifest=benchmark_manifest,
        )
    else:
        splits = _benchmark_aware_splits(
            rows,
            benchmark_manifest=benchmark_manifest,
            split_config=split_config,
            required_column="Species",
        )
    means, scales = per_species_statistics(splits["train"], model_species)
    species_to_index = {name: index for index, name in enumerate(model_species)}
    training_counts = splits["train"]["Species"].value_counts()
    unscaled_weights = {
        name: 1.0 / float(training_counts[name]) for name in model_species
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
        mic_reference_embeddings=(np.stack(mic_reference_embeddings) if mic_reference_embeddings
                                  else np.empty((0, 0, 0), dtype=np.float32)),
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
        "mic_ranking_pair_mode": str(config.get("mic_ranking_pair_mode", "all")),
        "mic_ranking_maximum_um": float(config.get("mic_ranking_maximum_um", 20.0)),
        "mic_ranking_minimum_log_difference": float(config.get("mic_ranking_minimum_log_difference", 0.15)),
    }


def _train_member(config: Mapping[str, object], base_dir: Path, kind: str, seed: int) -> None:
    """Train one HC50 ensemble member in a process restricted to one GPU."""

    if kind != "hc50":
        raise ValueError("Legacy MIC workers are retired; train MIC with ProtT5.")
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
    if model_config.get("pretrained_encoder_path"):
        raise ValueError("Custom masked-encoder pretraining is retired; use ProtT5 MIC training.")
    rows = load_hc50_rows(resolve_path(base_dir, data["hc50_csv"]), max_length=max_length)
    splits = _prepare_hc50_splits(
        rows, split_config=config["split"]["hc50"],
    )
    model = build_hc50_model(
        max_length=max_length,
        **model_config["hc50"],
    )
    species_to_index = None
    train_rows = splits["train"]
    if training.get("bootstrap_similarity_groups", True):
        train_rows = _bootstrap_similarity_groups(
            train_rows, seed=seed, required_column=None,
        )
    arguments = _training_arguments(training)
    arguments["seed"] = seed
    history = train_regressor(
        model, train_rows, splits["validation"], max_length=max_length,
        species_to_index=species_to_index,
        **arguments,
    )
    output = resolve_path(base_dir, training["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    model.save(output / f"{kind}_model_seed_{seed}.keras")
    _write_history(output / f"{kind}_training_log_seed_{seed}.csv", history)


def _run_member_jobs(
    config_path: str, config: Mapping[str, object], base_dir: Path,
    *, kinds: Sequence[str] = ("hc50",),
) -> None:
    """Schedule HC50 jobs, at most one per visible GPU; reap on failure."""

    if tuple(kinds) != ("hc50",):
        raise ValueError("Only HC50 member jobs are supported; train MIC with ProtT5.")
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
    for kind in kinds:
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


def _save_prott5_support(models, store, training_rows, training, previous_path, destination):
    from .predictors.property_model import _feature_extractor
    unique = sorted(set(training_rows.Sequence))
    rng = np.random.default_rng(int(training.get("support_seed", 131)))
    indices = rng.choice(len(unique), min(int(training.get("support_reference_count", 1024)), len(unique)), replace=False)
    references = [unique[i] for i in indices]
    reference_positions = {sequence: i for i, sequence in enumerate(references)}
    support, thresholds = [], []
    for model in models:
        extractor = _feature_extractor(model, "mic_output_norm")
        def features(seqs):
            blocks = []
            for start in range(0, len(seqs), 128):
                batch = seqs[start:start + 128]
                value = np.asarray(extractor([store.lookup(batch), np.asarray([len(s) for s in batch], np.int32)], training=False))
                blocks.append(value / np.maximum(np.linalg.norm(value, axis=1, keepdims=True), 1e-12))
            return np.concatenate(blocks)
        reference = features(references); distances = []
        for start in range(0, len(unique), 128):
            batch = unique[start:start + 128]; value = features(batch)
            d = np.maximum(2 - 2 * value @ reference.T, 0)
            for i, seq in enumerate(batch):
                if seq in reference_positions:
                    d[i, reference_positions[seq]] = np.inf
            nearest = np.partition(d, 4, axis=1)[:, :5]
            distances.extend(np.sqrt(nearest).mean(axis=1))
        support.append(reference)
        thresholds.append(max(float(np.quantile(distances, float(training.get("support_distance_quantile", .95)))), 1e-6))
    with np.load(previous_path, allow_pickle=False) as previous:
        np.savez_compressed(destination, mic_reference_embeddings=np.stack(support),
                            mic_distance_thresholds=np.asarray(thresholds, np.float32),
                            hc50_reference_embeddings=previous["hc50_reference_embeddings"],
                            hc50_distance_thresholds=previous["hc50_distance_thresholds"])
    return {"fit_split": "unique train sequences only", "support_k": 5,
            "reference_count": len(references), "distance_quantile": float(training.get("support_distance_quantile", .95))}


def _train_prott5_lora(config, base_dir: Path, baseline: Path, output: Path):
    """Adapt Q/V only, with frozen baseline heads and measured-label supervision."""
    from .config_io import file_digest, read_json, write_json
    from .predictors.prott5 import get_client, tensorflow_embeddings, prepare_embedding_store

    configure_visible_gpus(tf)
    baseline, output = baseline.resolve(), output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("LoRA requires a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    prior = read_json(baseline / "training_summary.json")
    metadata = read_json(baseline / "mic_metadata.json")
    if metadata.get("prott5", {}).get("lora"):
        raise ValueError("Start the short LoRA trial from the frozen baseline")
    data, training = config["data"], config["training"]
    species = tuple(metadata["species_order"]); mapping = {name: i for i, name in enumerate(species)}
    rows = load_mic_rows(resolve_path(base_dir, data["mic_csv"]), species, max_length=40)
    splits = _prepare_mic_splits(rows, species=species,
        benchmark_manifest=pd.read_csv(resolve_path(base_dir, data["split_manifest"])), split_config=config["split"]["mic"])
    means, scales = splits["train"].attrs["normalization"]
    if not np.array_equal(means, metadata["normalization"]["mean_by_species"]) or not np.array_equal(scales, metadata["normalization"]["std_by_species"]):
        raise ValueError("LoRA labels/normalization differ from the frozen baseline")
    splits = {role: _mic_ranking_rows(frame, species_to_index=mapping, means=means, scales=scales)
              for role, frame in splits.items()}
    settings = dict(metadata["prott5"])
    signature = {"rank": 8, "alpha": 16., "learning_rate": 1e-5, "epochs": 3, "batch_size": 16,
                 "seed": 91, "supervision": "measured MIC only; no external prediction labels",
                 "head_weights_frozen": True, "baseline": str(baseline),
                 "inputs": {path: file_digest(Path(path)) for path in prior["mic_models"]},
                 "data_sha256": file_digest(resolve_path(base_dir, data["mic_csv"])),
                 "split_sha256": file_digest(resolve_path(base_dir, data["split_manifest"])),
                 "source_sha256": file_digest(Path(__file__)),
                 "worker_sha256": file_digest(Path(__file__).parent / "predictors/prott5.py")}
    write_json(output / "input_signature.json", signature)
    set_global_determinism(signature["seed"], tf)
    # The encoder is on physical GPU 0; small TensorFlow heads use GPU 1.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    client = get_client(settings, visible[0].strip())
    info = client.request("train_lora", rank=8, alpha=16., learning_rate=1e-5)
    write_json(output / "lora_parameters.json", info)
    print(f"LoRA trainable parameters: {info['trainable_parameters']}; heads frozen", flush=True)
    with tf.device("/GPU:1" if len(visible) > 1 else "/GPU:0"):
        models = [keras.models.load_model(path, compile=False) for path in prior["mic_models"]]
        for model in models:
            model.trainable = False

        @tf.function(autograph=False, reduce_retracing=True)
        def train_step(p, lengths, strain, targets, weights, raw, mean, scale):
            with tf.GradientTape(watch_accessed_variables=False) as tape:
                tape.watch(p)
                embeddings = tensorflow_embeddings(client, p, lengths)
                losses = []
                for model in models:
                    total, *_ = _regression_with_consistency(model, [embeddings, lengths, strain], targets,
                        huber_delta=float(training["huber_delta"]), ranking_weight=float(training["ranking_weight"]),
                        ranking_minimum_difference=float(training["mic_ranking_minimum_log_difference"]),
                        ranking_group_ids=strain, sample_weights=weights, consistency_weight=0., consistency_epsilon=.05,
                        training=False, ranking_targets_raw=raw, ranking_means=mean, ranking_scales=scale,
                        ranking_activity_max_raw=math.log10(float(training["mic_ranking_maximum_um"])),
                        ranking_lengths=lengths, ranking_length_tolerance=int(training["mic_pair_length_tolerance"]),
                        ranking_pair_mode="low_mic_length_matched")
                    losses.append(total)
                loss = tf.reduce_mean(tf.stack(losses))
            grad = tape.gradient(loss, p)
            tf.debugging.assert_all_finite(grad, "Non-finite LoRA input gradient")
            return loss, tf.reduce_sum(tf.square(grad))

        def measured_validation(frame):
            predictions = []
            for start in range(0, len(frame), 64):
                batch = frame.iloc[start:start + 64]
                inputs, *_ = _model_batch(batch, np.arange(len(batch)), max_length=40, species_to_index=mapping)
                h = tensorflow_embeddings(client, inputs[0], inputs[1])
                values = np.stack([np.asarray(model([h, inputs[1], inputs[2]], training=False)).reshape(-1) for model in models])
                predictions.extend(values.mean(axis=0))
            predicted = np.asarray(predictions)
            residual = (predicted-frame.StandardizedTarget.to_numpy()).astype(np.float64)
            weights = frame.SampleWeight.to_numpy()
            delta = float(training["huber_delta"])
            huber = np.where(np.abs(residual) <= delta, .5*residual**2, delta*(np.abs(residual)-.5*delta))
            return float(np.average(huber, weights=weights))

        initial = measured_validation(splits["validation"])
        best_value, best_path = initial, output / "adapter_epoch_000.npz"
        client.request("save_lora", path=str(best_path))
        history = [{"epoch": 0, "val_huber_loss": initial, "train_loss": None}]
        rng = np.random.default_rng(signature["seed"])
        for epoch in range(1, 4):
            losses = []
            for indices in _batched_indices(len(splits["train"]), 16, rng=rng):
                batch = splits["train"].iloc[indices]
                inputs, targets, _, weights, raw, mean, scale = _model_batch(batch, np.arange(len(batch)), max_length=40, species_to_index=mapping)
                loss, gradient_norm = train_step(inputs[0], inputs[1], inputs[2], targets, weights, raw, mean, scale)
                if not math.isfinite(float(loss)) or not math.isfinite(float(gradient_norm)):
                    raise RuntimeError("Non-finite LoRA training step")
                client.request("lora_step")
                losses.append(float(loss))
            value = measured_validation(splits["validation"])
            path = output / f"adapter_epoch_{epoch:03d}.npz"
            client.request("save_lora", path=str(path))
            history.append({"epoch": epoch, "val_huber_loss": value, "train_loss": float(np.mean(losses))})
            if value < best_value:
                best_value, best_path = value, path
            write_json(output / "training_history.json", history)
            print(f"LoRA epoch={epoch}/3 train_loss={np.mean(losses):.6f} val_huber={value:.6f}", flush=True)
        write_json(output / "training_resources.json", client.request("stats"))
    client.close()
    settings["lora"] = {"rank": 8, "alpha": 16., "path": str(best_path), "sha256": file_digest(best_path)}
    cache_settings = {**settings, "microbatch": 64}
    store = prepare_embedding_store(output / "embeddings", sorted(set(rows.Sequence)), cache_settings)
    metrics = {}
    for role, frame in splits.items():
        frame.attrs["prott5_embeddings"] = store
        mean, std = _predict_standardized_ensemble(models, frame, max_length=40, batch_size=128, species_to_index=mapping)
        prediction = mean * frame.RankingScale.to_numpy() + frame.RankingMean.to_numpy()
        metrics[role] = {"overall": regression_metrics(frame.Log10MIC_uM.to_numpy(), prediction),
            "by_species": {name: regression_metrics(frame.loc[frame.Species.eq(name), "Log10MIC_uM"].to_numpy(),
                                    prediction[frame.Species.eq(name).to_numpy()]) for name in species},
            "scale": "log10(MIC_uM); lower is stronger"}
    support = _save_prott5_support(models, store, splits["train"], training, prior["support_artifact"], output / "property_support.npz")
    metadata.update(prott5=settings, metrics=metrics, support_region=support)
    metadata["training"]["lora"] = {**signature, "best_epoch": int(best_path.stem.rsplit("_", 1)[1]),
                                      "best_validation_huber": best_value, "trainable_parameters": info["trainable_parameters"]}
    write_json(output / "mic_metadata.json", metadata)
    summary = {**prior, "mic_metadata": str(output / "mic_metadata.json"),
               "support_artifact": str(output / "property_support.npz"), "prott5": settings}
    write_json(output / "training_summary.json", summary)
    generation = read_json(baseline / "generation_config.json")
    generation["predictor"].update(mic_metadata_path=summary["mic_metadata"], support_path=summary["support_artifact"])
    write_json(output / "generation_config.json", generation)
    print(json.dumps({"status": "complete", "best_epoch": metadata["training"]["lora"]["best_epoch"],
                      "test": metrics["test"]}), flush=True)


def _train_prott5_mic(config, base_dir: Path, source_experiment: Path, output: Path, *, finalize=False):
    """Frozen ProtT5 baseline; measured MIC labels, original splits and head ensemble."""
    from .config_io import file_digest, read_json, write_json
    from .predictors.prott5 import prepare_embedding_store, build_mic_head

    configure_visible_gpus(tf)
    output, source_experiment = output.resolve(), source_experiment.resolve()
    if (output / "training_summary.json").exists():
        raise ValueError("ProtT5 baseline is already complete; use a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    data, training = config["data"], config["training"]
    species = tuple(data.get("species", DEFAULT_SPECIES))
    mapping = {name: i for i, name in enumerate(species)}
    rows = load_mic_rows(resolve_path(base_dir, data["mic_csv"]), species, max_length=40)
    manifest = pd.read_csv(resolve_path(base_dir, data["split_manifest"]))
    splits = _prepare_mic_splits(rows, species=species, benchmark_manifest=manifest,
                                 split_config=config["split"]["mic"])
    means, scales = splits["train"].attrs["normalization"]
    splits = {role: _mic_ranking_rows(frame, species_to_index=mapping, means=means, scales=scales)
              for role, frame in splits.items()}
    old = read_json(source_experiment / "training/properties/training_summary.json")
    metadata = read_json(source_experiment / "training/properties/mic_metadata.json")
    python = Path(os.environ.get("CONDA_EXE", "/data/zzt/app/miniconda3/bin/conda")).resolve().parent.parent / "envs/mic_hc50/bin/python"
    settings = {"model_path": str(resolve_path(base_dir, "external/esampmic/prot_t5_xl_half_uniref50_enc")),
                "python_executable": str(python), "dtype": "float16", "microbatch": 64}
    signature = {"config": config, "source": str(source_experiment),
                 "data": file_digest(resolve_path(base_dir, data["mic_csv"])),
                 "split": file_digest(resolve_path(base_dir, data["split_manifest"])),
                 "source_hc50": {path: file_digest(Path(path)) for path in old["hc50_models"]},
                 "implementation": file_digest(Path(__file__)),
                 "prott5_implementation": file_digest(Path(__file__).parent / "predictors/prott5.py")}
    signature_path = output / "input_signature.json"
    if finalize:
        original = read_json(signature_path)
        retained = {k: v for k, v in signature.items() if not k.endswith("implementation")}
        prior = {k: v for k, v in original.items() if not k.endswith("implementation")}
        if retained != prior or any(not (output / f"mic_member_seed_{seed}.json").is_file()
                                    for seed in training["mic_ensemble_seeds"]):
            raise ValueError("Finalization requires unchanged data/config/source and all saved heads")
        write_json(output / "finalization_signature.json", signature)
    else:
        if signature_path.exists() and read_json(signature_path) != signature:
            raise ValueError("ProtT5 baseline inputs changed; use a new output directory")
        write_json(signature_path, signature)
    sequences = sorted(set(rows.Sequence))
    print(f"Preparing frozen ProtT5 features for {len(sequences)} unique sequences on two GPUs", flush=True)
    store = prepare_embedding_store(output / "embeddings", sequences, settings)
    for frame in splits.values():
        frame.attrs["prott5_embeddings"] = store
    arguments = _training_arguments(training)
    # Cached frozen features have no amino-acid probability axis. Retain the
    # measured-label regression/ranking loss; do not perturb protein features
    # using an unrelated amino-acid consistency operation.
    arguments.update(soft_input_consistency_weight=0., verbose=0)
    models, members, model_paths = [], [], []
    for seed in training["mic_ensemble_seeds"]:
        model_path = output / f"mic_model_seed_{seed}.keras"
        history_path = output / f"mic_training_log_seed_{seed}.csv"
        member_path = output / f"mic_member_seed_{seed}.json"
        if model_path.exists() and history_path.exists() and member_path.exists():
            member = read_json(member_path)
            if member["model_sha256"] != file_digest(model_path):
                raise ValueError("Saved ProtT5 head changed")
            model = keras.models.load_model(model_path, compile=False)
        else:
            if model_path.exists() or history_path.exists():
                raise ValueError("Incomplete ProtT5 head checkpoint; use a new output directory")
            set_global_determinism(int(seed), tf)
            model = build_mic_head(len(species), dense_units=int(config["model"]["mic"]["dense_units"]),
                                   dropout=float(config["model"]["mic"]["dropout"]))
            sampled = _bootstrap_similarity_groups(splits["train"], seed=int(seed), required_column="Species")
            sampled.attrs["prott5_embeddings"] = store
            print(f"Training frozen-ProtT5 MIC head seed={seed}", flush=True)
            history = train_regressor(model, sampled, splits["validation"], max_length=40,
                                       species_to_index=mapping, mic_normalization=(means, scales), seed=int(seed),
                                       **{k: v for k, v in arguments.items() if k != "seed"})
            if not all(math.isfinite(float(v)) for row in history for v in row.values()):
                raise RuntimeError("Non-finite ProtT5 training metrics")
            model.save(model_path)
            _write_history(history_path, history)
            member = {"seed": int(seed), "model_file": model_path.name, "epochs_completed": len(history),
                      "best_validation_loss": min(row["val_loss"] for row in history),
                      "model_sha256": file_digest(model_path)}
            write_json(member_path, member)
        print(f"Completed head seed={seed}: epochs={member['epochs_completed']} val_loss={member['best_validation_loss']:.6f}", flush=True)
        models.append(model); members.append(member); model_paths.append(str(model_path))
    metrics = {}
    for role, frame in splits.items():
        mean, std = _predict_standardized_ensemble(models, frame, max_length=40,
                                                    batch_size=128, species_to_index=mapping)
        prediction = mean * frame.RankingScale.to_numpy() + frame.RankingMean.to_numpy()
        metrics[role] = {"overall": regression_metrics(frame.Log10MIC_uM.to_numpy(), prediction),
            "by_species": {name: regression_metrics(frame.loc[frame.Species.eq(name), "Log10MIC_uM"].to_numpy(),
                                    prediction[frame.Species.eq(name).to_numpy()]) for name in species},
            "scale": "log10(MIC_uM); lower is stronger"}
    support = _save_prott5_support(models, store, splits["train"], training, old["support_artifact"], output / "property_support.npz")
    metadata.update(model_type="prott5_species_conditioned_head_ensemble", pretrained_encoder="ProtT5",
                    mic_initialization_mode="frozen_pretrained_prott5_random_heads", metrics=metrics)
    metadata["normalization"] = {"fit_split": "train only", "mean_by_species": means.tolist(),
                                  "std_by_species": scales.tolist()}
    metadata.pop("physicochemical_features", None)
    metadata["prott5"] = {**settings, "microbatch": 8,
                           "checkpoint_sha256": read_json(output / "embeddings/manifest.json")["checkpoint_sha256"]}
    metadata["training"] = {**metadata["training"], "members": members,
                             "soft_input_consistency_weight": 0., "encoder_trainable": False,
                             "loss": "Huber + existing low-MIC ranking; frozen cached ProtT5 features"}
    metadata["support_region"] = support
    write_json(output / "mic_metadata.json", metadata)
    summary = {**old, "mic_models": model_paths, "mic_metadata": str(output / "mic_metadata.json"),
               "support_artifact": str(output / "property_support.npz"), "mic_initialization_mode": metadata["mic_initialization_mode"],
               "prott5": metadata["prott5"], "source_experiment": str(source_experiment)}
    write_json(output / "training_summary.json", summary)
    generation = read_json(source_experiment / "intermediate/reproducibility/input_configs/iterative_generation.json")
    generation["project_root"] = str(base_dir)
    generation["vae"].update(encoder_path=str(source_experiment / "training/vae/encoder.keras"),
                              decoder_path=str(source_experiment / "training/vae/decoder.keras"))
    generation["predictor"]["objective_calibration"].update(
        mic_manifest_path=str(source_experiment / "training/properties/mic_split_manifest.csv"),
        hc50_manifest_path=str(source_experiment / "training/properties/hc50_split_manifest.csv"))
    generation["predictor"].update(mic_model_paths=model_paths, mic_metadata_path=summary["mic_metadata"],
                                   hc50_model_paths=old["hc50_models"], hc50_metadata_path=old["hc50_metadata"],
                                   support_path=summary["support_artifact"])
    write_json(output / "generation_config.json", generation)
    print(json.dumps({"status": "complete", "test": metrics["test"], "output": str(output)}), flush=True)


def main() -> None:
    args = parse_args()
    config, base_dir = load_config(args.config)
    if (getattr(args, "prott5_mic", False) or getattr(args, "prott5_lora_from", None)) and config["data"].get("mode", "measured") != "measured":
        raise ValueError("Only measured-label property training is supported.")
    if getattr(args, "prott5_lora_from", None) is not None:
        if args.output_dir is None or args.prott5_mic or args.member is not None:
            raise ValueError("--prott5-lora-from requires --output-dir without --prott5-mic or --member")
        _train_prott5_lora(config, base_dir, args.prott5_lora_from, args.output_dir)
        return
    if getattr(args, "prott5_mic", False):
        if args.source_experiment is None or args.output_dir is None or args.member is not None:
            raise ValueError("--prott5-mic requires --source-experiment and --output-dir, without --member.")
        _train_prott5_mic(config, base_dir, args.source_experiment, args.output_dir,
                          finalize=getattr(args, "prott5_finalize", False))
        return
    if args.member is not None:
        if args.member_seed is None:
            raise ValueError("--member requires --member-seed.")
        _train_member(config, base_dir, args.member, args.member_seed)
        return
    if config["data"].get("mode", "measured") != "measured":
        raise ValueError("Only measured-label property training is supported.")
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
    if model_config.get("pretrained_encoder_path"):
        raise ValueError("Custom masked-encoder pretraining is retired; use ProtT5 MIC training.")
    if max_length != 40 or auxiliary_species or set(species) != set(DEFAULT_SPECIES):
        raise ValueError("Current ProtT5 MIC training requires max_length=40 and the three target species only.")
    if model_config.get("mic_initial_model_paths") or model_config.get("mic_pretraining") is not None:
        raise ValueError("Current MIC training uses pretrained ProtT5; legacy MIC initialization is unsupported.")
    mic_seeds = tuple(int(value) for value in training_config["mic_ensemble_seeds"])
    if not mic_seeds or len(set(mic_seeds)) != len(mic_seeds):
        raise ValueError("mic_ensemble_seeds must contain unique integer seeds.")
    output_dir = resolve_path(base_dir, training_config["output_dir"])
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Predictor training requires a fresh output directory; use --predictor-run to reuse weights.")
    source_experiment = output_dir.parent.parent
    snapshot = source_experiment / "intermediate/reproducibility/input_configs/iterative_generation.json"
    if not snapshot.is_file():
        raise FileNotFoundError("Prepare experiment configs with run.sh or run_stage.sh before training predictors.")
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
    mic_excluded_over_max_length = int(mic_rows.attrs.get("excluded_over_max_length", 0))
    mic_splits = _prepare_mic_splits(mic_rows, species=species, benchmark_manifest=benchmark_manifest,
                                    split_config=split_config["mic"])
    mic_means, mic_scales = mic_splits["train"].attrs["normalization"]
    output_dir.mkdir(parents=True, exist_ok=True)
    mic_manifest = _concat_without_attrs(tuple(mic_splits.values()))
    mic_manifest.to_csv(output_dir / "mic_split_manifest.csv", index=False)
    mic_rows.to_csv(output_dir / "normalized_mic.csv", index=False)
    mic_grouping = dict(
        mic_splits["train"].attrs.get("similarity_grouping", {})
    )
    mic_benchmark = dict(mic_splits["train"].attrs.get("benchmark", {}))
    mic_metadata = {
        "data_mode": "measured", "target_kind": "measured_label",
        "target_provenance": "measured MIC labels; no external prediction labels",
        "model_type": "prott5_species_conditioned_head_ensemble", "pretrained_encoder": "ProtT5",
        "mic_initialization_mode": "frozen_pretrained_prott5_random_heads",
        "target": "log10(MIC_uM)", "target_conversion": "log10 of explicit MIC in micromolar",
        "target_direction": "lower is stronger", "species_order": list(species),
        "objective_species": list(objective_species), "max_length": max_length,
        "normalization": {"fit_split": "train only", "mean_by_species": mic_means.tolist(),
                          "std_by_species": mic_scales.tolist()},
        "broad_spectrum_aggregation": {"mean_weight": mean_weight, "weakest_weight": weakest_weight,
            "formula": "mean_weight * mean(log10 MIC_uM) + weakest_weight * max(log10 MIC_uM)"},
        "data": {"source_csv": str(resolve_path(base_dir, data_config["mic_csv"])),
                 "rows": len(mic_rows), "excluded_over_max_length": mic_excluded_over_max_length,
                 "rows_by_species": {name: int(mic_rows.Species.eq(name).sum()) for name in species},
                 "mic_um_range": [float(mic_rows.MIC_uM.min()), float(mic_rows.MIC_uM.max())]},
        "split": {"method": "esAMPMIC official species splits with grouped training/validation isolation",
                  "manifest": str(benchmark_manifest_path), **_similarity_config(split_config["mic"]),
                  **mic_grouping, **mic_benchmark,
                  "rows": {name: len(frame) for name, frame in mic_splits.items()}},
        "training": {"epochs_requested": int(training_config["epochs"]), "ensemble_size": len(mic_seeds),
                     "member_seeds": list(mic_seeds), "members": [],
                     "ranking_weight": float(training_config["ranking_weight"]),
                     "ranking_pairs": {"mode": training_config.get("mic_ranking_pair_mode", "all"),
                         "maximum_mic_um": training_config.get("mic_ranking_maximum_um", 20.),
                         "minimum_log_difference": training_config.get("mic_ranking_minimum_log_difference", .15),
                         "length_tolerance": training_config.get("mic_pair_length_tolerance", 3)}},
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
    _run_member_jobs(args.config, config, base_dir, kinds=("hc50",))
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
        "pretrained_encoder": None,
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
                    "model_sha256": file_digest(model_path),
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
        mic_models=(),  # HC50 support is ready before ProtT5 heads are trained.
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
        "status": "hc50_ready",
        "source_experiment": str(source_experiment),
        "mic_models": [],
        "mic_metadata": str(output_dir / "mic_metadata.json"),
        "hc50_models": [str(path) for path in hc50_model_paths],
        "hc50_metadata": str(output_dir / "hc50_metadata.json"),
        "support_artifact": str(support_path),
        "mic_initialization_mode": "frozen_pretrained_prott5_random_heads",
        "cnn_audit_enabled": False,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    _write_json(output_dir / "training_summary.json", summary)
    print(f"Saved {len(hc50_model_paths)} HC50 predictors to {output_dir}", flush=True)
    baseline = output_dir / "prott5_baseline"
    adapted = output_dir / "prott5_lora"
    _train_prott5_mic(config, base_dir, source_experiment, baseline)
    _train_prott5_lora(config, base_dir, baseline, adapted)
    # Publish a single reusable predictor directory only after both stages finish.
    final = read_json(adapted / "training_summary.json")
    write_json(output_dir / "mic_metadata.json", read_json(adapted / "mic_metadata.json"))
    import shutil
    shutil.copy2(adapted / "property_support.npz", support_path)
    final.update(status="complete", source_experiment=str(source_experiment),
                 mic_metadata=str(output_dir / "mic_metadata.json"), support_artifact=str(support_path),
                 predictor_architecture="ProtT5+LoRA MIC and Transformer HC50",
                 predictor_training_config=str(Path(args.config).resolve()))
    final.pop("reused_from", None)
    write_json(output_dir / "training_summary.json", final)
    generation = read_json(adapted / "generation_config.json")
    generation["predictor"].update(mic_model_paths=final["mic_models"],
        hc50_model_paths=final["hc50_models"], mic_metadata_path=final["mic_metadata"],
        hc50_metadata_path=final["hc50_metadata"], support_path=final["support_artifact"],
        prott5_dtype="float32", prott5_microbatch=32, prott5_matmul_precision="highest")
    write_json(snapshot, generation)
    write_json(output_dir / "generation_config.json", generation)
    write_json(output_dir / "property_support_metadata.json", {
        "mic": read_json(output_dir / "mic_metadata.json")["support_region"],
        "hc50": hc50_metadata["support_region"],
    })
    print(f"Completed current predictors; reuse with --predictor-run {output_dir}", flush=True)


if __name__ == "__main__":
    main()


__all__ = ["train_regressor"]
