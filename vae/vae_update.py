from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from ..reproducibility import set_global_determinism
from ..sequence.fasta_utils import (
    encode_sequences,
    is_standard_sequence,
    normalize_sequence,
)
from ..sequence.peptide_features import low_complexity_penalty
from .decoder_utils import sample_decoder
from .property_surrogate import (
    PropertyDataset,
    PropertySurrogateConfig,
    evaluate_property_surrogate,
    prepare_surrogate_training_data,
    save_property_surrogate,
    train_property_surrogate,
)


@dataclass(frozen=True)
class EliteSelectionConfig:
    """Define the single, deliberately broad Pareto elite set."""

    min_pareto_size: int = 12
    min_elite_size: int = 12
    min_elite_fraction: float = 0.30
    min_broad_mic_score: float = 0.0
    min_hc50_um: float = 100.0
    min_p_soluble: float = 0.50
    near_mic_margin: float = 0.25
    near_log10_hc50_margin: float = 0.30
    near_solubility_margin: float = 0.10
    min_unique_fraction: float = 0.80
    min_median_edit_distance: float = 0.20
    min_cluster_fraction: float = 0.25
    cluster_identity_threshold: float = 0.80
    min_hypervolume_improvement: float = 0.0
    max_low_complexity_fraction: float = 0.10
    max_out_of_domain_fraction: float = 0.0

    def __post_init__(self) -> None:
        if self.min_pareto_size < 1 or self.min_elite_size < 1:
            raise ValueError("Pareto and elite set sizes must be positive.")
        for name in (
            "min_elite_fraction",
            "min_p_soluble",
            "near_solubility_margin",
            "min_unique_fraction",
            "min_median_edit_distance",
            "min_cluster_fraction",
            "cluster_identity_threshold",
            "max_low_complexity_fraction",
            "max_out_of_domain_fraction",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1].")
        for name in ("near_mic_margin", "near_log10_hc50_margin"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if not math.isfinite(self.min_hypervolume_improvement):
            raise ValueError("min_hypervolume_improvement must be finite.")
        if not math.isfinite(self.min_broad_mic_score):
            raise ValueError("min_broad_mic_score must be finite.")
        if not math.isfinite(self.min_hc50_um) or self.min_hc50_um <= 0.0:
            raise ValueError("min_hc50_um must be positive and finite.")


@dataclass(frozen=True)
class ModelComparisonConfig:
    """Criteria for replacing the active VAE with a fine-tuned candidate."""

    sample_count: int = 256
    seed: int = 29
    min_target_quality_fraction_gain: float = 0.01
    max_target_quality_fraction_drop: float = 0.02
    min_relative_hypervolume_gain: float = 0.01
    max_relative_hypervolume_drop: float = 0.05
    max_median_edit_distance_drop: float = 0.05
    max_cluster_fraction_drop: float = 0.05
    max_novelty_drop: float = 0.05

    def __post_init__(self) -> None:
        if self.sample_count < 1:
            raise ValueError("sample_count must be positive.")
        for name in (
            "min_target_quality_fraction_gain",
            "min_relative_hypervolume_gain",
        ):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite.")
        for name in (
            "max_target_quality_fraction_drop",
            "max_relative_hypervolume_drop",
            "max_median_edit_distance_drop",
            "max_cluster_fraction_drop",
            "max_novelty_drop",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")


@dataclass(frozen=True)
class VAEUpdateConfig:
    """Small property-aware update applied to the current VAE checkpoint."""

    max_length: int = 60
    beta: float = 0.05
    property_loss_weight: float = 0.20
    learning_rate: float = 3e-5
    epochs: int = 3
    batch_size: int = 128
    elite_fraction: float = 0.40
    min_training_size: int = 1024
    validation_fraction: float = 0.10
    seed: int = 23
    gradient_clip_norm: float = 1.0
    temperature: float = 0.85
    diagnostic_samples: int = 256
    max_reconstruction_degradation: float = 0.05
    max_unique_fraction_degradation: float = 0.05
    max_low_complexity_increase: float = 0.05
    max_median_edit_distance_degradation: float = 0.05
    max_cluster_fraction_degradation: float = 0.05
    min_kl_per_dimension: float = 1e-4
    max_relative_kl_drop: float = 0.60
    show_progress: bool = False

    def __post_init__(self) -> None:
        if self.max_length < 1:
            raise ValueError("max_length must be positive.")
        for name in ("beta", "property_loss_weight"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive and finite.")
        for name in ("epochs", "batch_size", "min_training_size", "diagnostic_samples"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive.")
        if not 0.0 < self.elite_fraction < 1.0:
            raise ValueError("elite_fraction must be strictly between 0 and 1.")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be strictly between 0 and 1.")
        if not math.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0.0:
            raise ValueError("gradient_clip_norm must be positive and finite.")
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError("temperature must be positive and finite.")
        for name in (
            "max_reconstruction_degradation",
            "max_unique_fraction_degradation",
            "max_low_complexity_increase",
            "max_median_edit_distance_degradation",
            "max_cluster_fraction_degradation",
            "min_kl_per_dimension",
            "max_relative_kl_drop",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")


@dataclass(frozen=True)
class EliteSelectionDecision:
    accepted: bool
    reasons: tuple[str, ...]
    metrics: dict[str, object]
    elite_indices: tuple[int, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ModelComparisonDecision:
    accepted: bool
    reasons: tuple[str, ...]
    metrics: dict[str, object]


@dataclass(frozen=True)
class VAEUpdateResult:
    accepted: bool
    encoder_path: str
    decoder_path: str
    surrogate_path: str
    surrogate_metadata_path: str
    output_dir: str
    metrics: dict[str, object]
    reasons: tuple[str, ...] = field(default_factory=tuple)


def _normalized_edit_distance(left: str, right: str) -> float:
    """Levenshtein distance divided by the longer sequence length."""

    if left == right:
        return 0.0
    if not left or not right:
        return 1.0
    if len(left) > len(right):
        left, right = right, left
    previous = list(range(len(left) + 1))
    for row, char_right in enumerate(right, start=1):
        current = [row]
        for column, char_left in enumerate(left, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (char_left != char_right),
                )
            )
        previous = current
    return previous[-1] / max(len(left), len(right))


def _cluster_sequences(
    sequences: Sequence[str],
    identity_threshold: float,
) -> list[list[str]]:
    clusters: list[list[str]] = []
    for sequence in dict.fromkeys(sequences):
        for cluster in clusters:
            identity = 1.0 - _normalized_edit_distance(sequence, cluster[0])
            if identity >= identity_threshold:
                cluster.append(sequence)
                break
        else:
            clusters.append([sequence])
    return clusters


def _diversity_metrics(
    sequences: Sequence[str],
    identity_threshold: float,
) -> tuple[float, int]:
    unique = list(dict.fromkeys(sequences))
    if len(unique) < 2:
        return 0.0, len(unique)
    distances = [
        _normalized_edit_distance(unique[left], unique[right])
        for left in range(len(unique))
        for right in range(left + 1, len(unique))
    ]
    return float(np.median(distances)), len(
        _cluster_sequences(unique, identity_threshold)
    )


def sequence_set_metrics(
    sequences: Sequence[str],
    *,
    identity_threshold: float = 0.80,
    known_sequences: Sequence[str] = (),
) -> dict[str, float | int]:
    """Measure uniqueness, spread, clusters, and distance from known elites."""

    unique = list(dict.fromkeys(sequences))
    median_distance, cluster_count = _diversity_metrics(
        unique,
        identity_threshold,
    )
    novelty = 1.0
    known = list(dict.fromkeys(known_sequences))
    if unique and known:
        novelty = float(
            np.median(
                [
                    min(_normalized_edit_distance(sequence, prior) for prior in known)
                    for sequence in unique
                ]
            )
        )
    return {
        "sequence_count": len(sequences),
        "unique_count": len(unique),
        "unique_fraction": len(unique) / max(len(sequences), 1),
        "median_pairwise_edit_distance": median_distance,
        "cluster_count": cluster_count,
        "cluster_fraction": cluster_count / max(len(unique), 1),
        "median_novelty_from_elites": novelty,
    }


def _validated_objectives(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape [N, 3].")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains a non-finite value.")
    return array


def _validated_feasible_mask(
    feasible: Sequence[bool] | np.ndarray,
    count: int,
    name: str,
) -> np.ndarray:
    mask = np.asarray(feasible, dtype=bool)
    if mask.shape != (count,):
        raise ValueError(f"{name} must have shape [N] matching its objectives.")
    return mask


def elite_quality_mask(
    objectives: np.ndarray,
    config: EliteSelectionConfig | None = None,
) -> np.ndarray:
    """Return the one broad property criterion used throughout the project.

    A sequence is included when all three thresholds pass, or when two pass and
    the third remains within its explicitly configured near-threshold margin.
    Objectives follow ``[-MIC, -log10(HC50), 1-P(soluble)]``.
    """

    config = config or EliteSelectionConfig()
    values = _validated_objectives(objectives, "objectives")
    properties = np.column_stack(
        (-values[:, 0], -values[:, 1], 1.0 - values[:, 2])
    )
    thresholds = np.asarray(
        [
            config.min_broad_mic_score,
            math.log10(config.min_hc50_um),
            config.min_p_soluble,
        ],
        dtype=np.float64,
    )
    margins = np.asarray(
        [
            config.near_mic_margin,
            config.near_log10_hc50_margin,
            config.near_solubility_margin,
        ],
        dtype=np.float64,
    )
    passed = properties >= thresholds
    near = properties >= (thresholds - margins)
    return (np.sum(passed, axis=1) == 3) | (
        (np.sum(passed, axis=1) == 2) & np.all(near, axis=1)
    )


def summarize_proposal_quality(
    objectives: np.ndarray,
    feasible: Sequence[bool] | np.ndarray,
    config: EliteSelectionConfig | None = None,
) -> dict[str, float | int]:
    """Summarize raw VAE proposals using the same broad elite criterion."""

    values = _validated_objectives(objectives, "objectives")
    feasible_mask = _validated_feasible_mask(feasible, len(values), "feasible")
    target_quality = feasible_mask & elite_quality_mask(values, config)
    proposal_count = len(values)
    return {
        "proposal_count": proposal_count,
        "feasible_count": int(np.count_nonzero(feasible_mask)),
        "target_quality_count": int(np.count_nonzero(target_quality)),
        "target_quality_fraction": (
            float(np.count_nonzero(target_quality) / proposal_count)
            if proposal_count
            else 0.0
        ),
    }


def _joint_hypervolumes(
    old_objectives: np.ndarray,
    old_feasible: np.ndarray,
    new_objectives: np.ndarray,
    new_feasible: np.ndarray,
) -> tuple[float, float]:
    old_values = old_objectives[old_feasible]
    new_values = new_objectives[new_feasible]
    if not len(old_values) and not len(new_values):
        return 0.0, 0.0
    try:
        from pymoo.indicators.hv import HV
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError("pymoo is required for model comparison.") from exc
    available = [values for values in (old_values, new_values) if len(values)]
    combined = np.concatenate(available, axis=0)
    low = combined.min(axis=0)
    span = np.where(combined.max(axis=0) - low > 1e-12, combined.max(axis=0) - low, 1.0)
    reference = ((combined - low) / span).max(axis=0) + 0.10
    indicator = HV(ref_point=reference)

    def hypervolume(values: np.ndarray) -> float:
        return 0.0 if not len(values) else float(indicator((values - low) / span))

    return hypervolume(old_values), hypervolume(new_values)


def _relative_gain(old_value: float, new_value: float) -> float:
    if old_value > 1e-12:
        return float((new_value - old_value) / old_value)
    return 1.0 if new_value > 1e-12 else 0.0


def compare_vae_models(
    old_objectives: np.ndarray,
    old_feasible: Sequence[bool] | np.ndarray,
    new_objectives: np.ndarray,
    new_feasible: Sequence[bool] | np.ndarray,
    *,
    old_sequences: Sequence[str] = (),
    new_sequences: Sequence[str] = (),
    known_elites: Sequence[str] = (),
    config: ModelComparisonConfig | None = None,
    elite_config: EliteSelectionConfig | None = None,
) -> ModelComparisonDecision:
    """Compare old and candidate VAE samples using frozen official predictors."""

    config = config or ModelComparisonConfig()
    elite_config = elite_config or EliteSelectionConfig()
    old_values = _validated_objectives(old_objectives, "old_objectives")
    new_values = _validated_objectives(new_objectives, "new_objectives")
    old_feasible_mask = _validated_feasible_mask(old_feasible, len(old_values), "old_feasible")
    new_feasible_mask = _validated_feasible_mask(new_feasible, len(new_values), "new_feasible")
    old_summary = summarize_proposal_quality(old_values, old_feasible_mask, elite_config)
    new_summary = summarize_proposal_quality(new_values, new_feasible_mask, elite_config)
    old_hv, new_hv = _joint_hypervolumes(
        old_values,
        old_feasible_mask,
        new_values,
        new_feasible_mask,
    )
    target_quality_fraction_gain = float(
        new_summary["target_quality_fraction"]
        - old_summary["target_quality_fraction"]
    )
    hypervolume_gain = _relative_gain(old_hv, new_hv)
    reasons: list[str] = []
    if target_quality_fraction_gain < -config.max_target_quality_fraction_drop:
        reasons.append("target_quality_fraction_drop_exceeds_limit")
    if hypervolume_gain < -config.max_relative_hypervolume_drop:
        reasons.append("relative_hypervolume_drop_exceeds_limit")
    if not (
        target_quality_fraction_gain >= config.min_target_quality_fraction_gain
        or hypervolume_gain >= config.min_relative_hypervolume_gain
    ):
        reasons.append("no_required_property_quality_gain")
    metrics: dict[str, object] = {
        "old_proposal_count": old_summary["proposal_count"],
        "new_proposal_count": new_summary["proposal_count"],
        "old_target_quality_count": old_summary["target_quality_count"],
        "new_target_quality_count": new_summary["target_quality_count"],
        "old_target_quality_fraction": old_summary["target_quality_fraction"],
        "new_target_quality_fraction": new_summary["target_quality_fraction"],
        "target_quality_fraction_gain": target_quality_fraction_gain,
        "old_hypervolume": old_hv,
        "new_hypervolume": new_hv,
        "relative_hypervolume_gain": hypervolume_gain,
    }
    if old_sequences or new_sequences:
        if len(old_sequences) != len(old_values) or len(new_sequences) != len(new_values):
            raise ValueError("Sample sequences must align with model comparison objectives.")
        old_diversity = sequence_set_metrics(old_sequences, known_sequences=known_elites)
        new_diversity = sequence_set_metrics(new_sequences, known_sequences=known_elites)
        for key, value in old_diversity.items():
            metrics[f"old_{key}"] = value
        for key, value in new_diversity.items():
            metrics[f"new_{key}"] = value
        if float(new_diversity["median_pairwise_edit_distance"]) < (
            float(old_diversity["median_pairwise_edit_distance"])
            - config.max_median_edit_distance_drop
        ):
            reasons.append("median_edit_distance_degraded")
        if float(new_diversity["cluster_fraction"]) < (
            float(old_diversity["cluster_fraction"])
            - config.max_cluster_fraction_drop
        ):
            reasons.append("cluster_fraction_degraded")
        if float(new_diversity["median_novelty_from_elites"]) < (
            float(old_diversity["median_novelty_from_elites"])
            - config.max_novelty_drop
        ):
            reasons.append("novelty_from_elites_degraded")
    return ModelComparisonDecision(not reasons, tuple(reasons), metrics)


def _relative_hypervolume_improvement(
    initial_objectives: np.ndarray,
    final_objectives: np.ndarray,
) -> tuple[float, float, float]:
    initial = _validated_objectives(initial_objectives, "initial_objectives")
    final = _validated_objectives(final_objectives, "final_objectives")
    if not len(initial) or not len(final):
        return 0.0, 0.0, -1.0
    initial_hv, final_hv = _joint_hypervolumes(
        initial,
        np.ones(len(initial), dtype=bool),
        final,
        np.ones(len(final), dtype=bool),
    )
    return initial_hv, final_hv, _relative_gain(initial_hv, final_hv)


def select_elite_sequences(
    initial_objectives: np.ndarray,
    pareto_objectives: np.ndarray,
    pareto_sequences: Sequence[str],
    *,
    in_domain: Sequence[bool] | None = None,
    config: EliteSelectionConfig | None = None,
) -> EliteSelectionDecision:
    """Select the one broad Pareto elite set and decide whether it is usable."""

    config = config or EliteSelectionConfig()
    normalized = [normalize_sequence(sequence) for sequence in pareto_sequences]
    objective_values = _validated_objectives(pareto_objectives, "pareto_objectives")
    if len(objective_values) != len(normalized):
        raise ValueError("pareto_objectives and pareto_sequences must align.")
    elite_mask = elite_quality_mask(objective_values, config)
    out_of_domain_fraction = 0.0
    if in_domain is not None:
        domain_mask = np.asarray(in_domain, dtype=bool)
        if domain_mask.shape != (len(normalized),):
            raise ValueError("in_domain must have one value per Pareto sequence.")
        candidate_mask = elite_mask.copy()
        out_of_domain_fraction = (
            float(np.mean(~domain_mask[candidate_mask])) if np.any(candidate_mask) else 1.0
        )
        elite_mask &= domain_mask
    elite_indices = tuple(int(index) for index in np.flatnonzero(elite_mask))
    elites = [normalized[index] for index in elite_indices]
    elite_objectives = objective_values[elite_mask]
    unique = list(dict.fromkeys(elites))
    diversity = sequence_set_metrics(
        unique,
        identity_threshold=config.cluster_identity_threshold,
    )
    low_complexity_fraction = (
        float(np.mean([low_complexity_penalty(sequence) > 0.65 for sequence in unique]))
        if unique
        else 1.0
    )
    initial_hv, final_hv, hv_improvement = _relative_hypervolume_improvement(
        initial_objectives,
        elite_objectives,
    )
    elite_fraction = len(elites) / max(len(normalized), 1)
    metrics: dict[str, object] = {
        "pareto_size": len(normalized),
        "elite_size": len(elites),
        "elite_fraction": elite_fraction,
        "strict_thresholds": {
            "min_broad_mic_score": config.min_broad_mic_score,
            "min_hc50_um": config.min_hc50_um,
            "min_p_soluble": config.min_p_soluble,
        },
        "near_threshold_margins": {
            "broad_mic_score": config.near_mic_margin,
            "log10_hc50": config.near_log10_hc50_margin,
            "p_soluble": config.near_solubility_margin,
        },
        "unique_sequences": diversity["unique_count"],
        "unique_fraction": diversity["unique_fraction"],
        "median_pairwise_edit_distance": diversity["median_pairwise_edit_distance"],
        "cluster_count": diversity["cluster_count"],
        "cluster_fraction": diversity["cluster_fraction"],
        "low_complexity_fraction": low_complexity_fraction,
        "out_of_domain_fraction": out_of_domain_fraction,
        "initial_hypervolume": initial_hv,
        "elite_hypervolume": final_hv,
        "relative_hypervolume_improvement": hv_improvement,
    }
    reasons: list[str] = []
    if len(normalized) < config.min_pareto_size:
        reasons.append("pareto_set_too_small")
    if len(elites) < config.min_elite_size:
        reasons.append("elite_set_too_small")
    if elite_fraction < config.min_elite_fraction:
        reasons.append("elite_fraction_below_threshold")
    if float(diversity["unique_fraction"]) < config.min_unique_fraction:
        reasons.append("unique_fraction_below_threshold")
    if float(diversity["median_pairwise_edit_distance"]) < config.min_median_edit_distance:
        reasons.append("sequence_distance_below_threshold")
    if float(diversity["cluster_fraction"]) < config.min_cluster_fraction:
        reasons.append("cluster_fraction_below_threshold")
    if low_complexity_fraction > config.max_low_complexity_fraction:
        reasons.append("low_complexity_fraction_above_threshold")
    if out_of_domain_fraction > config.max_out_of_domain_fraction:
        reasons.append("predictor_out_of_domain_fraction_above_threshold")
    if hv_improvement < config.min_hypervolume_improvement:
        reasons.append("hypervolume_improvement_below_threshold")
    if any(not is_standard_sequence(sequence) for sequence in elites):
        reasons.append("noncanonical_sequence")
    return EliteSelectionDecision(
        not reasons,
        tuple(reasons),
        metrics,
        elite_indices=elite_indices,
    )


def sample_uniref_replay(
    csv_path: str | Path,
    count: int,
    *,
    sequence_column: str = "sequence",
    max_length: int = 60,
    seed: int = 23,
) -> list[str]:
    """Reservoir-sample valid UniRef crops without loading the full CSV."""

    if count <= 0:
        return []
    rng = np.random.default_rng(seed)
    reservoir: list[str] = []
    eligible = 0
    with Path(csv_path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if sequence_column not in (reader.fieldnames or []):
            raise ValueError(f"Column {sequence_column!r} was not found in {csv_path}.")
        for row in reader:
            sequence = normalize_sequence(row[sequence_column])
            if not is_standard_sequence(sequence) or len(sequence) > max_length:
                continue
            eligible += 1
            if len(reservoir) < count:
                reservoir.append(sequence)
            else:
                index = int(rng.integers(0, eligible))
                if index < count:
                    reservoir[index] = sequence
    if len(reservoir) < count:
        raise RuntimeError(
            f"Only {len(reservoir)} eligible UniRef sequences were available; "
            f"{count} were requested."
        )
    return reservoir


def _reconstruction_loss(encoder, decoder, tokens: np.ndarray) -> float:
    z_mean, _, _ = encoder.predict(tokens, verbose=0)
    logits = np.asarray(decoder.predict(z_mean, verbose=0), dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probabilities = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    rows = np.arange(tokens.shape[0])[:, None]
    columns = np.arange(tokens.shape[1])[None, :]
    selected = -log_probabilities[rows, columns, tokens]
    mask = tokens != 0
    return float(selected[mask].mean())


def _mean_kl(encoder, tokens: np.ndarray) -> float:
    z_mean, z_log_var, _ = encoder.predict(tokens, verbose=0)
    values = -0.5 * np.sum(
        1.0 + z_log_var - np.square(z_mean) - np.exp(z_log_var),
        axis=1,
    )
    return float(np.mean(values))


def _generation_metrics(
    decoder,
    *,
    latent_dim: int,
    lengths: np.ndarray,
    sample_count: int,
    temperature: float,
    seed: int,
    elites: Sequence[str],
) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(sample_count, latent_dim)).astype(np.float32)
    sampled_lengths = rng.choice(lengths, size=sample_count, replace=True)
    sequences = sample_decoder(
        decoder,
        z,
        sampled_lengths,
        temperature=temperature,
        seed=seed,
    )
    metrics = sequence_set_metrics(sequences, known_sequences=elites)
    metrics.update(
        {
            "low_complexity_fraction": float(
                np.mean([low_complexity_penalty(sequence) > 0.65 for sequence in sequences])
            ),
            "mean_length": float(np.mean([len(sequence) for sequence in sequences])),
        }
    )
    return metrics


def _balanced_elite_sample(
    elites: Sequence[str],
    count: int,
    rng: np.random.Generator,
) -> list[str]:
    clusters = _cluster_sequences(elites, identity_threshold=0.80)
    sampled: list[str] = []
    for _ in range(count):
        cluster = clusters[int(rng.integers(0, len(clusters)))]
        sampled.append(cluster[int(rng.integers(0, len(cluster)))])
    return sampled


def _joint_property_aware_update(
    encoder,
    decoder,
    surrogate,
    reconstruction_tokens: np.ndarray,
    property_tokens: np.ndarray,
    property_targets: np.ndarray,
    *,
    config: VAEUpdateConfig,
) -> list[dict[str, float | int]]:
    import tensorflow as tf
    from tensorflow import keras

    from .seq_vae import kl_divergence, masked_sparse_ce

    optimizer = keras.optimizers.Adam(config.learning_rate)
    rng = np.random.default_rng(config.seed)
    variables = [
        *encoder.trainable_weights,
        *decoder.trainable_weights,
        *surrogate.trainable_weights,
    ]
    epochs = range(config.epochs)
    if config.show_progress:
        try:
            from tqdm.auto import tqdm
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise ModuleNotFoundError("tqdm is required for update progress.") from exc
        epochs = tqdm(epochs, desc="Property-aware VAE update", unit="epoch", leave=False)
    history: list[dict[str, float | int]] = []
    for epoch in epochs:
        order = rng.permutation(len(reconstruction_tokens))
        losses: list[tuple[float, float, float, float, float, float, float]] = []
        for start in range(0, len(order), config.batch_size):
            batch_indices = order[start : start + config.batch_size]
            reconstruction_batch = tf.convert_to_tensor(
                reconstruction_tokens[batch_indices],
                dtype=tf.int32,
            )
            property_indices = rng.choice(
                len(property_tokens),
                size=len(batch_indices),
                replace=len(property_tokens) < len(batch_indices),
            )
            property_batch = tf.convert_to_tensor(
                property_tokens[property_indices],
                dtype=tf.int32,
            )
            target_batch = tf.convert_to_tensor(
                property_targets[property_indices],
                dtype=tf.float32,
            )
            with tf.GradientTape() as tape:
                z_mean, z_log_var, z = encoder(reconstruction_batch, training=True)
                logits = decoder(z, training=True)
                reconstruction_loss = masked_sparse_ce(reconstruction_batch, logits)
                kl_loss = kl_divergence(z_mean, z_log_var)
                property_z_mean, _, _ = encoder(property_batch, training=True)
                property_predictions = surrogate(property_z_mean, training=True)
                property_sub_losses = tf.reduce_mean(
                    tf.square(property_predictions - target_batch),
                    axis=0,
                )
                property_loss = tf.reduce_mean(property_sub_losses)
                total_loss = (
                    reconstruction_loss
                    + config.beta * kl_loss
                    + config.property_loss_weight * property_loss
                )
            gradients = tape.gradient(total_loss, variables)
            available = [
                (gradient, variable)
                for gradient, variable in zip(gradients, variables)
                if gradient is not None
            ]
            clipped, _ = tf.clip_by_global_norm(
                [gradient for gradient, _ in available],
                config.gradient_clip_norm,
            )
            optimizer.apply_gradients(
                zip(clipped, [variable for _, variable in available])
            )
            losses.append(
                (
                    float(total_loss),
                    float(reconstruction_loss),
                    float(kl_loss),
                    float(property_loss),
                    float(property_sub_losses[0]),
                    float(property_sub_losses[1]),
                    float(property_sub_losses[2]),
                )
            )
        epoch_values = np.mean(np.asarray(losses, dtype=np.float64), axis=0)
        history.append(
            {
                "epoch": int(epoch + 1),
                "loss": float(epoch_values[0]),
                "reconstruction_loss": float(epoch_values[1]),
                "kl_loss": float(epoch_values[2]),
                "property_loss": float(epoch_values[3]),
                "mic_property_loss": float(epoch_values[4]),
                "hc50_property_loss": float(epoch_values[5]),
                "solubility_property_loss": float(epoch_values[6]),
            }
        )
    return history


def update_vae(
    encoder_path: str | Path,
    decoder_path: str | Path,
    elite_sequences: Sequence[str],
    replay_sequences: Sequence[str],
    property_dataset: PropertyDataset,
    output_dir: str | Path,
    *,
    config: VAEUpdateConfig | None = None,
    surrogate_config: PropertySurrogateConfig | None = None,
    existing_surrogate_path: str | Path | None = None,
) -> VAEUpdateResult:
    """Create a property-aware candidate VAE without overwriting active weights."""

    config = config or VAEUpdateConfig()
    surrogate_config = surrogate_config or PropertySurrogateConfig()
    encoder_path = Path(encoder_path)
    decoder_path = Path(decoder_path)
    output_dir = Path(output_dir)
    if not encoder_path.is_file() or not decoder_path.is_file():
        raise FileNotFoundError("Both VAE encoder and decoder checkpoints are required.")
    elites = list(
        dict.fromkeys(
            normalize_sequence(sequence)
            for sequence in elite_sequences
            if is_standard_sequence(normalize_sequence(sequence))
            and len(normalize_sequence(sequence)) <= config.max_length
        )
    )
    replay = list(
        dict.fromkeys(
            normalize_sequence(sequence)
            for sequence in replay_sequences
            if is_standard_sequence(normalize_sequence(sequence))
            and len(normalize_sequence(sequence)) <= config.max_length
        )
    )
    if not elites:
        raise ValueError("No valid Pareto elite sequence was supplied for VAE update.")
    if not replay:
        raise ValueError("No valid UniRef replay sequence was supplied for VAE update.")

    try:
        import tensorflow as tf
        from tensorflow import keras
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError("TensorFlow is required for VAE updates.") from exc
    from .seq_vae import load_decoder, load_encoder

    elite_set = set(elites)
    independent_replay = [sequence for sequence in replay if sequence not in elite_set]
    if len(independent_replay) < 2:
        raise ValueError(
            "At least two unique UniRef replay sequences disjoint from the elites are required."
        )
    rng = np.random.default_rng(config.seed)
    total = max(config.min_training_size, math.ceil(len(elites) / config.elite_fraction))
    desired_validation = max(1, int(round(total * config.validation_fraction)))
    if len(independent_replay) <= desired_validation:
        raise ValueError("The independent UniRef replay pool is too small for validation.")
    replay_order = rng.permutation(len(independent_replay))
    validation_sequences = [
        independent_replay[index] for index in replay_order[:desired_validation]
    ]
    training_replay_pool = [
        independent_replay[index] for index in replay_order[desired_validation:]
    ]
    elite_count = max(1, min(total - 1, int(round(total * config.elite_fraction))))
    replay_count = total - elite_count
    training_sequences = [
        *_balanced_elite_sample(elites, elite_count, rng),
        *rng.choice(training_replay_pool, size=replay_count, replace=True).tolist(),
    ]
    rng.shuffle(training_sequences)
    reconstruction_tokens = encode_sequences(
        training_sequences,
        max_length=config.max_length,
    )
    validation_tokens = encode_sequences(
        validation_sequences,
        max_length=config.max_length,
    )

    set_global_determinism(config.seed, tf)
    encoder = load_encoder(str(encoder_path))
    decoder = load_decoder(str(decoder_path))
    latent_dim = int(encoder.output_shape[0][-1])
    decoder_length = int(decoder.output_shape[1])
    if decoder_length != config.max_length:
        raise ValueError(
            f"VAE decoder length {decoder_length} does not match {config.max_length}."
        )
    surrogate_data = prepare_surrogate_training_data(
        property_dataset,
        max_length=config.max_length,
        config=surrogate_config,
    )
    surrogate, pretrain_metrics = train_property_surrogate(
        encoder,
        surrogate_data,
        surrogate_config,
        existing_model_path=existing_surrogate_path,
    )

    old_reconstruction = _reconstruction_loss(encoder, decoder, validation_tokens)
    old_kl = _mean_kl(encoder, validation_tokens)
    length_pool = np.asarray([len(sequence) for sequence in elites + replay], dtype=np.int32)
    old_generation = _generation_metrics(
        decoder,
        latent_dim=latent_dim,
        lengths=length_pool,
        sample_count=config.diagnostic_samples,
        temperature=config.temperature,
        seed=config.seed,
        elites=elites,
    )
    joint_history = _joint_property_aware_update(
        encoder,
        decoder,
        surrogate,
        reconstruction_tokens,
        surrogate_data.train_tokens,
        surrogate_data.train_targets,
        config=config,
    )
    new_reconstruction = _reconstruction_loss(encoder, decoder, validation_tokens)
    new_kl = _mean_kl(encoder, validation_tokens)
    new_generation = _generation_metrics(
        decoder,
        latent_dim=latent_dim,
        lengths=length_pool,
        sample_count=config.diagnostic_samples,
        temperature=config.temperature,
        seed=config.seed,
        elites=elites,
    )
    surrogate_metrics = evaluate_property_surrogate(
        encoder,
        surrogate,
        surrogate_data,
        surrogate_config,
    )
    surrogate_metrics["pretraining"] = pretrain_metrics
    reasons: list[str] = []
    if not bool(surrogate_metrics["accepted"]):
        reasons.append("property_surrogate_validation_failed")
    if not np.isfinite(new_reconstruction):
        reasons.append("nonfinite_reconstruction_loss")
    elif new_reconstruction > old_reconstruction * (
        1.0 + config.max_reconstruction_degradation
    ):
        reasons.append("reconstruction_loss_degraded")
    if new_kl / max(latent_dim, 1) < config.min_kl_per_dimension:
        reasons.append("latent_kl_below_minimum")
    if old_kl > 1e-12 and new_kl < old_kl * (1.0 - config.max_relative_kl_drop):
        reasons.append("latent_kl_dropped_too_far")
    if float(new_generation["unique_fraction"]) < (
        float(old_generation["unique_fraction"])
        - config.max_unique_fraction_degradation
    ):
        reasons.append("prior_unique_fraction_degraded")
    if float(new_generation["low_complexity_fraction"]) > (
        float(old_generation["low_complexity_fraction"])
        + config.max_low_complexity_increase
    ):
        reasons.append("prior_low_complexity_increased")
    if float(new_generation["median_pairwise_edit_distance"]) < (
        float(old_generation["median_pairwise_edit_distance"])
        - config.max_median_edit_distance_degradation
    ):
        reasons.append("prior_edit_distance_degraded")
    if float(new_generation["cluster_fraction"]) < (
        float(old_generation["cluster_fraction"])
        - config.max_cluster_fraction_degradation
    ):
        reasons.append("prior_cluster_fraction_degraded")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_encoder = output_dir / "encoder.keras"
    output_decoder = output_dir / "decoder.keras"
    encoder.save(output_encoder)
    decoder.save(output_decoder)
    surrogate_path, surrogate_metadata_path = save_property_surrogate(
        surrogate,
        output_dir,
        data=surrogate_data,
        config=surrogate_config,
        metrics=surrogate_metrics,
    )
    metrics: dict[str, object] = {
        "accepted": not reasons,
        "training_examples": len(reconstruction_tokens),
        "validation_examples": len(validation_tokens),
        "property_examples_available": len(property_dataset.sequences),
        "property_training_examples": len(surrogate_data.train_tokens),
        "property_validation_examples": len(surrogate_data.validation_tokens),
        "unique_elites": len(elites),
        "elite_training_fraction": elite_count / total,
        "uniref_replay_training_fraction": replay_count / total,
        "epochs_completed": len(joint_history),
        "old_reconstruction_loss": old_reconstruction,
        "new_reconstruction_loss": new_reconstruction,
        "old_kl_loss": old_kl,
        "new_kl_loss": new_kl,
        "old_generation": old_generation,
        "new_generation": new_generation,
        "surrogate_validation": surrogate_metrics,
        "joint_training_history": joint_history,
    }
    metadata = {
        "config": asdict(config),
        "surrogate_config": asdict(surrogate_config),
        "source_encoder": str(encoder_path.resolve()),
        "source_decoder": str(decoder_path.resolve()),
        "source_surrogate": (
            None
            if existing_surrogate_path is None
            else str(Path(existing_surrogate_path).resolve())
        ),
        "loss": "reconstruction + beta * KL + property_loss_weight * mean(three standardized property MSE losses)",
        "property_targets": "frozen MIC-CNN, HemoPI2, and Sol-RNN predictions",
        "metrics": metrics,
        "reasons": reasons,
    }
    with (output_dir / "update_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    return VAEUpdateResult(
        accepted=not reasons,
        encoder_path=str(output_encoder),
        decoder_path=str(output_decoder),
        surrogate_path=str(surrogate_path),
        surrogate_metadata_path=str(surrogate_metadata_path),
        output_dir=str(output_dir),
        metrics=metrics,
        reasons=tuple(reasons),
    )


__all__ = [
    "EliteSelectionConfig",
    "EliteSelectionDecision",
    "ModelComparisonConfig",
    "ModelComparisonDecision",
    "VAEUpdateConfig",
    "VAEUpdateResult",
    "compare_vae_models",
    "elite_quality_mask",
    "sample_uniref_replay",
    "select_elite_sequences",
    "sequence_set_metrics",
    "summarize_proposal_quality",
    "update_vae",
]
