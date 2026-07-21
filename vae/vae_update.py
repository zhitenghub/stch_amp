from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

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
    merge_property_datasets,
    prepare_surrogate_training_data,
    property_dataset_from_records,
    save_property_surrogate,
    train_property_surrogate,
)


PropertyPredictionFunction = Callable[
    [Sequence[str]],
    Sequence[Mapping[str, object]],
]


class CandidateCalibrationDataError(RuntimeError):
    """Raised when a candidate Decoder yields no usable calibration sequence."""


@dataclass(frozen=True)
class EliteSelectionConfig:
    """Define the single, deliberately broad Pareto elite set."""

    min_pareto_size: int = 12
    min_elite_size: int = 12
    min_elite_fraction: float = 0.30
    min_broad_activity_score: float = 0.0
    min_hc50_um: float = 100.0
    min_p_soluble: float = 0.50
    near_activity_margin: float = 0.25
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
        for name in ("near_activity_margin", "near_log10_hc50_margin"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if not math.isfinite(self.min_hypervolume_improvement):
            raise ValueError("min_hypervolume_improvement must be finite.")
        if not math.isfinite(self.min_broad_activity_score):
            raise ValueError("min_broad_activity_score must be finite.")
        if not math.isfinite(self.min_hc50_um) or self.min_hc50_um <= 0.0:
            raise ValueError("min_hc50_um must be positive and finite.")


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
    property_calibration_samples: int = 256
    property_calibration_local_fraction: float = 0.70
    property_calibration_local_scale: float = 0.35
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
        for name in (
            "epochs",
            "batch_size",
            "min_training_size",
            "diagnostic_samples",
            "property_calibration_samples",
        ):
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
        if not 0.0 <= self.property_calibration_local_fraction <= 1.0:
            raise ValueError(
                "property_calibration_local_fraction must be in [0, 1]."
            )
        if (
            not math.isfinite(self.property_calibration_local_scale)
            or self.property_calibration_local_scale < 0.0
        ):
            raise ValueError(
                "property_calibration_local_scale must be finite and non-negative."
            )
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
    Objectives follow ``[-Activity, -log10(HC50), 1-P(soluble)]``.
    """

    config = config or EliteSelectionConfig()
    values = _validated_objectives(objectives, "objectives")
    properties = np.column_stack(
        (-values[:, 0], -values[:, 1], 1.0 - values[:, 2])
    )
    thresholds = np.asarray(
        [
            config.min_broad_activity_score,
            math.log10(config.min_hc50_um),
            config.min_p_soluble,
        ],
        dtype=np.float64,
    )
    margins = np.asarray(
        [
            config.near_activity_margin,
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
        raise ModuleNotFoundError(
            "pymoo is required for hypervolume calculations."
        ) from exc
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
            "min_broad_activity_score": config.min_broad_activity_score,
            "min_hc50_um": config.min_hc50_um,
            "min_p_soluble": config.min_p_soluble,
        },
        "near_threshold_margins": {
            "broad_activity_score": config.near_activity_margin,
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


def _finite_or_none(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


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


def _kl_health_reasons(
    old_kl: float,
    new_kl: float,
    *,
    latent_dim: int,
    config: VAEUpdateConfig,
) -> list[str]:
    """Return explicit rejection reasons for invalid or collapsed latent KL."""

    reasons: list[str] = []
    old_finite = math.isfinite(old_kl)
    new_finite = math.isfinite(new_kl)
    if not old_finite:
        reasons.append("source_latent_kl_nonfinite")
    if not new_finite:
        reasons.append("updated_latent_kl_nonfinite")
        return reasons
    if new_kl / max(latent_dim, 1) < config.min_kl_per_dimension:
        reasons.append("latent_kl_below_minimum")
    if old_finite and old_kl > 1e-12 and new_kl < old_kl * (
        1.0 - config.max_relative_kl_drop
    ):
        reasons.append("latent_kl_dropped_too_far")
    return reasons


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


def _sample_candidate_calibration(
    decoder,
    *,
    latent_dim: int,
    center_mean: np.ndarray,
    center_std: np.ndarray,
    lengths: np.ndarray,
    sample_count: int,
    local_fraction: float,
    local_scale: float,
    temperature: float,
    seed: int,
    decoder_id: str,
) -> tuple[tuple[str, ...], np.ndarray, tuple[str, ...]]:
    """Sample global/local candidate latents, decode once, and keep unique pairs."""

    rng = np.random.default_rng(seed)
    center_mean = np.asarray(center_mean, dtype=np.float32)
    center_std = np.asarray(center_std, dtype=np.float32)
    expected_center_shape = (len(center_mean), latent_dim)
    if (
        center_mean.shape != expected_center_shape
        or center_std.shape != expected_center_shape
    ):
        raise ValueError("Candidate calibration centres do not match latent_dim.")
    unique: dict[str, tuple[np.ndarray, str]] = {}
    for batch_index in range(8):
        batch_count = max(sample_count, 2 * (sample_count - len(unique)))
        local_count = int(round(batch_count * local_fraction))
        global_count = batch_count - local_count
        latent_parts: list[np.ndarray] = []
        if local_count:
            center_indices = rng.integers(0, len(center_mean), size=local_count)
            local_noise = rng.normal(size=(local_count, latent_dim)).astype(
                np.float32
            )
            latent_parts.append(
                center_mean[center_indices]
                + local_scale * center_std[center_indices] * local_noise
            )
        if global_count:
            latent_parts.append(
                rng.normal(size=(global_count, latent_dim)).astype(np.float32)
            )
        latents = np.concatenate(latent_parts, axis=0)
        rng.shuffle(latents, axis=0)
        sampled_lengths = rng.choice(lengths, size=batch_count, replace=True)
        sequences = sample_decoder(
            decoder,
            latents,
            sampled_lengths,
            temperature=temperature,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        if len(sequences) != len(latents):
            raise RuntimeError(
                "The candidate Decoder returned a misaligned calibration batch."
            )
        for row, sequence in enumerate(sequences):
            if not sequence:
                continue
            origin = (
                f"{decoder_id}:calibration:seed={seed}:"
                f"batch={batch_index}:row={row}"
            )
            unique.setdefault(sequence, (latents[row].copy(), origin))
        if len(unique) >= sample_count:
            break
    if not unique:
        raise CandidateCalibrationDataError(
            "The candidate Decoder produced no non-empty calibration sequence."
        )
    selected_sequences = tuple(list(unique)[:sample_count])
    selected_latents = np.stack(
        [unique[sequence][0] for sequence in selected_sequences]
    ).astype(np.float32, copy=False)
    selected_origins = tuple(
        unique[sequence][1] for sequence in selected_sequences
    )
    return selected_sequences, selected_latents, selected_origins


def _write_candidate_calibration(
    output_dir: Path,
    dataset: PropertyDataset,
) -> tuple[Path, Path]:
    """Persist complete candidate Decoder calibration pairs without pickle."""

    if dataset.sampled_latents is None or not np.all(dataset.sampled_latent_mask):
        raise ValueError("Candidate calibration data require one latent per sequence.")
    csv_path = output_dir / "candidate_property_calibration.csv"
    npz_path = output_dir / "candidate_property_calibration.npz"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "sequence",
                "broad_activity_score",
                "log10_hc50",
                "p_soluble",
                "latent_origin_id",
                "source_decoder_id",
            ),
        )
        writer.writeheader()
        for index, sequence in enumerate(dataset.sequences):
            writer.writerow(
                {
                    "sequence": sequence,
                    "broad_activity_score": float(dataset.values[index, 0]),
                    "log10_hc50": float(dataset.values[index, 1]),
                    "p_soluble": float(dataset.values[index, 2]),
                    "latent_origin_id": dataset.latent_origin_ids[index],
                    "source_decoder_id": dataset.source_decoder_ids[index],
                }
            )
    np.savez_compressed(
        npz_path,
        sequences=np.asarray(dataset.sequences, dtype=str),
        values=np.asarray(dataset.values, dtype=np.float32),
        property_names=np.asarray(
            ("broad_activity_score", "log10_hc50", "p_soluble"),
            dtype=str,
        ),
        sampled_latents=np.asarray(dataset.sampled_latents, dtype=np.float32),
        latent_origin_ids=np.asarray(dataset.latent_origin_ids, dtype=str),
        source_decoder_ids=np.asarray(dataset.source_decoder_ids, dtype=str),
    )
    return csv_path, npz_path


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
    surrogate_was_trainable = surrogate.trainable
    surrogate.trainable = False
    variables = [
        *encoder.trainable_weights,
        *decoder.trainable_weights,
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
                property_predictions = surrogate(property_z_mean, training=False)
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
                "activity_property_loss": float(epoch_values[4]),
                "hc50_property_loss": float(epoch_values[5]),
                "solubility_property_loss": float(epoch_values[6]),
            }
        )
    surrogate.trainable = surrogate_was_trainable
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
    property_prediction_function: PropertyPredictionFunction | None = None,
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
    try:
        surrogate_data = prepare_surrogate_training_data(
            property_dataset,
            max_length=config.max_length,
            config=surrogate_config,
            active_decoder_id=str(decoder_path.resolve()),
        )
    except ValueError as exc:
        reason = "property_surrogate_data_insufficient_before_vae_update"
        metrics = {
            "accepted": False,
            "vae_update_performed": False,
            "property_examples_available": len(property_dataset.sequences),
            "detail": str(exc),
        }
        source_surrogate = (
            None
            if existing_surrogate_path is None
            else Path(existing_surrogate_path)
        )
        source_surrogate_metadata = (
            None
            if source_surrogate is None
            else source_surrogate.with_name("property_surrogate_metadata.json")
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "config": asdict(config),
            "surrogate_config": asdict(surrogate_config),
            "source_encoder": str(encoder_path.resolve()),
            "source_decoder": str(decoder_path.resolve()),
            "source_surrogate": (
                None
                if source_surrogate is None
                else str(source_surrogate.resolve())
            ),
            "loss": "not applied because g(z) training data were insufficient",
            "metrics": metrics,
            "reasons": [reason],
        }
        with (output_dir / "update_metadata.json").open(
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(
                _json_safe(metadata),
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        return VAEUpdateResult(
            accepted=False,
            encoder_path=str(encoder_path),
            decoder_path=str(decoder_path),
            surrogate_path=(
                "" if source_surrogate is None else str(source_surrogate)
            ),
            surrogate_metadata_path=(
                ""
                if source_surrogate_metadata is None
                else str(source_surrogate_metadata)
            ),
            output_dir=str(output_dir),
            metrics=metrics,
            reasons=(reason,),
        )
    surrogate, pretrain_metrics = train_property_surrogate(
        encoder,
        surrogate_data,
        surrogate_config,
    )
    if not bool(pretrain_metrics["accepted"]):
        reasons = ["property_surrogate_validation_failed_before_vae_update"]
        metrics: dict[str, object] = {
            "accepted": False,
            "vae_update_performed": False,
            "training_examples": len(reconstruction_tokens),
            "validation_examples": len(validation_tokens),
            "property_examples_available": len(property_dataset.sequences),
            "property_training_examples": len(surrogate_data.train_tokens),
            "property_validation_examples": len(
                surrogate_data.validation_tokens
            ),
            "unique_elites": len(elites),
            "surrogate_validation": pretrain_metrics,
        }
        surrogate_path, surrogate_metadata_path = save_property_surrogate(
            surrogate,
            output_dir,
            data=surrogate_data,
            config=surrogate_config,
            metrics=pretrain_metrics,
        )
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
            "loss": "not applied because g(z) validation failed",
            "property_targets": (
                "frozen MIC-CNN, HemoPI2, and Sol-RNN predictions"
            ),
            "metrics": metrics,
            "reasons": reasons,
        }
        metadata_path = output_dir / "update_metadata.json"
        with metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(
                _json_safe(metadata),
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        return VAEUpdateResult(
            accepted=False,
            encoder_path=str(encoder_path),
            decoder_path=str(decoder_path),
            surrogate_path=str(surrogate_path),
            surrogate_metadata_path=str(surrogate_metadata_path),
            output_dir=str(output_dir),
            metrics=metrics,
            reasons=tuple(reasons),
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
    output_dir.mkdir(parents=True, exist_ok=True)
    output_encoder = output_dir / "encoder.keras"
    output_decoder = output_dir / "decoder.keras"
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
    reasons: list[str] = []
    if not np.isfinite(old_reconstruction):
        reasons.append("source_reconstruction_loss_nonfinite")
    if not np.isfinite(new_reconstruction):
        reasons.append("updated_reconstruction_loss_nonfinite")
    elif np.isfinite(old_reconstruction) and new_reconstruction > old_reconstruction * (
        1.0 + config.max_reconstruction_degradation
    ):
        reasons.append("reconstruction_loss_degraded")
    reasons.extend(
        _kl_health_reasons(
            old_kl,
            new_kl,
            latent_dim=latent_dim,
            config=config,
        )
    )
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

    candidate_surrogate = None
    candidate_surrogate_data = None
    candidate_surrogate_metrics: dict[str, object] = {
        "accepted": False,
        "skipped": True,
        "reason": "candidate_vae_failed_health_checks",
    }
    calibration_dataset = PropertyDataset(
        (),
        np.empty((0, 3), dtype=np.float32),
    )
    calibration_csv: Path | None = None
    calibration_npz: Path | None = None
    if not reasons:
        if property_prediction_function is None:
            reasons.append("candidate_property_predictor_unavailable")
            candidate_surrogate_metrics = {
                "accepted": False,
                "skipped": True,
                "reason": "candidate_property_predictor_unavailable",
            }
        else:
            elite_tokens = encode_sequences(
                elites,
                max_length=config.max_length,
            )
            calibration_mean, calibration_log_variance, _ = encoder.predict(
                elite_tokens,
                verbose=0,
            )
            calibration_mean = np.asarray(calibration_mean, dtype=np.float32)
            calibration_std = np.exp(
                0.5 * np.asarray(calibration_log_variance, dtype=np.float32)
            )
            try:
                calibration_sequences, calibration_latents, calibration_origins = (
                    _sample_candidate_calibration(
                        decoder,
                        latent_dim=latent_dim,
                        center_mean=calibration_mean,
                        center_std=calibration_std,
                        lengths=np.asarray(
                            [len(sequence) for sequence in elites],
                            dtype=np.int32,
                        ),
                        sample_count=config.property_calibration_samples,
                        local_fraction=config.property_calibration_local_fraction,
                        local_scale=config.property_calibration_local_scale,
                        temperature=config.temperature,
                        seed=config.seed + 10_000,
                        decoder_id=str(output_decoder.resolve()),
                    )
                )
            except CandidateCalibrationDataError as exc:
                reasons.append("candidate_calibration_data_insufficient")
                candidate_surrogate_metrics = {
                    "accepted": False,
                    "skipped": True,
                    "reason": "candidate_calibration_data_insufficient",
                    "detail": str(exc),
                }
            else:
                calibration_records = tuple(
                    property_prediction_function(calibration_sequences)
                )
                if len(calibration_records) != len(calibration_sequences):
                    raise RuntimeError(
                        "Candidate property predictions do not align with "
                        "calibration sequences."
                    )
                calibration_dataset = property_dataset_from_records(
                    calibration_sequences,
                    calibration_records,
                    sampled_latents=calibration_latents,
                    latent_origin_ids=calibration_origins,
                    source_decoder_id=str(output_decoder.resolve()),
                )
                calibration_csv, calibration_npz = _write_candidate_calibration(
                    output_dir,
                    calibration_dataset,
                )
                candidate_property_dataset = merge_property_datasets(
                    property_dataset,
                    calibration_dataset,
                )
                try:
                    candidate_surrogate_data = prepare_surrogate_training_data(
                        candidate_property_dataset,
                        max_length=config.max_length,
                        config=surrogate_config,
                        active_decoder_id=str(output_decoder.resolve()),
                    )
                except ValueError as exc:
                    reasons.append("candidate_surrogate_data_insufficient")
                    candidate_surrogate_metrics = {
                        "accepted": False,
                        "skipped": True,
                        "reason": "candidate_surrogate_data_insufficient",
                        "detail": str(exc),
                    }
                else:
                    candidate_surrogate, candidate_surrogate_metrics = (
                        train_property_surrogate(
                            encoder,
                            candidate_surrogate_data,
                            surrogate_config,
                        )
                    )
                    candidate_surrogate_metrics["calibration"] = {
                        "active_decoder_id": str(output_decoder.resolve()),
                        "generated_sequences": len(calibration_sequences),
                        "complete_property_pairs": len(
                            calibration_dataset.sequences
                        ),
                        "latent_source": (
                            "actual inputs decoded once by the candidate Decoder"
                        ),
                    }
                    if not bool(candidate_surrogate_metrics["accepted"]):
                        reasons.append(
                            "candidate_property_surrogate_validation_failed"
                        )

    encoder.save(output_encoder)
    decoder.save(output_decoder)
    if candidate_surrogate is None or candidate_surrogate_data is None:
        surrogate_output_dir = output_dir / "preupdate_surrogate"
        saved_surrogate = surrogate
        saved_surrogate_data = surrogate_data
        saved_surrogate_metrics = pretrain_metrics
    else:
        surrogate_output_dir = output_dir
        saved_surrogate = candidate_surrogate
        saved_surrogate_data = candidate_surrogate_data
        saved_surrogate_metrics = candidate_surrogate_metrics
    surrogate_path, surrogate_metadata_path = save_property_surrogate(
        saved_surrogate,
        surrogate_output_dir,
        data=saved_surrogate_data,
        config=surrogate_config,
        metrics=saved_surrogate_metrics,
    )
    metrics: dict[str, object] = {
        "accepted": not reasons,
        "vae_update_performed": True,
        "training_examples": len(reconstruction_tokens),
        "validation_examples": len(validation_tokens),
        "property_examples_available": len(property_dataset.sequences),
        "property_training_examples": (
            0
            if candidate_surrogate_data is None
            else len(candidate_surrogate_data.train_tokens)
        ),
        "property_validation_examples": (
            0
            if candidate_surrogate_data is None
            else len(candidate_surrogate_data.validation_tokens)
        ),
        "preupdate_property_training_examples": len(surrogate_data.train_tokens),
        "preupdate_property_validation_examples": len(
            surrogate_data.validation_tokens
        ),
        "unique_elites": len(elites),
        "elite_training_fraction": elite_count / total,
        "uniref_replay_training_fraction": replay_count / total,
        "epochs_completed": len(joint_history),
        "old_reconstruction_loss": _finite_or_none(old_reconstruction),
        "new_reconstruction_loss": _finite_or_none(new_reconstruction),
        "old_kl_loss": _finite_or_none(old_kl),
        "new_kl_loss": _finite_or_none(new_kl),
        "old_generation": old_generation,
        "new_generation": new_generation,
        "preupdate_surrogate_validation": pretrain_metrics,
        "candidate_surrogate_validation": candidate_surrogate_metrics,
        "candidate_calibration": {
            "requested_sequences": config.property_calibration_samples,
            "complete_property_pairs": len(calibration_dataset.sequences),
            "local_fraction": config.property_calibration_local_fraction,
            "local_scale": config.property_calibration_local_scale,
            "csv_path": None if calibration_csv is None else str(calibration_csv),
            "npz_path": None if calibration_npz is None else str(calibration_npz),
        },
        "joint_training_history": joint_history,
    }
    safe_metrics = _json_safe(metrics)
    if not isinstance(safe_metrics, dict):
        raise RuntimeError("Internal error while preparing VAE update metrics.")
    metrics = safe_metrics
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
        "loss": (
            "reconstruction + beta * KL + property_loss_weight * "
            "mean(three standardized property MSE losses through frozen g(z))"
        ),
        "property_targets": "frozen MIC-CNN, HemoPI2, and Sol-RNN predictions",
        "metrics": metrics,
        "reasons": reasons,
    }
    with (output_dir / "update_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            _json_safe(metadata),
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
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
    "VAEUpdateConfig",
    "VAEUpdateResult",
    "elite_quality_mask",
    "sample_uniref_replay",
    "select_elite_sequences",
    "sequence_set_metrics",
    "summarize_proposal_quality",
    "update_vae",
]
