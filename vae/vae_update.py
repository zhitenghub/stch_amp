from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from ..reproducibility import set_global_determinism
from ..sequence.fasta_utils import (
    encode_sequences,
    is_standard_sequence,
    normalize_sequence,
)
from ..sequence.peptide_features import low_complexity_penalty
from .decoder_utils import sample_decoder


@dataclass(frozen=True)
class VAEUpdateGateConfig:
    min_pareto_size: int = 12
    min_qualified_size: int = 12
    min_qualified_fraction: float = 0.30
    min_broad_mic_score: float = 0.0
    min_hc50_um: float = 100.0
    min_p_soluble: float = 0.50
    min_unique_fraction: float = 0.80
    min_median_edit_distance: float = 0.25
    min_cluster_fraction: float = 0.30
    cluster_identity_threshold: float = 0.80
    min_hypervolume_improvement: float = 0.01
    max_low_complexity_fraction: float = 0.10
    max_out_of_domain_fraction: float = 0.0

    def __post_init__(self) -> None:
        if self.min_pareto_size < 1 or self.min_qualified_size < 1:
            raise ValueError("Pareto and qualified set sizes must be positive.")
        for name in (
            "min_qualified_fraction",
            "min_p_soluble",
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
        if not math.isfinite(self.min_hypervolume_improvement):
            raise ValueError("min_hypervolume_improvement must be finite.")
        if not math.isfinite(self.min_broad_mic_score):
            raise ValueError("min_broad_mic_score must be finite.")
        if not math.isfinite(self.min_hc50_um) or self.min_hc50_um <= 0.0:
            raise ValueError("min_hc50_um must be positive and finite.")


@dataclass(frozen=True)
class VAEPromotionGateConfig:
    sample_count: int = 256
    seed: int = 29
    min_qualified_fraction_gain: float = 0.01
    max_qualified_fraction_drop: float = 0.02
    min_relative_hypervolume_gain: float = 0.01
    max_relative_hypervolume_drop: float = 0.05

    def __post_init__(self) -> None:
        if self.sample_count < 1:
            raise ValueError("sample_count must be positive.")
        for name in (
            "min_qualified_fraction_gain",
            "min_relative_hypervolume_gain",
        ):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite.")
        for name in (
            "max_qualified_fraction_drop",
            "max_relative_hypervolume_drop",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")


@dataclass(frozen=True)
class VAEUpdateConfig:
    max_length: int = 60
    beta: float = 0.05
    learning_rate: float = 3e-5
    epochs: int = 3
    batch_size: int = 128
    elite_fraction: float = 0.20
    min_training_size: int = 1024
    validation_fraction: float = 0.10
    seed: int = 23
    temperature: float = 0.85
    diagnostic_samples: int = 256
    max_reconstruction_degradation: float = 0.05
    max_unique_fraction_degradation: float = 0.05
    max_low_complexity_increase: float = 0.05

    def __post_init__(self) -> None:
        if self.max_length < 1:
            raise ValueError("max_length must be positive.")
        if not math.isfinite(self.beta) or self.beta < 0.0:
            raise ValueError("beta must be finite and non-negative.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive and finite.")
        for name in ("epochs", "batch_size", "min_training_size", "diagnostic_samples"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive.")
        if not 0.0 < self.elite_fraction < 1.0:
            raise ValueError("elite_fraction must be strictly between 0 and 1.")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be strictly between 0 and 1.")
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError("temperature must be positive and finite.")
        for name in (
            "max_reconstruction_degradation",
            "max_unique_fraction_degradation",
            "max_low_complexity_increase",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")


@dataclass(frozen=True)
class VAEUpdateDecision:
    accepted: bool
    reasons: tuple[str, ...]
    metrics: dict[str, float | int | bool]
    qualified_indices: tuple[int, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class VAEPromotionDecision:
    accepted: bool
    reasons: tuple[str, ...]
    metrics: dict[str, float | int | bool]


@dataclass(frozen=True)
class VAEUpdateResult:
    accepted: bool
    encoder_path: str
    decoder_path: str
    output_dir: str
    metrics: dict[str, float | int | bool]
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


def _diversity_metrics(
    sequences: Sequence[str], identity_threshold: float
) -> tuple[float, int]:
    unique = list(dict.fromkeys(sequences))
    if len(unique) < 2:
        return 0.0, len(unique)
    distances = [
        _normalized_edit_distance(unique[left], unique[right])
        for left in range(len(unique))
        for right in range(left + 1, len(unique))
    ]
    representatives: list[str] = []
    for sequence in unique:
        if all(
            1.0 - _normalized_edit_distance(sequence, representative)
            < identity_threshold
            for representative in representatives
        ):
            representatives.append(sequence)
    return float(np.median(distances)), len(representatives)


def _finite_objectives(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError("Objective arrays must have shape [N, 3].")
    return array[np.all(np.isfinite(array), axis=1)]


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


def absolute_quality_mask(
    objectives: np.ndarray,
    config: VAEUpdateGateConfig | None = None,
) -> np.ndarray:
    """Return candidates meeting the MIC, HC50, and solubility thresholds.

    Objectives use the minimization convention ``[-MIC score, -log10(HC50),
    1 - P(soluble)]`` used by NSGA-II.
    """

    config = config or VAEUpdateGateConfig()
    values = _validated_objectives(objectives, "objectives")
    broad_scores = -values[:, 0]
    log10_hc50 = -values[:, 1]
    p_soluble = 1.0 - values[:, 2]
    return (
        (broad_scores >= config.min_broad_mic_score)
        & (log10_hc50 >= math.log10(config.min_hc50_um))
        & (p_soluble >= config.min_p_soluble)
    )


def summarize_proposal_quality(
    objectives: np.ndarray,
    feasible: Sequence[bool] | np.ndarray,
    config: VAEUpdateGateConfig | None = None,
) -> dict[str, float | int]:
    """Summarize raw VAE proposal quality before evolutionary search.

    A proposal is qualified only when it is feasible and meets all three
    absolute property thresholds.  The qualified fraction deliberately uses
    every input proposal as its denominator, including infeasible proposals.
    """

    values = _validated_objectives(objectives, "objectives")
    feasible_mask = _validated_feasible_mask(feasible, len(values), "feasible")
    qualified = feasible_mask & absolute_quality_mask(values, config)
    proposal_count = len(values)
    return {
        "proposal_count": proposal_count,
        "feasible_count": int(np.count_nonzero(feasible_mask)),
        "qualified_count": int(np.count_nonzero(qualified)),
        "qualified_fraction": (
            float(np.count_nonzero(qualified) / proposal_count)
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
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency failure
        raise ModuleNotFoundError(
            "pymoo is required for the VAE promotion hypervolume gate."
        ) from exc

    available = [values for values in (old_values, new_values) if len(values)]
    combined = np.concatenate(available, axis=0)
    low = combined.min(axis=0)
    span = combined.max(axis=0) - low
    span = np.where(span > 1e-12, span, 1.0)
    reference = ((combined - low) / span).max(axis=0) + 0.10
    indicator = HV(ref_point=reference)

    def hypervolume(values: np.ndarray) -> float:
        if not len(values):
            return 0.0
        return float(indicator((values - low) / span))

    return hypervolume(old_values), hypervolume(new_values)


def _relative_hypervolume_gain(old_hv: float, new_hv: float) -> float:
    if old_hv > 1e-12:
        return float((new_hv - old_hv) / old_hv)
    if new_hv > 1e-12:
        return 1.0
    return 0.0


def assess_vae_promotion(
    old_objectives: np.ndarray,
    old_feasible: Sequence[bool] | np.ndarray,
    new_objectives: np.ndarray,
    new_feasible: Sequence[bool] | np.ndarray,
    *,
    config: VAEPromotionGateConfig | None = None,
    quality_config: VAEUpdateGateConfig | None = None,
) -> VAEPromotionDecision:
    """Compare old and candidate VAE proposals on a shared property scale."""

    config = config or VAEPromotionGateConfig()
    quality_config = quality_config or VAEUpdateGateConfig()
    old_values = _validated_objectives(old_objectives, "old_objectives")
    new_values = _validated_objectives(new_objectives, "new_objectives")
    old_feasible_mask = _validated_feasible_mask(
        old_feasible, len(old_values), "old_feasible"
    )
    new_feasible_mask = _validated_feasible_mask(
        new_feasible, len(new_values), "new_feasible"
    )
    old_summary = summarize_proposal_quality(
        old_values, old_feasible_mask, quality_config
    )
    new_summary = summarize_proposal_quality(
        new_values, new_feasible_mask, quality_config
    )
    old_hv, new_hv = _joint_hypervolumes(
        old_values,
        old_feasible_mask,
        new_values,
        new_feasible_mask,
    )
    qualified_fraction_gain = float(
        new_summary["qualified_fraction"] - old_summary["qualified_fraction"]
    )
    relative_hypervolume_gain = _relative_hypervolume_gain(old_hv, new_hv)
    qualified_gain_reached = (
        qualified_fraction_gain >= config.min_qualified_fraction_gain
    )
    hypervolume_gain_reached = (
        relative_hypervolume_gain >= config.min_relative_hypervolume_gain
    )

    reasons: list[str] = []
    if qualified_fraction_gain < -config.max_qualified_fraction_drop:
        reasons.append("qualified_fraction_drop_exceeds_limit")
    if relative_hypervolume_gain < -config.max_relative_hypervolume_drop:
        reasons.append("relative_hypervolume_drop_exceeds_limit")
    if not (qualified_gain_reached or hypervolume_gain_reached):
        reasons.append("no_required_property_quality_gain")

    metrics: dict[str, float | int | bool] = {
        "old_proposal_count": old_summary["proposal_count"],
        "new_proposal_count": new_summary["proposal_count"],
        "old_feasible_count": old_summary["feasible_count"],
        "new_feasible_count": new_summary["feasible_count"],
        "old_qualified_count": old_summary["qualified_count"],
        "new_qualified_count": new_summary["qualified_count"],
        "old_qualified_fraction": old_summary["qualified_fraction"],
        "new_qualified_fraction": new_summary["qualified_fraction"],
        "qualified_fraction_gain": qualified_fraction_gain,
        "old_hypervolume": old_hv,
        "new_hypervolume": new_hv,
        "relative_hypervolume_gain": relative_hypervolume_gain,
        "qualified_fraction_gain_reached": qualified_gain_reached,
        "relative_hypervolume_gain_reached": hypervolume_gain_reached,
    }
    return VAEPromotionDecision(not reasons, tuple(reasons), metrics)


def _relative_hypervolume_improvement(
    initial_objectives: np.ndarray, final_objectives: np.ndarray
) -> tuple[float, float, float]:
    initial = _finite_objectives(initial_objectives)
    final = _finite_objectives(final_objectives)
    if len(initial) == 0 or len(final) == 0:
        return 0.0, 0.0, -1.0
    try:
        from pymoo.indicators.hv import HV
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency failure
        raise ModuleNotFoundError(
            "pymoo is required for the VAE hypervolume update gate."
        ) from exc

    combined = np.concatenate([initial, final], axis=0)
    low = combined.min(axis=0)
    span = combined.max(axis=0) - low
    span = np.where(span > 1e-12, span, 1.0)
    normalized_initial = (initial - low) / span
    normalized_final = (final - low) / span
    reference = np.maximum(
        normalized_initial.max(axis=0), normalized_final.max(axis=0)
    ) + 0.10
    indicator = HV(ref_point=reference)
    initial_hv = float(indicator(normalized_initial))
    final_hv = float(indicator(normalized_final))
    improvement = (final_hv - initial_hv) / max(initial_hv, 1e-12)
    return initial_hv, final_hv, float(improvement)


def assess_vae_update(
    initial_objectives: np.ndarray,
    pareto_objectives: np.ndarray,
    pareto_sequences: Sequence[str],
    *,
    in_domain: Sequence[bool] | None = None,
    config: VAEUpdateGateConfig | None = None,
) -> VAEUpdateDecision:
    """Decide whether predicted Pareto elites are safe enough to train on."""

    config = config or VAEUpdateGateConfig()
    normalized = [normalize_sequence(sequence) for sequence in pareto_sequences]
    objective_values = np.asarray(pareto_objectives, dtype=np.float64)
    if objective_values.shape != (len(normalized), 3):
        raise ValueError(
            "pareto_objectives must have shape [len(pareto_sequences), 3]."
        )
    if not np.all(np.isfinite(objective_values)):
        raise ValueError("pareto_objectives contains a non-finite value.")

    broad_scores = -objective_values[:, 0]
    log10_hc50 = -objective_values[:, 1]
    p_soluble = 1.0 - objective_values[:, 2]
    qualified_mask = absolute_quality_mask(objective_values, config)
    qualified_indices = tuple(int(index) for index in np.flatnonzero(qualified_mask))
    qualified = [normalized[index] for index in qualified_indices]
    qualified_objectives = objective_values[qualified_mask]
    unique = list(dict.fromkeys(qualified))
    unique_fraction = len(unique) / max(len(qualified), 1)
    median_distance, cluster_count = _diversity_metrics(
        unique, config.cluster_identity_threshold
    )
    cluster_fraction = cluster_count / max(len(unique), 1)
    low_complexity_fraction = (
        float(np.mean([low_complexity_penalty(sequence) > 0.65 for sequence in unique]))
        if unique
        else 1.0
    )
    if in_domain is None:
        out_of_domain_fraction = 0.0
    else:
        flags = np.asarray(in_domain, dtype=bool)
        if len(flags) != len(normalized):
            raise ValueError("in_domain must have one value per Pareto sequence.")
        qualified_flags = flags[qualified_mask]
        out_of_domain_fraction = (
            float(np.mean(~qualified_flags)) if len(qualified_flags) else 1.0
        )
    initial_hv, final_hv, hv_improvement = _relative_hypervolume_improvement(
        initial_objectives, qualified_objectives
    )

    metrics: dict[str, float | int | bool] = {
        "pareto_size": len(normalized),
        "qualified_size": len(qualified),
        "qualified_fraction": len(qualified) / max(len(normalized), 1),
        "min_broad_mic_score": config.min_broad_mic_score,
        "min_hc50_um": config.min_hc50_um,
        "min_p_soluble": config.min_p_soluble,
        "median_broad_mic_score": (
            float(np.median(broad_scores)) if len(broad_scores) else float("nan")
        ),
        "median_log10_hc50": (
            float(np.median(log10_hc50)) if len(log10_hc50) else float("nan")
        ),
        "median_p_soluble": (
            float(np.median(p_soluble)) if len(p_soluble) else float("nan")
        ),
        "unique_sequences": len(unique),
        "unique_fraction": unique_fraction,
        "median_pairwise_edit_distance": median_distance,
        "cluster_count": cluster_count,
        "cluster_fraction": cluster_fraction,
        "low_complexity_fraction": low_complexity_fraction,
        "out_of_domain_fraction": out_of_domain_fraction,
        "initial_hypervolume": initial_hv,
        "pareto_hypervolume": final_hv,
        "relative_hypervolume_improvement": hv_improvement,
    }
    reasons: list[str] = []
    if len(normalized) < config.min_pareto_size:
        reasons.append("pareto_set_too_small")
    if len(qualified) < config.min_qualified_size:
        reasons.append("absolute_quality_set_too_small")
    if len(qualified) / max(len(normalized), 1) < config.min_qualified_fraction:
        reasons.append("absolute_quality_fraction_below_threshold")
    if unique_fraction < config.min_unique_fraction:
        reasons.append("unique_fraction_below_threshold")
    if median_distance < config.min_median_edit_distance:
        reasons.append("sequence_distance_below_threshold")
    if cluster_fraction < config.min_cluster_fraction:
        reasons.append("cluster_fraction_below_threshold")
    if low_complexity_fraction > config.max_low_complexity_fraction:
        reasons.append("low_complexity_fraction_above_threshold")
    if out_of_domain_fraction > config.max_out_of_domain_fraction:
        reasons.append("predictor_out_of_domain_fraction_above_threshold")
    if hv_improvement < config.min_hypervolume_improvement:
        reasons.append("hypervolume_improvement_below_threshold")
    if any(not is_standard_sequence(sequence) for sequence in normalized):
        reasons.append("noncanonical_sequence")
    return VAEUpdateDecision(
        not reasons,
        tuple(reasons),
        metrics,
        qualified_indices=qualified_indices,
    )


def sample_uniref_replay(
    csv_path: str | Path,
    count: int,
    *,
    sequence_column: str = "sequence",
    max_length: int = 60,
    seed: int = 23,
) -> list[str]:
    """Reservoir-sample valid UniRef crops without loading the 4.5M rows."""

    if count <= 0:
        return []
    rng = np.random.default_rng(seed)
    reservoir: list[str] = []
    eligible = 0
    with Path(csv_path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if sequence_column not in (reader.fieldnames or []):
            raise ValueError(
                f"Column {sequence_column!r} was not found in {csv_path}."
            )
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


def _generation_metrics(
    decoder,
    *,
    latent_dim: int,
    lengths: np.ndarray,
    sample_count: int,
    temperature: float,
    seed: int,
) -> dict[str, float]:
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
    return {
        "unique_fraction": len(set(sequences)) / max(len(sequences), 1),
        "low_complexity_fraction": float(
            np.mean([low_complexity_penalty(sequence) > 0.65 for sequence in sequences])
        ),
        "mean_length": float(np.mean([len(sequence) for sequence in sequences])),
    }


def update_vae(
    encoder_path: str | Path,
    decoder_path: str | Path,
    elite_sequences: Sequence[str],
    replay_sequences: Sequence[str],
    output_dir: str | Path,
    *,
    config: VAEUpdateConfig | None = None,
) -> VAEUpdateResult:
    """Conservatively update both VAE halves and reject a degraded checkpoint.

    Input checkpoints are never overwritten.  Even a rejected candidate remains
    in ``output_dir`` with metadata explaining why it was not promoted.
    """

    config = config or VAEUpdateConfig()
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
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency failure
        raise ModuleNotFoundError("TensorFlow is required for VAE updates.") from exc
    from .seq_vae import Sampling, SequenceVAE

    # Hold out unique UniRef sequences before any with-replacement training
    # sampling. Splitting sampled rows would leak duplicate sequences into both
    # train and validation and make the reconstruction gate optimistic.
    elite_set = set(elites)
    independent_replay = [sequence for sequence in replay if sequence not in elite_set]
    if len(independent_replay) < 2:
        raise ValueError(
            "At least two unique UniRef replay sequences disjoint from the elites "
            "are required for an independent VAE update validation split."
        )

    rng = np.random.default_rng(config.seed)
    total = max(config.min_training_size, math.ceil(len(elites) / config.elite_fraction))
    desired_validation = max(1, int(round(total * config.validation_fraction)))
    if len(independent_replay) <= desired_validation:
        raise ValueError(
            f"Independent UniRef replay pool has {len(independent_replay)} unique "
            f"sequences, but this update requires {desired_validation} validation "
            "sequences plus at least one disjoint training replay sequence."
        )
    validation_count = desired_validation
    replay_order = rng.permutation(len(independent_replay))
    validation_sequences = [
        independent_replay[index] for index in replay_order[:validation_count]
    ]
    training_replay_pool = [
        independent_replay[index] for index in replay_order[validation_count:]
    ]

    elite_count = max(1, min(total - 1, int(round(total * config.elite_fraction))))
    replay_count = total - elite_count
    elite_training = rng.choice(elites, size=elite_count, replace=True).tolist()
    replay_training = rng.choice(
        training_replay_pool, size=replay_count, replace=True
    ).tolist()
    training_sequences = elite_training + replay_training
    rng.shuffle(training_sequences)
    train_tokens = encode_sequences(training_sequences, max_length=config.max_length)
    validation_tokens = encode_sequences(
        validation_sequences, max_length=config.max_length
    )

    set_global_determinism(config.seed, tf)
    encoder = keras.models.load_model(
        encoder_path, custom_objects={"Sampling": Sampling}, compile=False
    )
    decoder = keras.models.load_model(decoder_path, compile=False)
    latent_dim = int(encoder.output_shape[0][-1])
    decoder_length = int(decoder.output_shape[1])
    if decoder_length != config.max_length:
        raise ValueError(
            f"VAE decoder length {decoder_length} does not match update max_length "
            f"{config.max_length}."
        )
    old_reconstruction = _reconstruction_loss(encoder, decoder, validation_tokens)
    length_pool = np.asarray([len(sequence) for sequence in elites + replay], dtype=np.int32)
    old_generation = _generation_metrics(
        decoder,
        latent_dim=latent_dim,
        lengths=length_pool,
        sample_count=config.diagnostic_samples,
        temperature=config.temperature,
        seed=config.seed,
    )

    vae = SequenceVAE(encoder, decoder, beta=config.beta, name="sequence_vae_update")
    vae.compile(optimizer=keras.optimizers.Adam(config.learning_rate))
    history = vae.fit(
        train_tokens,
        validation_data=validation_tokens,
        epochs=config.epochs,
        batch_size=config.batch_size,
        shuffle=True,
        verbose=0,
    )
    new_reconstruction = _reconstruction_loss(encoder, decoder, validation_tokens)
    new_generation = _generation_metrics(
        decoder,
        latent_dim=latent_dim,
        lengths=length_pool,
        sample_count=config.diagnostic_samples,
        temperature=config.temperature,
        seed=config.seed,
    )
    reasons: list[str] = []
    if not np.isfinite(new_reconstruction):
        reasons.append("nonfinite_reconstruction_loss")
    elif new_reconstruction > old_reconstruction * (
        1.0 + config.max_reconstruction_degradation
    ):
        reasons.append("reconstruction_loss_degraded")
    if new_generation["unique_fraction"] < (
        old_generation["unique_fraction"] - config.max_unique_fraction_degradation
    ):
        reasons.append("prior_unique_fraction_degraded")
    if new_generation["low_complexity_fraction"] > (
        old_generation["low_complexity_fraction"] + config.max_low_complexity_increase
    ):
        reasons.append("prior_low_complexity_increased")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_encoder = output_dir / "encoder.keras"
    output_decoder = output_dir / "decoder.keras"
    encoder.save(output_encoder)
    decoder.save(output_decoder)
    metrics: dict[str, float | int | bool] = {
        "accepted": not reasons,
        "training_examples": len(train_tokens),
        "validation_examples": len(validation_tokens),
        "unique_validation_sequences": len(set(validation_sequences)),
        "validation_training_sequence_overlap": len(
            set(validation_sequences).intersection(training_sequences)
        ),
        "unique_elites": len(elites),
        "elite_training_fraction": elite_count / total,
        "epochs_completed": len(history.history.get("loss", [])),
        "old_reconstruction_loss": old_reconstruction,
        "new_reconstruction_loss": new_reconstruction,
        "old_unique_fraction": old_generation["unique_fraction"],
        "new_unique_fraction": new_generation["unique_fraction"],
        "old_low_complexity_fraction": old_generation["low_complexity_fraction"],
        "new_low_complexity_fraction": new_generation["low_complexity_fraction"],
    }
    metadata = {
        "config": asdict(config),
        "source_encoder": str(encoder_path.resolve()),
        "source_decoder": str(decoder_path.resolve()),
        "metrics": metrics,
        "reasons": reasons,
    }
    with (output_dir / "update_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    return VAEUpdateResult(
        accepted=not reasons,
        encoder_path=str(output_encoder),
        decoder_path=str(output_decoder),
        output_dir=str(output_dir),
        metrics=metrics,
        reasons=tuple(reasons),
    )


__all__ = [
    "VAEPromotionDecision",
    "VAEPromotionGateConfig",
    "VAEUpdateConfig",
    "VAEUpdateDecision",
    "VAEUpdateGateConfig",
    "VAEUpdateResult",
    "absolute_quality_mask",
    "assess_vae_promotion",
    "assess_vae_update",
    "sample_uniref_replay",
    "summarize_proposal_quality",
    "update_vae",
]
