"""Select Pareto elites and apply a small property-aware VAE update."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..reproducibility import set_global_determinism
from ..sequence.fasta_utils import (
    encode_sequences,
    is_standard_sequence,
    normalize_sequence,
)
from ..sequence.peptide_features import low_complexity_penalty
from .decoder_utils import sample_decoder
from .tchebycheff import (
    TchebycheffConfig,
    preference_tensor,
    property_loss_from_logits,
)


@dataclass(frozen=True)
class EliteSelectionConfig:
    """Define one broad, diverse MIC/HC50 Pareto elite set."""

    min_pareto_size: int = 12
    min_elite_size: int = 12
    min_elite_fraction: float = 0.30
    max_robust_broad_log10_mic: float = math.log10(16.0)
    max_broad_log10_mic_uncertainty: float | None = None
    min_robust_hc50_um: float = 100.0
    max_mic_ood_penalty: float | None = 0.25
    max_hc50_ood_penalty: float | None = 0.25
    near_log10_mic_margin: float = 0.25
    near_log10_hc50_margin: float = 0.30
    min_unique_fraction: float = 0.80
    min_median_edit_distance: float = 0.20
    min_cluster_fraction: float = 0.25
    cluster_identity_threshold: float = 0.80
    min_hypervolume_improvement: float = 0.0
    max_low_complexity_fraction: float = 0.10

    def __post_init__(self) -> None:
        if self.min_pareto_size < 1 or self.min_elite_size < 1:
            raise ValueError("Pareto and elite set sizes must be positive.")
        for name in (
            "min_elite_fraction",
            "min_unique_fraction",
            "min_median_edit_distance",
            "min_cluster_fraction",
            "cluster_identity_threshold",
            "max_low_complexity_fraction",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1].")
        for name in ("near_log10_mic_margin", "near_log10_hc50_margin"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if not math.isfinite(self.min_hypervolume_improvement):
            raise ValueError("min_hypervolume_improvement must be finite.")
        if not math.isfinite(self.max_robust_broad_log10_mic):
            raise ValueError("max_robust_broad_log10_mic must be finite.")
        if self.max_broad_log10_mic_uncertainty is not None and (
            not math.isfinite(self.max_broad_log10_mic_uncertainty)
            or self.max_broad_log10_mic_uncertainty < 0.0
        ):
            raise ValueError(
                "max_broad_log10_mic_uncertainty must be finite and non-negative."
            )
        for name in ("max_mic_ood_penalty", "max_hc50_ood_penalty"):
            value = getattr(self, name)
            if value is not None and (
                not math.isfinite(value) or value < 0.0
            ):
                raise ValueError(
                    f"{name} must be finite and non-negative when set."
                )
        if (
            not math.isfinite(self.min_robust_hc50_um)
            or self.min_robust_hc50_um <= 0.0
        ):
            raise ValueError("min_robust_hc50_um must be positive and finite.")


@dataclass(frozen=True)
class VAEUpdateConfig:
    """Small update using reconstruction, KL and Tchebycheff property loss."""

    max_length: int = 60
    beta: float = 0.05
    property_loss_weight: float = 0.10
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
    min_kl_per_dimension: float = 1e-4
    show_progress: bool = True

    def __post_init__(self) -> None:
        for name in ("max_length", "epochs", "batch_size", "min_training_size"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive.")
        if self.diagnostic_samples < 1:
            raise ValueError("diagnostic_samples must be positive.")
        for name in ("beta", "property_loss_weight", "min_kl_per_dimension"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        for name in ("learning_rate", "gradient_clip_norm", "temperature"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite.")
        if not 0.0 < self.elite_fraction < 1.0:
            raise ValueError("elite_fraction must be strictly between zero and one.")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be strictly between zero and one.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer.")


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
    output_dir: str
    metrics: dict[str, object]
    reasons: tuple[str, ...] = field(default_factory=tuple)


def _validated_objectives(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} must have shape [N, 2].")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains a non-finite value.")
    return array


def elite_quality_mask(
    objectives: np.ndarray,
    config: EliteSelectionConfig | None = None,
    *,
    records: Sequence[Mapping[str, object]] | None = None,
) -> np.ndarray:
    """Select candidates using pessimistic physical predictions when available."""

    config = config or EliteSelectionConfig()
    values = _validated_objectives(objectives, "objectives")
    if records is not None:
        if len(records) != len(values):
            raise ValueError("records must have one entry per objective row.")
        robust_values: list[tuple[float, float]] = []
        for record in records:
            try:
                mic = float(record["robust_broad_log10_mic"])
                negative_hc50 = -float(record["robust_log10_hc50"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Elite records require robust MIC and HC50 predictions."
                ) from exc
            robust_values.append((mic, negative_hc50))
        values = _validated_objectives(
            np.asarray(robust_values, dtype=np.float64),
            "robust_record_values",
        )
    thresholds = np.asarray(
        [
            config.max_robust_broad_log10_mic,
            -math.log10(config.min_robust_hc50_um),
        ],
        dtype=np.float64,
    )
    margins = np.asarray(
        [config.near_log10_mic_margin, config.near_log10_hc50_margin],
        dtype=np.float64,
    )
    passed = values <= thresholds
    near = values <= (thresholds + margins)
    return np.all(near, axis=1) & np.any(passed, axis=1)


def mic_uncertainty_quality_mask(
    records: Sequence[Mapping[str, object]],
    config: EliteSelectionConfig | None = None,
) -> np.ndarray:
    """Return whether each candidate has acceptable MIC ensemble uncertainty."""

    config = config or EliteSelectionConfig()
    threshold = config.max_broad_log10_mic_uncertainty
    if threshold is None:
        return np.ones(len(records), dtype=bool)
    mask = np.zeros(len(records), dtype=bool)
    for index, record in enumerate(records):
        value = record.get("broad_log10_mic_uncertainty")
        try:
            uncertainty = float(value)
        except (TypeError, ValueError):
            continue
        mask[index] = bool(
            math.isfinite(uncertainty)
            and 0.0 <= uncertainty <= threshold
        )
    return mask


def ood_quality_mask(
    records: Sequence[Mapping[str, object]],
    config: EliteSelectionConfig | None = None,
) -> np.ndarray:
    """Return whether each candidate remains close enough to labeled data."""

    config = config or EliteSelectionConfig()
    thresholds = (
        ("mic_ood_penalty", config.max_mic_ood_penalty),
        ("hc50_ood_penalty", config.max_hc50_ood_penalty),
    )
    mask = np.ones(len(records), dtype=bool)
    for field_name, threshold in thresholds:
        if threshold is None:
            continue
        property_mask = np.zeros(len(records), dtype=bool)
        for index, record in enumerate(records):
            try:
                penalty = float(record[field_name])
            except (KeyError, TypeError, ValueError):
                continue
            property_mask[index] = bool(
                math.isfinite(penalty)
                and 0.0 <= penalty <= threshold
            )
        mask &= property_mask
    return mask


def elite_candidate_mask(
    objectives: np.ndarray,
    records: Sequence[Mapping[str, object]] | None = None,
    config: EliteSelectionConfig | None = None,
) -> np.ndarray:
    """Combine the two-property elite rule with optional uncertainty filtering."""

    config = config or EliteSelectionConfig()
    values = _validated_objectives(objectives, "objectives")
    aligned_records: Sequence[Mapping[str, object]] = (
        tuple({} for _ in range(len(values))) if records is None else records
    )
    if len(aligned_records) != len(values):
        raise ValueError("records must have one entry per objective row.")
    quality_mask = elite_quality_mask(
        values,
        config,
        records=aligned_records if records is not None else None,
    ) & mic_uncertainty_quality_mask(
        aligned_records, config
    )
    if records is not None:
        quality_mask &= ood_quality_mask(aligned_records, config)
    return quality_mask


def summarize_proposal_quality(
    objectives: np.ndarray,
    feasible: Sequence[bool] | np.ndarray,
    config: EliteSelectionConfig | None = None,
    *,
    records: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, float | int]:
    values = _validated_objectives(objectives, "objectives")
    feasible_mask = np.asarray(feasible, dtype=bool)
    if feasible_mask.shape != (len(values),):
        raise ValueError("feasible must have one value per objective row.")
    target = feasible_mask & elite_candidate_mask(values, records, config)
    return {
        "proposal_count": len(values),
        "feasible_count": int(np.count_nonzero(feasible_mask)),
        "target_quality_count": int(np.count_nonzero(target)),
        "target_quality_fraction": (
            float(np.count_nonzero(target) / len(values)) if len(values) else 0.0
        ),
    }


def _normalized_edit_distance(left: str, right: str) -> float:
    if left == right:
        return 0.0
    if not left or not right:
        return 1.0
    if len(left) > len(right):
        left, right = right, left
    previous = list(range(len(left) + 1))
    for row, right_residue in enumerate(right, start=1):
        current = [row]
        for column, left_residue in enumerate(left, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_residue != right_residue),
                )
            )
        previous = current
    return previous[-1] / max(len(left), len(right))


def _cluster_count(sequences: Sequence[str], identity_threshold: float) -> int:
    representatives: list[str] = []
    for sequence in dict.fromkeys(sequences):
        if any(
            1.0 - _normalized_edit_distance(sequence, representative)
            >= identity_threshold
            for representative in representatives
        ):
            continue
        representatives.append(sequence)
    return len(representatives)


def sequence_set_metrics(
    sequences: Sequence[str],
    *,
    identity_threshold: float = 0.80,
    known_sequences: Sequence[str] = (),
) -> dict[str, float | int]:
    unique = list(dict.fromkeys(sequences))
    distances = [
        _normalized_edit_distance(unique[left], unique[right])
        for left in range(len(unique))
        for right in range(left + 1, len(unique))
    ]
    median_distance = float(np.median(distances)) if distances else 0.0
    cluster_count = _cluster_count(unique, identity_threshold)
    known = list(dict.fromkeys(known_sequences))
    novelty = 1.0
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


def _joint_hypervolumes(
    initial: np.ndarray,
    final: np.ndarray,
) -> tuple[float, float]:
    try:
        from pymoo.indicators.hv import HV
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError("pymoo is required for Pareto monitoring.") from exc
    combined = np.concatenate([initial, final], axis=0)
    lower = combined.min(axis=0)
    span = np.where(combined.max(axis=0) - lower > 1e-12, combined.max(axis=0) - lower, 1.0)
    reference = ((combined - lower) / span).max(axis=0) + 0.10
    indicator = HV(ref_point=reference)
    return (
        float(indicator((initial - lower) / span)),
        float(indicator((final - lower) / span)),
    )


def _relative_hypervolume_improvement(
    initial_objectives: np.ndarray,
    final_objectives: np.ndarray,
) -> tuple[float, float, float]:
    initial = _validated_objectives(initial_objectives, "initial_objectives")
    final = _validated_objectives(final_objectives, "final_objectives")
    if not len(initial) or not len(final):
        return 0.0, 0.0, -1.0
    initial_hv, final_hv = _joint_hypervolumes(initial, final)
    gain = (
        (final_hv - initial_hv) / initial_hv
        if initial_hv > 1e-12
        else (1.0 if final_hv > 1e-12 else 0.0)
    )
    return initial_hv, final_hv, float(gain)


def select_elite_sequences(
    initial_objectives: np.ndarray,
    pareto_objectives: np.ndarray,
    pareto_sequences: Sequence[str],
    *,
    pareto_records: Sequence[Mapping[str, object]] | None = None,
    config: EliteSelectionConfig | None = None,
) -> EliteSelectionDecision:
    """Select broad two-property elites and validate their diversity."""

    config = config or EliteSelectionConfig()
    normalized = [normalize_sequence(sequence) for sequence in pareto_sequences]
    values = _validated_objectives(pareto_objectives, "pareto_objectives")
    if len(values) != len(normalized):
        raise ValueError("pareto_objectives and pareto_sequences must align.")
    mask = elite_candidate_mask(values, pareto_records, config)
    uncertainty_mask = mic_uncertainty_quality_mask(
        tuple({} for _ in normalized) if pareto_records is None else pareto_records,
        config,
    )
    ood_mask = (
        np.ones(len(normalized), dtype=bool)
        if pareto_records is None
        else ood_quality_mask(pareto_records, config)
    )
    elite_indices = tuple(int(index) for index in np.flatnonzero(mask))
    elites = [normalized[index] for index in elite_indices]
    diversity = sequence_set_metrics(
        elites,
        identity_threshold=config.cluster_identity_threshold,
    )
    low_complexity_fraction = (
        float(np.mean([low_complexity_penalty(sequence) > 0.65 for sequence in elites]))
        if elites
        else 1.0
    )
    initial_hv, pareto_hv, hv_gain = _relative_hypervolume_improvement(
        initial_objectives,
        values,
    )
    elite_fraction = len(elites) / max(len(normalized), 1)
    metrics: dict[str, object] = {
        "pareto_size": len(normalized),
        "elite_size": len(elites),
        "elite_fraction": elite_fraction,
        "thresholds": {
            "max_robust_broad_log10_mic": config.max_robust_broad_log10_mic,
            "max_broad_log10_mic_uncertainty": (
                config.max_broad_log10_mic_uncertainty
            ),
            "min_robust_hc50_um": config.min_robust_hc50_um,
            "max_mic_ood_penalty": config.max_mic_ood_penalty,
            "max_hc50_ood_penalty": config.max_hc50_ood_penalty,
        },
        "mic_uncertainty_qualified_count": int(
            np.count_nonzero(uncertainty_mask)
        ),
        "support_region_qualified_count": int(np.count_nonzero(ood_mask)),
        "near_threshold_margins": {
            "robust_broad_log10_mic": config.near_log10_mic_margin,
            "robust_log10_hc50": config.near_log10_hc50_margin,
        },
        **diversity,
        "low_complexity_fraction": low_complexity_fraction,
        "initial_hypervolume": initial_hv,
        "pareto_hypervolume": pareto_hv,
        "relative_hypervolume_improvement": hv_gain,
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
    if hv_gain < config.min_hypervolume_improvement:
        reasons.append("hypervolume_improvement_below_threshold")
    if any(not is_standard_sequence(sequence) for sequence in elites):
        reasons.append("noncanonical_sequence")
    return EliteSelectionDecision(
        accepted=not reasons,
        reasons=tuple(reasons),
        metrics=metrics,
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
    """Reservoir-sample canonical UniRef crops without loading the full CSV."""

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
                continue
            index = int(rng.integers(0, eligible))
            if index < count:
                reservoir[index] = sequence
    if len(reservoir) < count:
        raise RuntimeError(
            f"Only {len(reservoir)} eligible UniRef sequences were available; "
            f"{count} were requested."
        )
    return reservoir


def _reconstruction_loss(encoder: object, decoder: object, tokens: np.ndarray) -> float:
    import tensorflow as tf

    z_mean, _, _ = encoder(tokens, training=False)
    logits = decoder(z_mean, training=False)
    mask = tf.cast(tf.not_equal(tokens, 0), tf.float32)
    per_token = tf.keras.losses.sparse_categorical_crossentropy(
        tokens,
        logits,
        from_logits=True,
    )
    return float((tf.reduce_sum(per_token * mask) / (tf.reduce_sum(mask) + 1e-6)).numpy())


def _mean_kl(encoder: object, tokens: np.ndarray) -> float:
    z_mean, z_log_var, _ = encoder.predict(tokens, verbose=0)
    values = -0.5 * np.sum(
        1.0 + z_log_var - np.square(z_mean) - np.exp(z_log_var),
        axis=1,
    )
    return float(np.mean(values))


def _generation_metrics(
    decoder: object,
    *,
    latent_dim: int,
    lengths: np.ndarray,
    sample_count: int,
    temperature: float,
    seed: int,
    elites: Sequence[str],
) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    latents = rng.normal(size=(sample_count, latent_dim)).astype(np.float32)
    sampled_lengths = rng.choice(lengths, size=sample_count, replace=True)
    sequences = sample_decoder(
        decoder,
        latents,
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


def _balanced_elite_sample(
    sequences: Sequence[str],
    count: int,
    rng: np.random.Generator,
) -> list[str]:
    values = list(dict.fromkeys(sequences))
    if not values:
        return []
    return rng.choice(values, size=count, replace=count > len(values)).tolist()


def update_vae(
    encoder_path: str | Path,
    decoder_path: str | Path,
    elite_sequences: Sequence[str],
    replay_sequences: Sequence[str],
    property_predictor: object,
    output_dir: str | Path,
    *,
    config: VAEUpdateConfig | None = None,
    guidance_config: TchebycheffConfig | None = None,
) -> VAEUpdateResult:
    """Update the current VAE without comparing it with the previous checkpoint."""

    import tensorflow as tf
    from tensorflow import keras

    from .seq_vae import kl_divergence, load_decoder, load_encoder, masked_sparse_ce

    config = config or VAEUpdateConfig()
    guidance = guidance_config or TchebycheffConfig()
    encoder_path = Path(encoder_path)
    decoder_path = Path(decoder_path)
    output_dir = Path(output_dir)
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
    independent_replay = [sequence for sequence in replay if sequence not in set(elites)]
    if len(independent_replay) < 2:
        raise ValueError("At least two replay sequences disjoint from elites are required.")

    rng = np.random.default_rng(config.seed)
    total = max(config.min_training_size, math.ceil(len(elites) / config.elite_fraction))
    validation_count = max(1, int(round(total * config.validation_fraction)))
    if len(independent_replay) <= validation_count:
        raise ValueError("The UniRef replay pool is too small for validation.")
    order = rng.permutation(len(independent_replay))
    validation_sequences = [
        independent_replay[int(index)] for index in order[:validation_count]
    ]
    replay_pool = [
        independent_replay[int(index)] for index in order[validation_count:]
    ]
    elite_count = max(1, min(total - 1, int(round(total * config.elite_fraction))))
    replay_count = total - elite_count
    training_sequences = [
        *_balanced_elite_sample(elites, elite_count, rng),
        *rng.choice(replay_pool, size=replay_count, replace=True).tolist(),
    ]
    property_mask = np.asarray(
        [True] * elite_count + [False] * replay_count,
        dtype=bool,
    )
    permutation = rng.permutation(total)
    training_sequences = [training_sequences[int(index)] for index in permutation]
    property_mask = property_mask[permutation]
    training_tokens = encode_sequences(training_sequences, max_length=config.max_length)
    validation_tokens = encode_sequences(
        validation_sequences,
        max_length=config.max_length,
    )

    set_global_determinism(config.seed, tf)
    encoder = load_encoder(str(encoder_path))
    decoder = load_decoder(str(decoder_path))
    latent_dim = int(encoder.output_shape[0][-1])
    if int(decoder.output_shape[1]) != config.max_length:
        raise ValueError("VAE Decoder length does not match vae_update.max_length.")
    if int(getattr(property_predictor, "max_length")) != config.max_length:
        raise ValueError("Property predictor and VAE must use the same max_length.")
    optimizer = keras.optimizers.Adam(config.learning_rate)
    history: list[dict[str, float | int]] = []
    batches_per_epoch = math.ceil(total / config.batch_size)
    for epoch in range(1, config.epochs + 1):
        epoch_order = rng.permutation(total)
        sums = {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0, "property": 0.0}
        progress = None
        if config.show_progress:
            progress = keras.utils.Progbar(
                batches_per_epoch,
                stateful_metrics=["loss", "property"],
            )
        for batch_number, start in enumerate(
            range(0, total, config.batch_size),
            start=1,
        ):
            indices = epoch_order[start : start + config.batch_size]
            tokens = tf.convert_to_tensor(training_tokens[indices], dtype=tf.int32)
            guided = tf.convert_to_tensor(property_mask[indices], dtype=tf.bool)
            with tf.GradientTape() as tape:
                z_mean, z_log_var, z = encoder(tokens, training=True)
                logits = decoder(z, training=True)
                reconstruction = masked_sparse_ce(tokens, logits)
                kl = kl_divergence(z_mean, z_log_var)
                guided_logits = tf.boolean_mask(logits, guided)
                guided_lengths = tf.boolean_mask(
                    tf.reduce_sum(tf.cast(tokens != 0, tf.int32), axis=1),
                    guided,
                )
                guided_count = int(tf.shape(guided_logits)[0].numpy())
                if guided_count:
                    preferences = preference_tensor(
                        guided_count,
                        guidance,
                        offset=(epoch - 1) * total + start,
                    )
                    property_loss, _ = property_loss_from_logits(
                        guided_logits,
                        guided_lengths,
                        property_predictor,
                        preferences,
                        guidance,
                    )
                else:
                    property_loss = tf.constant(0.0, dtype=tf.float32)
                loss = (
                    reconstruction
                    + config.beta * kl
                    + config.property_loss_weight * property_loss
                )
            weights = [*encoder.trainable_weights, *decoder.trainable_weights]
            gradients = tape.gradient(loss, weights)
            pairs = [
                (gradient, weight)
                for gradient, weight in zip(gradients, weights)
                if gradient is not None
            ]
            if not pairs:
                raise RuntimeError("VAE update produced no trainable gradient.")
            clipped, _ = tf.clip_by_global_norm(
                [gradient for gradient, _ in pairs],
                config.gradient_clip_norm,
            )
            optimizer.apply_gradients(zip(clipped, [weight for _, weight in pairs]))
            values = {
                "loss": float(loss.numpy()),
                "reconstruction": float(reconstruction.numpy()),
                "kl": float(kl.numpy()),
                "property": float(property_loss.numpy()),
            }
            if not all(math.isfinite(value) for value in values.values()):
                raise RuntimeError("VAE update produced a non-finite loss.")
            for name, value in values.items():
                sums[name] += value
            if progress is not None:
                progress.update(
                    batch_number,
                    values=[("loss", values["loss"]), ("property", values["property"])],
                )
        history.append(
            {
                "epoch": epoch,
                **{name: value / batches_per_epoch for name, value in sums.items()},
            }
        )

    reconstruction = _reconstruction_loss(encoder, decoder, validation_tokens)
    kl = _mean_kl(encoder, validation_tokens)
    reasons: list[str] = []
    if not math.isfinite(reconstruction):
        reasons.append("updated_reconstruction_loss_nonfinite")
    if not math.isfinite(kl):
        reasons.append("updated_latent_kl_nonfinite")
    elif kl / max(latent_dim, 1) < config.min_kl_per_dimension:
        reasons.append("latent_kl_below_minimum")
    length_pool = np.asarray(
        [len(sequence) for sequence in [*elites, *replay]],
        dtype=np.int32,
    )
    generation = _generation_metrics(
        decoder,
        latent_dim=latent_dim,
        lengths=length_pool,
        sample_count=config.diagnostic_samples,
        temperature=config.temperature,
        seed=config.seed,
        elites=elites,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_encoder = output_dir / "encoder.keras"
    output_decoder = output_dir / "decoder.keras"
    encoder.save(output_encoder)
    decoder.save(output_decoder)
    metrics: dict[str, object] = {
        "accepted": not reasons,
        "training_examples": total,
        "validation_examples": len(validation_sequences),
        "unique_elites": len(elites),
        "elite_training_fraction": elite_count / total,
        "uniref_replay_training_fraction": replay_count / total,
        "epochs_completed": len(history),
        "updated_reconstruction_loss": reconstruction,
        "updated_kl_loss": kl,
        "updated_generation": generation,
        "training_history": history,
    }
    metadata = {
        "config": asdict(config),
        "tchebycheff": asdict(guidance),
        "source_encoder": str(encoder_path.resolve()),
        "source_decoder": str(decoder_path.resolve()),
        "loss": (
            "reconstruction + beta * KL + property_loss_weight * "
            "smooth_Tchebycheff(robust_saturated_MIC, robust_saturated_HC50)"
        ),
        "property_loss_scope": "Pareto elite examples only",
        "uniref_replay_scope": "reconstruction and KL only",
        "model_adoption": "no old/new performance comparison; numerical and KL checks only",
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
        output_dir=str(output_dir),
        metrics=_json_safe(metrics),
        reasons=tuple(reasons),
    )


__all__ = [
    "EliteSelectionConfig",
    "EliteSelectionDecision",
    "VAEUpdateConfig",
    "VAEUpdateResult",
    "elite_candidate_mask",
    "elite_quality_mask",
    "mic_uncertainty_quality_mask",
    "ood_quality_mask",
    "sample_uniref_replay",
    "select_elite_sequences",
    "sequence_set_metrics",
    "summarize_proposal_quality",
    "update_vae",
]
