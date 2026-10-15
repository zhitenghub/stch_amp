"""Outer-cycle orchestration for short-peptide generation."""

from __future__ import annotations

import hashlib
import json
import math
import os
from time import perf_counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..config_io import load_config, resolve_path
from ..gen_iter import (
    _generate_vae_population_result,
    _flatten_record,
    _jsonable,
    _known_kwargs,
    _load_vae_models,
    _summarize_decoded_lengths,
    _write_candidate_csv,
    _write_all_candidates,
    _write_guidance_history,
    _write_json,
    _write_scored_batch,
    generate_fixed_vae_samples,
)
from ..predictors.property_model import (
    DifferentiablePropertyPredictor,
    RobustObjectiveConfig,
)
from ..reproducibility import configure_visible_gpus, set_global_determinism, training_strategy
from ..sequence.fasta_utils import (
    is_standard_sequence,
    normalize_sequence,
    write_fasta,
)
from ..sequence.sequence_constraints import ConstraintConfig
from ..vae.decoder_utils import DECODER_LENGTH_MODE
from ..vae.tchebycheff import TchebycheffConfig
from ..vae.vae_update import (
    EmpiricalActivityReplay,
    VAEUpdateConfig,
    VAEUpdateTrainer,
    load_empirical_activity_replay,
    sample_replay_sequences,
    update_vae,
)
from .candidate_evaluator import CandidateEvaluator
from .candidate_quality import CandidateQualityConfig
from .candidate_quality import mic_uncertainty_quality_mask, ood_quality_mask
from .candidate_selection import (
    COMPOSITION_CLUSTER_FEATURE_NAMES,
    CandidateArchive,
    CandidateGenerationConfig,
    CandidatePool,
    CandidateSelection,
    fit_composition_cluster_reference,
    sequence_composition_metrics,
    select_candidates,
    select_feedback_candidates,
    merge_feedback_pools,
    _DiversityIndex,
    _four_target_feedback_scores,
)
from .parallel_guidance import GuidanceWorker
from .progress import IterationStopConfig, assess_iteration_stop


@dataclass(frozen=True)
class FinalHarvestConfig:
    """One final candidate collection after normal outer-cycle convergence."""

    enabled: bool = False
    target_candidates: int = 5_000
    max_proposals: int = 30_000
    only_on_converged: bool = True
    automatic_global_selection: bool = True
    sampling_mode: str = "mixed"

    def __post_init__(self) -> None:
        if self.sampling_mode not in {"global", "mixed"}:
            raise ValueError("final_harvest.sampling_mode must be global or mixed.")
        if not isinstance(self.enabled, bool):
            raise TypeError("final_harvest.enabled must be a boolean.")
        if not isinstance(self.only_on_converged, bool):
            raise TypeError("final_harvest.only_on_converged must be a boolean.")
        if not isinstance(self.automatic_global_selection, bool):
            raise TypeError(
                "final_harvest.automatic_global_selection must be a boolean."
            )
        for name in ("target_candidates", "max_proposals"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"final_harvest.{name} must be a positive integer.")
        if self.max_proposals < self.target_candidates:
            raise ValueError(
                "final_harvest.max_proposals must be at least target_candidates."
            )


def _validate_decoder_length_mode(
    decoder_path: Path,
    *,
    metadata_path: Path | None = None,
    expected_training_max_length_limit: int | None = None,
) -> None:
    """Reject incompatible VAE checkpoints before generation starts."""

    metadata_path = metadata_path or decoder_path.parent / "vae_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            "VAE metadata is required for learned-length generation: "
            f"{metadata_path}. Rerun the VAE pretraining stage."
        )
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    observed = metadata.get("decoder_length_mode")
    if observed != DECODER_LENGTH_MODE:
        raise ValueError(
            "The VAE checkpoint was not trained for learned terminal lengths. "
            "Rerun the VAE pretraining stage before generation."
        )
    if expected_training_max_length_limit is not None:
        observed_training_limit = metadata.get(
            "training_sequence_max_length_limit"
        )
        if observed_training_limit != expected_training_max_length_limit:
            raise ValueError(
                "The VAE checkpoint was not pretrained on the configured feedback "
                f"domain (expected a {expected_training_max_length_limit} aa "
                f"training limit, observed {observed_training_limit!r}). Rerun "
                "VAE pretraining."
            )


def _next_proposal_batch_size(
    generated_count: int,
    config: CandidateGenerationConfig,
) -> int:
    """Return the exact next batch size within one cycle's proposal budget."""

    if generated_count < 0 or generated_count > config.max_proposals:
        raise ValueError("generated_count is outside the proposal budget.")
    return min(
        config.proposal_batch_size,
        config.max_proposals - generated_count,
    )


def _feedback_selection_due(
    feasible_count: int,
    batch_count: int,
    last_selection_batch: int,
    generated_count: int,
    config: CandidateGenerationConfig,
) -> bool:
    """Rank after enough unique feasible candidates, then periodically or at budget."""
    return bool(
        feasible_count >= config.min_feasible_before_selection
        and (
            last_selection_batch == 0
            or batch_count - last_selection_batch >= config.feedback_selection_interval_batches
            or generated_count >= config.max_proposals
        )
    )


def _should_generate_more(
    generated_count: int,
    selected_count: int,
    config: CandidateGenerationConfig,
) -> bool:
    """Return whether a cycle still needs proposals within its fixed budget."""

    if generated_count < 0 or generated_count > config.max_proposals:
        raise ValueError("generated_count is outside the proposal budget.")
    if selected_count < 0:
        raise ValueError("selected_count cannot be negative.")
    return bool(
        generated_count < config.max_proposals
        and (
            generated_count < config.min_proposals_before_stop
            or selected_count < config.target_selected
        )
    )


def _monitor_tchebycheff_metrics(
    objectives: np.ndarray,
    feasible: Sequence[bool] | np.ndarray,
    config: TchebycheffConfig,
    *,
    monitor_mode: str = "legacy",
) -> dict[str, object]:
    """Summarize fixed VAE samples using the configured monitor population."""

    values = np.asarray(objectives, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not len(values):
        raise ValueError("Monitor objectives must have non-empty shape [N, 2].")
    if not np.all(np.isfinite(values)):
        raise ValueError("Monitor objectives contain a non-finite value.")
    feasible_mask = np.asarray(feasible, dtype=bool)
    if feasible_mask.shape != (len(values),):
        raise ValueError("Monitor feasible mask must have shape [N].")
    if monitor_mode not in {"legacy", "whole_batch"}:
        raise ValueError("monitor_mode must be legacy or whole_batch.")

    vectors = np.asarray(config.preference_vectors, dtype=np.float64)
    ideal = np.asarray(config.ideal_point, dtype=np.float64)
    temperature = float(config.smooth_temperature)
    if monitor_mode == "whole_batch":
        scaled = vectors[None, None, :, :] * (
            values[:, None, None, :] - ideal[None, None, None, :]
        )
        normalized = scaled / temperature
        maxima = np.max(normalized, axis=3, keepdims=True)
        scores = temperature * (
            maxima[:, :, :, 0]
            + np.log(np.sum(np.exp(normalized - maxima), axis=3))
        )
        per_row_loss = np.mean(scores, axis=2)
        mean_row_loss = np.mean(per_row_loss, axis=1)
        utility = np.where(feasible_mask, np.exp(-mean_row_loss), 0.0)
        loss = 1.0 - float(np.mean(utility))
        mean_objectives = (
            np.mean(values[feasible_mask], axis=0)
            if np.any(feasible_mask) else (None, None)
        )
        return {
            "monitor_scope": "whole_fixed_decoder_batch",
            "monitor_mode": monitor_mode,
            "monitor_sample_count": int(len(values)),
            "monitor_scored_sample_count": int(np.count_nonzero(feasible_mask)),
            "monitor_tchebycheff_loss": loss,
            "monitor_utility_mean": float(np.mean(utility)),
            "monitor_mean_mic_objective": (
                None if mean_objectives[0] is None else float(mean_objectives[0])
            ),
            "monitor_mean_hc50_objective": (
                None if mean_objectives[1] is None else float(mean_objectives[1])
            ),
        }
    property_values = values[feasible_mask]
    if not len(property_values):
        raise ValueError(
            "Monitor has no basic-feasible samples with property predictions."
        )

    scaled = vectors[None, :, :] * (
        property_values[:, None, :] - ideal[None, None, :]
    )
    normalized = scaled / temperature
    maxima = np.max(normalized, axis=2, keepdims=True)
    scores = temperature * (
        maxima[:, :, 0]
        + np.log(np.sum(np.exp(normalized - maxima), axis=2))
    )
    losses_by_preference = np.mean(scores, axis=0)
    mean_objectives = np.mean(property_values, axis=0)
    return {
        "monitor_scope": "basic_feasible_fixed_decoder_samples",
        "monitor_mode": monitor_mode,
        "monitor_scored_sample_count": int(len(property_values)),
        "monitor_tchebycheff_loss": float(np.mean(losses_by_preference)),
        "monitor_tchebycheff_loss_by_preference": [
            float(value) for value in losses_by_preference
        ],
        "monitor_mean_mic_objective": float(mean_objectives[0]),
        "monitor_mean_hc50_objective": float(mean_objectives[1]),
    }


def _strict_monitor_metrics(batch: object, quality: CandidateQualityConfig) -> dict[str, object]:
    records = tuple(_flatten_record(record) for record in batch.records)
    basic = np.asarray(batch.feasible, dtype=bool)
    safe = basic & mic_uncertainty_quality_mask(records, quality) & ood_quality_mask(records, quality)
    species_rates: dict[str, float] = {}
    prediction_components: dict[str, dict[str, float | int | None]] = {}
    joint = safe.copy()
    for species in ("Staphylococcus aureus", "Escherichia coli", "Pseudomonas aeruginosa"):
        values = np.asarray([float(record.get(f"robust_log10_MIC_{species}", math.inf)) for record in records])
        passed = safe & (values <= 1.0)
        species_rates[species] = float(np.mean(passed))
        joint &= passed
        components = np.asarray([
            [float(record.get(f"{prefix}_{species}", math.nan))
             for prefix in ("log10_MIC_uM", "std_log10_MIC", "robust_log10_MIC")]
            for record in records
        ]).reshape(-1, 3)
        scored = basic & np.isfinite(components).all(axis=1)
        prediction_components[species] = {"basic_scored_count": int(scored.sum())}
        for column, name in enumerate(("mean_log10_mic", "mean_uncertainty_log10_mic", "mean_robust_log10_mic")):
            prediction_components[species][name] = (
                float(components[scored, column].mean()) if scored.any() else None
            )
    hc = np.asarray([float(record.get("robust_log10_hc50", -math.inf)) for record in records])
    joint &= hc >= 2.0
    return {"strict_species_mic_pass_fraction": species_rates,
            "strict_four_target_joint_fraction": float(np.mean(joint)),
            "basic_feasible_fraction": float(np.mean(basic)),
            "whole_batch_unique_fraction": len(set(batch.sequences)) / len(batch.sequences),
            "mic_prediction_components_by_species": prediction_components,
            "mic_components_population": "basic-feasible scored samples; compare counts before interpreting changes"}


def _updated_monitor_decision(
    objectives: np.ndarray, feasible: Sequence[bool] | np.ndarray,
    *, previous_loss: float, guidance: TchebycheffConfig,
    stopping: IterationStopConfig,
) -> tuple[bool, dict[str, object]]:
    """Accept a numerically valid update only for sufficient fixed STCH improvement."""
    if not np.all(np.isfinite(objectives)):
        return False, {"monitor_rejection": "non_finite_monitor_objectives"}
    if not np.any(feasible) and stopping.monitor_mode == "legacy":
        return False, {"monitor_rejection": "no_finite_feasible_monitor_samples"}
    metrics = _monitor_tchebycheff_metrics(
        objectives, feasible, guidance, monitor_mode=stopping.monitor_mode,
    )
    decrease = previous_loss - float(metrics["monitor_tchebycheff_loss"])
    return (
        decrease + 1e-12 >= stopping.min_tchebycheff_loss_decrease,
        {"post_update_monitor": metrics, "monitor_loss_decrease": decrease},
    )


def _annotate_selection(
    selection: CandidateSelection,
    *,
    cycle: int,
    preferences: Sequence[Sequence[float]],
    selected_for_vae_update: bool,
) -> CandidateSelection:
    records: list[dict[str, object]] = []
    for index, record in enumerate(selection.records):
        preference = int(selection.preference_indices[index])
        annotated = dict(record)
        annotated.update(
            {
                "selected_for_vae_update": selected_for_vae_update,
                "source_cycle": annotated.get("source_cycle", cycle),
                "feedback_cycle": cycle,
                "tchebycheff_preference_index": preference,
                "tchebycheff_preference_weights": list(preferences[preference]),
                "tchebycheff_score": float(selection.scores[index]),
            }
        )
        records.append(annotated)
    return CandidateSelection(
        selection.sequences,
        selection.objectives,
        tuple(records),
        selection.preference_indices,
        selection.scores,
        dict(selection.metrics),
    )


def _write_selected_candidates(
    cycle_dir: Path,
    selection: CandidateSelection,
) -> None:
    _write_candidate_selection(
        cycle_dir,
        selection,
        stem="update_candidates",
        fasta_prefix="update_candidate",
    )


def _split_feedback_sources(selection: CandidateSelection) -> tuple[CandidateSelection, CandidateSelection]:
    """Keep the selected current/history partition without re-ranking or sampling."""
    parts = []
    for source in ("current", "historical"):
        indices = np.asarray([
            i for i, record in enumerate(selection.records) if record["feedback_source"] == source
        ], dtype=np.int32)
        parts.append(CandidateSelection(
            tuple(selection.sequences[i] for i in indices), selection.objectives[indices],
            tuple(selection.records[i] for i in indices), selection.preference_indices[indices],
            selection.scores[indices], {"selected_count": len(indices), "feedback_source": source},
        ))
    return parts[0], parts[1]


def _generated_validation_candidates(
    pool: CandidatePool, *, excluded_sequences: set[str], count: int, seed: int,
) -> tuple[str, ...]:
    """Reserve additional generated candidates; never subtract from the training quota."""
    sequences, _, records, _, _ = pool.arrays()
    eligible = [s for s, record in zip(sequences, records)
                if s not in excluded_sequences and record.get("basic_feasible", False)]
    if len(eligible) < count:
        raise ValueError(f"Need {count} independent generated validation candidates; only {len(eligible)} available.")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(eligible), size=count, replace=False)
    return tuple(eligible[int(i)] for i in indices)


def _file_sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest for reproducibility metadata."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_dbaasp_composition_reference(
    path: Path,
    *,
    minimum_length: int,
    maximum_length: int,
) -> tuple[tuple[str, ...], dict[str, object]]:
    """Load unmodified, linear, canonical DBAASP peptides with target data."""

    if not path.is_file():
        raise FileNotFoundError(f"DBAASP composition reference was not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid DBAASP JSON in {path}: {error}") from error
    if not isinstance(value, list):
        raise ValueError(f"DBAASP reference must be a JSON list: {path}")

    rejected: dict[str, int] = {}
    accepted: list[str] = []

    def reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    for record in value:
        if not isinstance(record, dict):
            reject("invalid_record")
            continue
        raw_sequence = record.get("sequence")
        if not isinstance(raw_sequence, str) or not raw_sequence:
            reject("missing_sequence")
            continue
        sequence = normalize_sequence(raw_sequence)
        if sequence != raw_sequence or not is_standard_sequence(sequence):
            reject("noncanonical_sequence")
            continue
        if not minimum_length <= len(sequence) <= maximum_length:
            reject("outside_length_range")
            continue
        if record.get("nterminal") is not None:
            reject("nterminal_modification")
            continue
        if record.get("cterminal") is not None:
            reject("cterminal_modification")
            continue
        if record.get("bonds") != []:
            reject("bonded_or_invalid_bonds")
            continue
        targets = record.get("targets")
        if not isinstance(targets, dict) or not targets:
            reject("missing_target_activity")
            continue
        accepted.append(sequence)

    unique_sequences = tuple(sorted(set(accepted)))
    if not unique_sequences:
        raise ValueError(
            "DBAASP composition reference contains no eligible sequence."
        )
    report: dict[str, object] = {
        "input_records": len(value),
        "accepted_records": len(accepted),
        "unique_sequences": len(unique_sequences),
        "duplicate_sequences": len(accepted) - len(unique_sequences),
        "rejected_records": len(value) - len(accepted),
        "rejection_reasons": dict(sorted(rejected.items())),
        "minimum_length": minimum_length,
        "maximum_length": maximum_length,
        "requires_unmodified_termini": True,
        "requires_no_bonds": True,
        "requires_target_activity": True,
    }
    return unique_sequences, report


def _write_candidate_selection(
    cycle_dir: Path,
    selection: CandidateSelection,
    *,
    stem: str,
    fasta_prefix: str,
) -> None:
    violations = np.asarray(
        [
            float(record.get("constraint_violation", 0.0))
            for record in selection.records
        ],
        dtype=np.float64,
    )
    _write_candidate_csv(
        cycle_dir / f"{stem}.csv",
        selection.sequences,
        selection.objectives,
        violations,
        selection.records,
    )
    write_fasta(
        (
            (f"{fasta_prefix}_{index + 1:05d}", sequence)
            for index, sequence in enumerate(selection.sequences)
        ),
        cycle_dir / f"{stem}.fasta",
    )


def _build_property_predictor(
    base_dir: Path,
    predictor_config: Mapping[str, Any],
    objective_config: RobustObjectiveConfig,
) -> DifferentiablePropertyPredictor:
    prott5_options = {key: predictor_config[key] for key in
                     ("prott5_microbatch", "prott5_dtype", "prott5_matmul_precision") if key in predictor_config}
    primary = DifferentiablePropertyPredictor(
        **prott5_options,
        backend=str(predictor_config.get("backend", "measured")),
        mic_model_paths=[
            resolve_path(base_dir, path)
            for path in predictor_config["mic_model_paths"]
        ],
        mic_metadata_path=resolve_path(
            base_dir,
            predictor_config["mic_metadata_path"],
        ),
        hc50_model_paths=[
            resolve_path(base_dir, path)
            for path in predictor_config["hc50_model_paths"]
        ],
        hc50_metadata_path=resolve_path(
            base_dir,
            predictor_config["hc50_metadata_path"],
        ),
        support_path=resolve_path(base_dir, predictor_config["support_path"]),
        objective_config=objective_config,
    )
    return primary


def _write_pool(
    cycle_dir: Path,
    pool: CandidatePool,
) -> None:
    sequences, objectives, records, _, _ = pool.arrays()
    violations = np.asarray(
        [
            float(record.get("constraint_violation", 0.0))
            for record in records
        ],
        dtype=np.float64,
    )
    _write_candidate_csv(
        cycle_dir / "generated_candidates_scored.csv",
        sequences,
        objectives,
        violations,
        records,
    )


def _choose_latent_centres(
    selection: CandidateSelection,
    *,
    cycle: int,
    count: int,
    preference_count: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Choose composition-prioritized centres evenly across preferences."""

    if count < 1:
        raise ValueError("count must be positive.")
    if preference_count < 1:
        raise ValueError("preference_count must be positive.")
    selected_count = min(len(selection.sequences), count)
    if selected_count < 1:
        return (), ()
    preferences = np.asarray(selection.preference_indices, dtype=np.int32)
    if np.any(preferences < 0) or np.any(preferences >= preference_count):
        raise ValueError("Latent-centre preference index is outside range.")
    per_preference, remainder = divmod(selected_count, preference_count)
    indices: list[int] = []
    selected_indices: set[int] = set()
    for preference in range(preference_count):
        source = np.flatnonzero(preferences == preference)
        quota = per_preference + (preference < remainder)
        for index in source[:quota]:
            value = int(index)
            indices.append(value)
            selected_indices.add(value)
    while len(indices) < selected_count:
        progressed = False
        for preference in range(preference_count):
            source = np.flatnonzero(preferences == preference)
            for index in source:
                value = int(index)
                if value in selected_indices:
                    continue
                indices.append(value)
                selected_indices.add(value)
                progressed = True
                break
            if len(indices) >= selected_count:
                break
        if not progressed:
            raise RuntimeError("Unable to fill the latent-centre selection.")
    sequences = tuple(
        selection.sequences[index]
        for index in indices
    )
    origins = tuple(
        f"cycle={cycle}:candidate={index}"
        for index in indices
    )
    return sequences, origins


def _final_harvest_should_run(
    config: FinalHarvestConfig,
    *,
    stop_reason: str | None,
) -> bool:
    """Return whether the configured terminal collection is applicable."""

    return bool(
        config.enabled
        and (not config.only_on_converged or stop_reason == "converged")
    )


def _select_final_harvest_centres(
    feedback_path: Path,
    *,
    cycle: int,
    count: int,
    quality_config: CandidateQualityConfig,
    similarity_threshold: float,
) -> pd.DataFrame:
    """Rank best-checkpoint feedback by internal robust four-target scores."""

    if count < 1:
        raise ValueError("Final-harvest latent_center_count must be positive.")
    feedback = pd.read_csv(feedback_path)
    if "sequence" not in feedback or feedback.empty:
        raise ValueError(f"No feedback sequences in {feedback_path}.")
    cycle_column = "feedback_cycle" if "feedback_cycle" in feedback else "source_cycle"
    if cycle_column in feedback and not (feedback[cycle_column] == cycle).all():
        raise ValueError("Feedback source_cycle/feedback_cycle does not match the best checkpoint.")
    feedback["sequence"] = feedback["sequence"].map(normalize_sequence)
    records = feedback.to_dict("records")
    scores = _four_target_feedback_scores(records, quality_config)
    diversity = _DiversityIndex(similarity_threshold)
    indices: list[int] = []
    for index in np.argsort(scores, kind="stable"):
        if not np.isfinite(scores[index]):
            continue
        record = records[index]
        sequence = str(record["sequence"])
        if not record.get("basic_feasible", False) or not is_standard_sequence(sequence):
            continue
        if not diversity.accepts(sequence):
            continue
        diversity.add(sequence)
        indices.append(int(index))
        if len(indices) == count:
            break
    if not indices:
        raise ValueError("No reliable, diverse internal-predictor feedback centres.")
    centres = feedback.iloc[indices].copy()
    centres["harvest_center_score"] = scores[indices]
    centres["latent_origin_id"] = [
        f"cycle={cycle}:candidate={index}" for index in indices
    ]
    return centres


def _collect_final_harvest(
    *,
    output_dir: Path,
    config: FinalHarvestConfig,
    generation_config: CandidateGenerationConfig,
    guidance_config: TchebycheffConfig,
    update_config: VAEUpdateConfig,
    vae_config: Mapping[str, object],
    encoder_path: Path,
    decoder_path: Path,
    encoder: object,
    decoder: object,
    property_predictor: DifferentiablePropertyPredictor,
    evaluator: CandidateEvaluator,
    guidance_workers: Sequence[GuidanceWorker],
    history_sequences: set[str],
    recent_feedback_sequences: Sequence[str],
    quality_config: CandidateQualityConfig,
    feedback_candidates_path: Path | None = None,
    feedback_cycle: int | None = None,
) -> dict[str, object]:
    """Collect terminal candidates without ranking or updating the VAE.

    The historical archive is used only for exact deduplication. The recent
    feedback window supplies the bounded similarity control adopted during
    outer iteration; applying it to every historical sequence would change the
    final sampling domain substantially.
    """

    centres = pd.DataFrame()
    if feedback_candidates_path is not None:
        if feedback_cycle is None:
            raise ValueError("Feedback cycle is required with a feedback source.")
        centres = _select_final_harvest_centres(
            feedback_candidates_path,
            cycle=feedback_cycle,
            count=int(vae_config.get("latent_center_count", 256)),
            quality_config=quality_config,
            similarity_threshold=generation_config.diversity_identity_threshold,
        )
    if config.sampling_mode == "mixed" and centres.empty:
        raise ValueError("Mixed final harvest requires best-checkpoint feedback centres.")
    local_fraction = float(vae_config.get("local_fraction", 0.5))
    if config.sampling_mode == "mixed" and not 0.0 < local_fraction < 1.0:
        raise ValueError("Mixed final harvest requires 0 < vae.local_fraction < 1.")
    centre_sequences = tuple(centres["sequence"]) if not centres.empty else ()
    centre_origins = tuple(centres["latent_origin_id"]) if not centres.empty else ()
    excluded_sequences = history_sequences | set(centre_sequences)
    harvest_dir = output_dir / "final_harvest"
    harvest_dir.mkdir(parents=True, exist_ok=False)
    if not centres.empty:
        centres.to_csv(harvest_dir / "sampling_centres.csv", index=False)
    pool = CandidatePool()
    diversity = _DiversityIndex(generation_config.diversity_identity_threshold)
    for sequence in recent_feedback_sequences:
        diversity.add(sequence)

    raw_count = 0
    batch_index = 0
    raw_lengths: list[int] = []
    rejection_counts = {
        "basic_constraints": 0,
        "historical_exact_duplicate": 0,
        "similarity": 0,
    }
    batch_metrics: list[dict[str, object]] = []
    guidance_summaries: list[dict[str, object]] = []
    guidance_history: list[dict[str, object]] = []
    harvest_seed = generation_config.seed + 10_000_000
    while len(pool) < config.target_candidates and raw_count < config.max_proposals:
        batch_size = min(
            generation_config.proposal_batch_size,
            config.max_proposals - raw_count,
        )
        started = perf_counter()
        generation = _generate_vae_population_result(
            decoder_path,
            property_predictor=property_predictor,
            guidance_config=guidance_config,
            encoder_path=encoder_path,
            latent_center_sequences=(
                centre_sequences if config.sampling_mode == "mixed" else ()
            ),
            latent_center_origin_ids=(
                centre_origins if config.sampling_mode == "mixed" else ()
            ),
            latent_dim=int(vae_config["latent_dim"]),
            population_size=batch_size,
            max_length=update_config.max_length,
            feedback_max_length=update_config.feedback_max_length,
            temperature=float(vae_config.get("temperature", 0.85)),
            oversample_factor=1,
            local_fraction=local_fraction,
            local_scale=float(vae_config.get("local_scale", 0.35)),
            max_batches=1,
            seed=harvest_seed + batch_index,
            preference_offset=raw_count,
            loaded_encoder=encoder,
            loaded_decoder=decoder,
            guidance_workers=guidance_workers,
            guidance_batch_size=generation_config.guidance_batch_size,
            independent_row_seeds=generation_config.decoder_rng_mode == "per_row",
        )
        decoded_count = int(generation.latent_guidance["decoded_count"])
        if decoded_count != batch_size:
            raise RuntimeError("Final harvest decoder batch size does not match budget.")
        raw_count += decoded_count
        for length, count in generation.latent_guidance[
            "decoded_length_distribution"
        ].items():
            raw_lengths.extend([int(length)] * int(count))

        batch = evaluator.evaluate(generation.sequences)
        origins_by_sequence = dict(zip(generation.sequences, generation.latent_origin_ids))
        accepted_indices: list[int] = []
        accepted_records: list[dict[str, object]] = []
        remaining_needed = config.target_candidates - len(pool)
        for index, (sequence, record) in enumerate(zip(batch.sequences, batch.records)):
            if not record.get("basic_feasible", False):
                rejection_counts["basic_constraints"] += 1
                continue
            if sequence in excluded_sequences:
                rejection_counts["historical_exact_duplicate"] += 1
                continue
            if not diversity.accepts(sequence):
                rejection_counts["similarity"] += 1
                continue
            diversity.add(sequence)
            accepted_indices.append(index)
            accepted_records.append(
                {
                    **record,
                    "source_stage": "final_harvest",
                    "harvest_batch": batch_index,
                    "latent_origin_id": origins_by_sequence[sequence],
                    "sample_id": (
                        f"seed={generation_config.seed}:"
                        f"{origins_by_sequence[sequence]}"
                    ),
                }
            )
            if len(accepted_indices) == remaining_needed:
                break
        indices = np.asarray(accepted_indices, dtype=np.int32)
        if len(indices):
            pool.add(
                tuple(batch.sequences[index] for index in indices),
                batch.objectives[indices],
                accepted_records,
                np.asarray(generation.preference_indices)[indices],
                guidance_config,
            )
        elapsed = perf_counter() - started
        batch_metrics.append(
            {
                "batch": batch_index,
                "requested_count": batch_size,
                "decoded_count": decoded_count,
                "local_proposal_count": generation.latent_guidance["local_proposal_count"],
                "global_proposal_count": generation.latent_guidance["global_proposal_count"],
                "accepted_count": len(indices),
                "pool_count": len(pool),
                "elapsed_seconds": elapsed,
            }
        )
        guidance_summaries.append(
            {"proposal_batch": batch_index, **generation.latent_guidance}
        )
        guidance_history.extend(
            {**row, "batch": batch_index}
            for row in generation.latent_history
        )
        batch_index += 1

    sequences, objectives, records, preferences, scores = pool.arrays()
    selection = CandidateSelection(
        sequences=sequences,
        objectives=objectives,
        records=records,
        preference_indices=preferences,
        scores=scores,
        metrics={"harvest_candidate_count": len(sequences)},
    )
    _write_candidate_selection(
        harvest_dir,
        selection,
        stem="final_harvest_candidates",
        fasta_prefix="final_harvest",
    )
    _write_json(harvest_dir / "latent_guidance.json", guidance_summaries)
    _write_guidance_history(
        harvest_dir / "latent_guidance_history.csv",
        guidance_history,
    )
    summary: dict[str, object] = {
        "config": asdict(config),
        "completed": True,
        "target_candidate_count": config.target_candidates,
        "accepted_candidate_count": len(sequences),
        "target_reached": len(sequences) >= config.target_candidates,
        "sampling": {
            "mode": config.sampling_mode,
            "local_fraction": local_fraction if config.sampling_mode == "mixed" else 0.0,
            "local_scale": float(vae_config.get("local_scale", 0.35)),
            "centre_count": len(centre_sequences),
            "feedback_cycle": feedback_cycle,
            "feedback_csv": str(feedback_candidates_path) if feedback_candidates_path else None,
            "feedback_sha256": (
                _file_sha256(feedback_candidates_path) if feedback_candidates_path else None
            ),
            "centre_selection": "internal_four_target_score_then_sequence_diversity",
            "centres_csv": str(harvest_dir / "sampling_centres.csv") if centre_sequences else None,
            "local_proposal_count": sum(int(row["local_proposal_count"]) for row in batch_metrics),
            "global_proposal_count": sum(int(row["global_proposal_count"]) for row in batch_metrics),
        },
        "raw_decoded_count": raw_count,
        "batch_count": batch_index,
        "rejection_counts": rejection_counts,
        "historical_exact_deduplication_count": len(history_sequences),
        "recent_feedback_similarity_reference_count": len(recent_feedback_sequences),
        "diversity_identity_threshold": generation_config.diversity_identity_threshold,
        "raw_length_metrics": _summarize_decoded_lengths(
            raw_lengths,
            feedback_max_length=update_config.feedback_max_length,
            decoder_max_length=update_config.max_length,
        ),
        "batches": batch_metrics,
        "candidate_csv": str(harvest_dir / "final_harvest_candidates.csv"),
        "candidate_fasta": str(harvest_dir / "final_harvest_candidates.fasta"),
    }
    _write_json(harvest_dir / "final_harvest_summary.json", summary)
    return summary


def run_pipeline(config_path: str | Path) -> dict[str, object]:
    """Run iterative generation and periodic property-aware VAE updates."""

    config, base_dir = load_config(config_path)
    if config.get("rank_correction", {}).get("enabled", False):
        raise ValueError("Rank correction is retired; use internal ProtT5-LoRA predictions.")
    pipeline_config = config["pipeline"]
    predictor_config = config["predictor"]
    vae_config = config["vae"]
    objective_config = RobustObjectiveConfig(
        **_known_kwargs(
            RobustObjectiveConfig,
            predictor_config.get("robust_objectives", {}),
        )
    )
    calibration_settings = predictor_config.get("objective_calibration", {})
    calibration_mode = str(calibration_settings.get("mode", "legacy"))
    if calibration_mode not in {"legacy", "fixed"}:
        raise ValueError("objective_calibration.mode must be legacy or fixed.")
    if calibration_mode == "fixed":
        calibration_path = resolve_path(base_dir, calibration_settings["fixed_path"])
        with calibration_path.open("r", encoding="utf-8") as handle:
            fixed_calibration = json.load(handle)
        fixed_objectives = fixed_calibration.get("objectives", {})
        if not {"mic_scale", "hc50_scale"}.issubset(fixed_objectives):
            raise ValueError("Fixed calibration file lacks MIC or HC50 objective scales.")
        objective_config = replace(
            objective_config,
            mic_scale=float(fixed_objectives["mic_scale"]),
            hc50_scale=float(fixed_objectives["hc50_scale"]),
        )
    constraints = ConstraintConfig(
        **_known_kwargs(ConstraintConfig, config.get("constraints", {}))
    )
    generation_config = CandidateGenerationConfig(
        **_known_kwargs(
            CandidateGenerationConfig,
            config.get("generation", {}),
        )
    )
    final_harvest_config = FinalHarvestConfig(
        **_known_kwargs(
            FinalHarvestConfig,
            config.get("final_harvest", {}),
        )
    )
    stopping_config = IterationStopConfig(
        **_known_kwargs(IterationStopConfig, config.get("stopping", {}))
    )
    fixed_monitor_arguments: dict[str, object] = {}
    fixed_monitor_ids: np.ndarray | None = None
    fixed_monitor_metadata: dict[str, object] = {}
    if stopping_config.monitor_queue_path is not None:
        queue_path = resolve_path(base_dir, stopping_config.monitor_queue_path)
        with np.load(queue_path, allow_pickle=False) as queue:
            latents = np.asarray(queue["latents"], dtype=np.float32)
            row_seeds = np.asarray(queue["row_seeds"])
            fixed_monitor_ids = np.asarray(queue["sample_id"])
        if latents.shape != (stopping_config.monitor_sample_count, int(vae_config["latent_dim"])) or row_seeds.shape != (len(latents),):
            raise ValueError("Fixed monitor queue dimensions differ from the configured count/latent width.")
        fixed_monitor_arguments = {"fixed_latents": latents, "row_seeds": row_seeds}
        fixed_monitor_metadata = {"monitor_queue_path": str(queue_path), "monitor_queue_sha256": _file_sha256(queue_path)}
    quality_values = dict(config.get("candidate_selection", {}))
    quality_values.setdefault(
        "max_robust_broad_log10_mic",
        math.log10(objective_config.mic_target_um),
    )
    quality_values.setdefault(
        "min_robust_hc50_um",
        objective_config.hc50_target_um,
    )
    quality_config = CandidateQualityConfig(
        **_known_kwargs(CandidateQualityConfig, quality_values)
    )
    update_config = VAEUpdateConfig(
        **_known_kwargs(VAEUpdateConfig, config.get("vae_update", {}))
    )
    empirical_activity_replay: EmpiricalActivityReplay | None = None
    if update_config.empirical_replay_fraction > 0.0:
        manifest_path = resolve_path(
            base_dir,
            str(update_config.empirical_replay_manifest_path),
        )
        empirical_activity_replay = load_empirical_activity_replay(
            manifest_path,
            species=update_config.empirical_replay_species,
            mic_max_um=update_config.empirical_replay_mic_max_um,
            max_length=update_config.feedback_max_length,
            validation_fraction=update_config.empirical_replay_validation_fraction,
            kmer_size=update_config.empirical_replay_kmer_size,
            jaccard_threshold=update_config.empirical_replay_jaccard_threshold,
            seed=update_config.seed,
        )
    feedback_constraints = replace(
        constraints,
        max_run_length=update_config.feedback_max_run_length,
        max_length=update_config.feedback_max_length,
    )
    if (
        update_config.fixed_feedback_count is not None
        and update_config.fixed_feedback_count != generation_config.target_selected
    ):
        raise ValueError("fixed_feedback_count must match generation.target_selected.")
    if update_config.generated_feedback_only != bool(generation_config.historical_feedback_count):
        raise ValueError("Generated-only training and historical feedback quotas must be enabled together.")
    if update_config.generated_feedback_only and round(
        generation_config.target_selected * update_config.historical_candidate_fraction
    ) != generation_config.historical_feedback_count:
        raise ValueError("VAE historical fraction must match the historical feedback quota.")

    def select_cycle_feedback(
        pool: CandidatePool, reference_sequences: Sequence[str] = (),
        *, proposal_budget_exhausted: bool = False,
    ) -> CandidateSelection:
        selection_config = generation_config
        if generation_config.historical_feedback_count and not len(archive):
            # The first cycle has no historical candidates. Keep the current
            # cohort eligible; VAE update already has a no-history fallback.
            selection_config = replace(
                generation_config,
                historical_feedback_count=0,
            )
        if update_config.generated_feedback_only:
            pool = merge_feedback_pools(
                pool, archive, cycle=cycle, excluded_sequences=validation_archive,
            )
        return select_feedback_candidates(
            pool,
            quality_config=quality_config,
            generation_config=selection_config,
            preference_count=len(guidance_config.preference_vectors),
            length_bands=update_config.feedback_length_bands,
            diversity_reference_sequences=reference_sequences,
            constraint_config=feedback_constraints,
            composition_cluster_centroids=composition_cluster_centroids,
            cluster_cap_fraction=update_config.feedback_cluster_cap_fraction,
            rank_by_stch=update_config.feedback_rank_by_stch,
            proposal_budget_exhausted=proposal_budget_exhausted,
        )

    guidance_config = TchebycheffConfig(
        **_known_kwargs(TchebycheffConfig, config.get("tchebycheff", {}))
    )
    if constraints.max_length > update_config.max_length:
        raise ValueError("Generation lengths must fit within vae_update.max_length.")
    if update_config.feedback_max_length > constraints.max_length:
        raise ValueError(
            "VAE feedback lengths must fit within the scoring length domain."
        )
    if generation_config.composition_cluster_count > 0:
        reference_value = generation_config.composition_reference_path
        if not isinstance(reference_value, str) or not reference_value.strip():
            raise ValueError(
                "generation.composition_reference_path is required when "
                "composition clustering is enabled."
            )
        composition_reference_path = resolve_path(base_dir, reference_value)
        reference_sequences, reference_filter = (
            _load_dbaasp_composition_reference(
                composition_reference_path,
                minimum_length=constraints.min_length,
                maximum_length=constraints.max_length,
            )
        )
        composition_cluster_centroids = fit_composition_cluster_reference(
            reference_sequences,
            cluster_count=generation_config.composition_cluster_count,
            constraints=constraints,
            seed=generation_config.seed,
        )
        composition_cluster_reference: dict[str, object] | None = {
            "source": "DBAASP_QMAP_linear_canonical_target_annotated",
            "source_path": str(composition_reference_path),
            "source_sha256": _file_sha256(composition_reference_path),
            "filter": reference_filter,
            "requested_cluster_count": (
                generation_config.composition_cluster_count
            ),
            "fitted_cluster_count": len(composition_cluster_centroids),
            "feature_names": COMPOSITION_CLUSTER_FEATURE_NAMES,
            "seed": generation_config.seed,
            "centroids": composition_cluster_centroids.tolist(),
        }
    else:
        composition_cluster_centroids = None
        composition_cluster_reference = None
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError("TensorFlow is required for generation.") from exc
    logical_gpus = configure_visible_gpus(tf)
    guidance_devices = logical_gpus or ("/CPU:0",)
    update_strategy = training_strategy(tf)
    set_global_determinism(generation_config.seed, tf)
    print(
        "Latent-guidance devices: "
        + ", ".join(guidance_devices)
        + f" (fixed shard size {generation_config.guidance_batch_size})"
    )

    output_dir = resolve_path(base_dir, pipeline_config["output_dir"])
    intermediate_dir = resolve_path(base_dir, pipeline_config["intermediate_dir"])
    if output_dir == intermediate_dir:
        raise ValueError("pipeline output and intermediate directories must differ.")
    cycles_dir = intermediate_dir / "cycles"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    if cycles_dir.exists() and any(cycles_dir.iterdir()):
        raise FileExistsError(f"Cycle directory is not empty: {cycles_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    _write_json(intermediate_dir / "resolved_config.json", config)
    if composition_cluster_reference is not None:
        _write_json(
            intermediate_dir / "composition_cluster_reference.json",
            composition_cluster_reference,
        )

    with tf.device(guidance_devices[0]):
        property_predictor = _build_property_predictor(
            base_dir,
            predictor_config,
            objective_config,
        )
        calibration_config = predictor_config["objective_calibration"]
        if calibration_mode == "legacy":
            calibration = property_predictor.calibrate_objective_scales(
                mic_manifest_path=resolve_path(base_dir, calibration_config["mic_manifest_path"]),
                hc50_manifest_path=resolve_path(base_dir, calibration_config["hc50_manifest_path"]),
                minimum_scale=float(calibration_config.get("minimum_scale", 0.1)),
            )
        else:
            calibration_path = resolve_path(base_dir, calibration_config["fixed_path"])
            with calibration_path.open("r", encoding="utf-8") as handle:
                fixed_calibration = json.load(handle)
            calibration = {
                "mode": "fixed",
                "fixed_path": str(calibration_path),
                "fixed_file_sha256": _file_sha256(calibration_path),
                "objectives": asdict(objective_config),
                "source_calibration": fixed_calibration,
                "predictor_signature": dict(property_predictor.cache_signature),
            }
    objective_config = property_predictor.objective_config
    _write_json(intermediate_dir / "objective_calibration.json", calibration)
    config["predictor"]["robust_objectives"] = asdict(objective_config)
    _write_json(intermediate_dir / "resolved_config.json", config)
    guidance_predictors = [property_predictor]
    for device in guidance_devices[1:]:
        with tf.device(device):
            replica = _build_property_predictor(
                base_dir,
                predictor_config,
                objective_config,
            )
        guidance_predictors.append(replica)
    evaluator = CandidateEvaluator(
        property_predictor=property_predictor,
        constraint_config=constraints,
        cache_path=resolve_path(base_dir, pipeline_config["prediction_cache"]),
        cache_namespace=str(
            pipeline_config.get("cache_namespace", "short-peptide-two-objective-v1")
        ),
    )
    current_encoder = resolve_path(base_dir, vae_config["encoder_path"])
    current_decoder = resolve_path(base_dir, vae_config["decoder_path"])
    initial_encoder = current_encoder
    initial_decoder = current_decoder
    active_weights_training_cycle: int | None = None
    metadata_path = (
        resolve_path(base_dir, str(vae_config["metadata_path"]))
        if vae_config.get("metadata_path")
        else None
    )
    _validate_decoder_length_mode(
        current_decoder,
        metadata_path=metadata_path,
        expected_training_max_length_limit=update_config.feedback_max_length,
    )
    replay_path = resolve_path(base_dir, vae_config["replay_csv"])
    replay_pool: list[str] | None = None
    archive = CandidateArchive()
    feedback_archive = CandidateArchive()
    validation_archive: set[str] = set()
    feedback_use_counts: dict[str, int] = {}
    recent_feedback: list[tuple[str, ...]] = []
    effective_update_count = 0
    cycle_summaries: list[dict[str, object]] = []
    latent_centres: tuple[str, ...] = ()
    latent_centre_origins: tuple[str, ...] = ()
    if vae_config.get("initial_latent_center_path"):
        initial_centres = pd.read_csv(resolve_path(base_dir, vae_config["initial_latent_center_path"]))
        latent_centres = tuple(initial_centres["sequence"].astype(str))
        latent_centre_origins = tuple(initial_centres["latent_origin_id"].astype(str))
    best_checkpoint: dict[str, object] | None = None
    final_harvest_summary: dict[str, object] | None = None
    previous_tchebycheff_loss: float | None = None
    stagnant_count = 0
    stop_reason: str | None = None
    guidance_workers: tuple[GuidanceWorker, ...] = ()
    update_trainer = VAEUpdateTrainer(determinism_initialized=True)
    try:
        cycles: Sequence[int] = range(stopping_config.max_cycles)
        if bool(pipeline_config.get("show_progress", True)):
            from tqdm.auto import tqdm

            cycles = tqdm(
                cycles,
                total=stopping_config.max_cycles,
                desc="Outer VAE cycles",
                unit="cycle",
            )
        for cycle in cycles:
            cycle_started = perf_counter()
            cycle_dir = cycles_dir / f"cycle_{cycle:03d}"
            cycle_dir.mkdir(parents=True, exist_ok=True)
            cycle_seed = generation_config.seed + cycle * 10_000
            with tf.device(guidance_devices[0]):
                loaded_encoder, loaded_decoder = _load_vae_models(
                    current_encoder,
                    current_decoder,
                    latent_dim=int(vae_config["latent_dim"]),
                    max_length=update_config.max_length,
                )
            if not guidance_workers:
                secondary_decoders: list[object] = []
                for device in guidance_devices[1:]:
                    with tf.device(device):
                        _, replica_decoder = _load_vae_models(
                            None,
                            current_decoder,
                            latent_dim=int(vae_config["latent_dim"]),
                            max_length=update_config.max_length,
                        )
                    secondary_decoders.append(replica_decoder)
            else:
                decoder_weights = loaded_decoder.get_weights()
                for worker in guidance_workers:
                    with tf.device(worker.device):
                        worker.decoder.set_weights(decoder_weights)
                loaded_decoder = guidance_workers[0].decoder
            if not guidance_workers:
                guidance_workers = tuple(
                    GuidanceWorker(
                        device=device,
                        decoder=decoder,
                        predictor=predictor,
                    )
                    for device, decoder, predictor in zip(
                        guidance_devices,
                        (loaded_decoder, *secondary_decoders),
                        guidance_predictors,
                    )
                )
            if len(guidance_workers) != len(guidance_devices):
                raise RuntimeError(
                    "A Decoder and property predictor are required per device."
                )

            fixed_sequences = generate_fixed_vae_samples(
                current_decoder,
                latent_dim=int(vae_config["latent_dim"]),
                sample_count=stopping_config.monitor_sample_count,
                max_length=update_config.max_length,
                temperature=float(vae_config.get("temperature", 0.85)),
                seed=stopping_config.monitor_seed,
                loaded_decoder=loaded_decoder,
                **fixed_monitor_arguments,
            )
            write_fasta(
                (
                    (f"fixed_{index + 1:05d}", sequence)
                    for index, sequence in enumerate(fixed_sequences)
                ),
                cycle_dir / "vae_fixed_samples.fasta",
            )
            fixed_batch = evaluator.evaluate(fixed_sequences)
            if fixed_monitor_ids is not None:
                fixed_batch = replace(fixed_batch, records=tuple(
                    {**record, "sample_id": str(fixed_monitor_ids[i]), "row_seed": int(fixed_monitor_arguments["row_seeds"][i])}
                    for i, record in enumerate(fixed_batch.records)
                ))
            fixed_metrics = _write_scored_batch(
                cycle_dir / "vae_fixed_scores.csv",
                fixed_batch,
                quality_config,
            )
            fixed_metrics.update(_strict_monitor_metrics(fixed_batch, quality_config))
            fixed_metrics.update(fixed_monitor_metadata)
            monitor_metrics = _monitor_tchebycheff_metrics(
                fixed_batch.objectives,
                fixed_batch.feasible,
                guidance_config,
                monitor_mode=stopping_config.monitor_mode,
            )
            fixed_metrics.update(
                {
                    "measurement_scope": "fixed_decoder_samples",
                    "seed": stopping_config.monitor_seed,
                    "raw_length_metrics": _summarize_decoded_lengths(
                        [len(sequence) for sequence in fixed_sequences],
                        feedback_max_length=update_config.feedback_max_length,
                        decoder_max_length=update_config.max_length,
                    ),
                    **monitor_metrics,
                }
            )
            _write_json(cycle_dir / "vae_fixed_metrics.json", fixed_metrics)

            pool = CandidatePool()
            admission_diversity = _DiversityIndex(generation_config.diversity_identity_threshold)
            if generation_config.feedback_composition_limits:
                for previous_feedback in recent_feedback[-generation_config.recent_feedback_cycles:]:
                    for sequence in previous_feedback:
                        admission_diversity.add(sequence)
            raw_count = 0
            raw_lengths: list[int] = []
            batch_index = 0
            batch_metrics: list[dict[str, object]] = []
            guidance_summaries: list[dict[str, object]] = []
            guidance_history: list[dict[str, object]] = []
            feedback_selection = select_cycle_feedback(pool)
            last_selection_batch = 0
            feasible_sequences: set[str] = set()
            feedback_selection_batches: list[int] = []
            while True:
                should_generate = _should_generate_more(
                    raw_count,
                    len(feedback_selection.sequences),
                    generation_config,
                )
                if not should_generate:
                    break
                batch_size = _next_proposal_batch_size(
                    raw_count,
                    generation_config,
                )
                batch_started = perf_counter()
                generation = _generate_vae_population_result(
                    current_decoder,
                    property_predictor=property_predictor,
                    guidance_config=guidance_config,
                    encoder_path=current_encoder,
                    latent_center_sequences=latent_centres,
                    latent_center_origin_ids=latent_centre_origins,
                    latent_dim=int(vae_config["latent_dim"]),
                    population_size=batch_size,
                    max_length=update_config.max_length,
                    feedback_max_length=update_config.feedback_max_length,
                    temperature=float(vae_config.get("temperature", 0.85)),
                    oversample_factor=1,
                    local_fraction=float(vae_config.get("local_fraction", 0.70)),
                    local_scale=float(vae_config.get("local_scale", 0.35)),
                    max_batches=1,
                    seed=cycle_seed + batch_index,
                    preference_offset=raw_count,
                    loaded_encoder=loaded_encoder,
                    loaded_decoder=loaded_decoder,
                    guidance_workers=guidance_workers,
                    guidance_batch_size=generation_config.guidance_batch_size,
                    independent_row_seeds=(
                        generation_config.decoder_rng_mode == "per_row"
                    ),
                )
                generation_seconds = perf_counter() - batch_started
                decoded_count = int(generation.latent_guidance["decoded_count"])
                if decoded_count != batch_size:
                    raise RuntimeError(
                        "Decoder batch size does not match the proposal budget."
                    )
                raw_count += decoded_count
                for length, count in generation.latent_guidance[
                    "decoded_length_distribution"
                ].items():
                    raw_lengths.extend([int(length)] * int(count))
                prediction_started = perf_counter()
                raw_batch = evaluator.evaluate(generation.raw_sequences)
                raw_prediction_seconds = perf_counter() - prediction_started
                raw_cache_stats = dict(evaluator.last_cache_stats)
                metrics = _write_scored_batch(
                    cycle_dir
                    / "proposal_batches"
                    / f"batch_{batch_index:03d}.csv",
                    raw_batch,
                    quality_config,
                )
                metrics.update(
                    {
                        "batch": batch_index,
                        "requested_count": batch_size,
                        "decoded_count": decoded_count,
                        "raw_prediction_cache": raw_cache_stats,
                    }
                )
                batch_metrics.append(metrics)
                guidance_summaries.append(
                    {
                        "proposal_batch": batch_index,
                        **generation.latent_guidance,
                    }
                )
                guidance_history.extend(
                    {**row, "batch": batch_index}
                    for row in generation.latent_history
                )
                prediction_started = perf_counter()
                batch = evaluator.evaluate(generation.sequences)
                optimized_prediction_seconds = perf_counter() - prediction_started
                metrics["optimized_prediction_cache"] = dict(evaluator.last_cache_stats)
                admitted = []
                rejected_basic = rejected_similarity = 0
                for index, (sequence, record) in enumerate(zip(batch.sequences, batch.records)):
                    if generation_config.feedback_composition_limits:
                        if not record.get("basic_feasible", False):
                            rejected_basic += 1
                            continue
                        if not admission_diversity.accepts(sequence):
                            rejected_similarity += 1
                            continue
                        admission_diversity.add(sequence)
                    admitted.append(index)
                admitted_indices = np.asarray(admitted, dtype=np.int32)
                metrics["pool_admitted_count"] = len(admitted)
                metrics["pool_rejected_count"] = len(batch.sequences) - len(admitted)
                metrics["pool_rejected_basic_count"] = rejected_basic
                metrics["pool_rejected_similarity_count"] = rejected_similarity
                pool.add(
                    tuple(batch.sequences[i] for i in admitted),
                    batch.objectives[admitted_indices],
                    tuple(batch.records[i] for i in admitted),
                    np.asarray(generation.preference_indices)[admitted_indices],
                    guidance_config,
                )
                feasible_sequences.update(
                    batch.sequences[i] for i in admitted
                    if batch.records[i].get("basic_feasible", False)
                )
                batch_index += 1
                selection_seconds = 0.0
                if _feedback_selection_due(
                    len(feasible_sequences), batch_index, last_selection_batch,
                    raw_count, generation_config,
                ):
                    selection_started = perf_counter()
                    feedback_selection = select_cycle_feedback(
                        pool,
                        proposal_budget_exhausted=(
                            raw_count >= generation_config.max_proposals
                        ),
                    )
                    selection_seconds = perf_counter() - selection_started
                    last_selection_batch = batch_index
                    feedback_selection_batches.append(batch_index)
                batch_seconds = perf_counter() - batch_started
                metrics["timing_seconds"] = {
                    "generation_and_guidance": generation_seconds,
                    "raw_prediction": raw_prediction_seconds,
                    "optimized_prediction": optimized_prediction_seconds,
                    "feedback_selection": selection_seconds,
                    "batch_total": batch_seconds,
                }
                metrics["decoded_per_second"] = decoded_count / max(batch_seconds, 1e-9)
                metrics["basic_feasible_pool_count"] = len(feasible_sequences)
                # Persist progress even if the cycle has not completed yet.
                _write_json(cycle_dir / "candidate_collection.json", {
                    "complete": False, "raw_decoded_count": raw_count,
                    "batch_count": batch_index, "batches": batch_metrics,
                })

            # Keep every basic-feasible proposal, independently of feedback quotas.
            sequences, objectives, records, preferences, scores = pool.arrays()
            kept = np.asarray([
                index for index, record in enumerate(records)
                if record.get("basic_feasible", False)
            ], dtype=np.int32)
            selection = _annotate_selection(
                CandidateSelection(
                    tuple(sequences[index] for index in kept), objectives[kept],
                    tuple(records[index] for index in kept), preferences[kept],
                    scores[kept], {"basic_feasible_count": len(kept)},
                ),
                cycle=cycle,
                preferences=guidance_config.preference_vectors,
                selected_for_vae_update=False,
            )
            feedback_selection = _annotate_selection(
                feedback_selection,
                cycle=cycle,
                preferences=guidance_config.preference_vectors,
                selected_for_vae_update=True,
            )
            if update_config.generated_feedback_only:
                current_selection, historical_selection = _split_feedback_sources(feedback_selection)
                feedback_selection = replace(feedback_selection, records=tuple(
                    {**record, "feedback_previous_use_count": feedback_use_counts.get(sequence, 0)}
                    for sequence, record in zip(feedback_selection.sequences, feedback_selection.records)
                ))
            else:
                current_selection = feedback_selection
                historical_selection = select_cycle_feedback(
                    feedback_archive if update_config.fixed_feedback_count is None else CandidatePool(),
                    feedback_selection.sequences,
                )
            historical_source_cycles = sorted(
                {
                    int(record["source_cycle"])
                    for record in historical_selection.records
                }
            )
            if any(
                source_cycle >= cycle
                for source_cycle in historical_source_cycles
            ):
                raise RuntimeError(
                    "Historical VAE candidates must come from earlier cycles."
                )
            _write_candidate_selection(
                cycle_dir,
                selection,
                stem="basic_candidates",
                fasta_prefix="basic_candidate",
            )
            _write_selected_candidates(cycle_dir, feedback_selection)
            _write_candidate_selection(
                cycle_dir,
                historical_selection,
                stem="historical_update_candidates",
                fasta_prefix="historical_update_candidate",
            )
            _write_pool(cycle_dir, pool)
            _write_json(cycle_dir / "latent_guidance.json", guidance_summaries)
            _write_guidance_history(
                cycle_dir / "latent_guidance_history.csv",
                guidance_history,
            )
            collection_metrics = {
                "complete": True,
                **selection.metrics,
                "raw_decoded_count": raw_count,
                "raw_length_metrics": _summarize_decoded_lengths(
                    raw_lengths,
                    feedback_max_length=update_config.feedback_max_length,
                    decoder_max_length=update_config.max_length,
                ),
                "evaluated_unique_count": len(pool),
                "batch_count": batch_index,
                "min_feasible_before_selection": generation_config.min_feasible_before_selection,
                "feedback_selection_interval_batches": generation_config.feedback_selection_interval_batches,
                "feedback_selection_batches": feedback_selection_batches,
                "proposal_batch_size": generation_config.proposal_batch_size,
                "minimum_proposals_before_stop": (
                    generation_config.min_proposals_before_stop
                ),
                "guidance_batch_size": generation_config.guidance_batch_size,
                "guidance_devices": guidance_devices,
                "maximum_proposals": generation_config.max_proposals,
                "stopped_after_target_reached": bool(
                    feedback_selection.metrics["target_reached"]
                ),
                "collection_target": "feedback_candidates",
                "standards_relaxed": False,
                "duplicate_fill_used": False,
                "historical_update_candidates": historical_selection.metrics,
                "feedback_update_candidates": feedback_selection.metrics,
                "historical_source_cycles": historical_source_cycles,
                "batches": batch_metrics,
                "timing_seconds": {
                    name: sum(float(row["timing_seconds"][name]) for row in batch_metrics)
                    for name in (
                        "generation_and_guidance", "raw_prediction",
                        "optimized_prediction", "feedback_selection", "batch_total",
                    )
                },
            }
            _write_json(cycle_dir / "candidate_collection.json", collection_metrics)
            validation_sequences: tuple[str, ...] = ()
            if update_config.generated_feedback_only and feedback_selection.metrics["target_reached"]:
                validation_sequences = _generated_validation_candidates(
                    pool, excluded_sequences=set(archive.arrays()[0]) | set(feedback_selection.sequences) | validation_archive,
                    count=max(1, round(generation_config.target_selected * update_config.validation_fraction)),
                    seed=update_config.seed + cycle,
                )
                validation_archive.update(validation_sequences)
                write_fasta(((f"validation_{i + 1}", s) for i, s in enumerate(validation_sequences)),
                            cycle_dir / "validation_candidates.fasta")
            archive.add_selection(selection)
            feedback_archive.add_selection(feedback_selection)

            completed_cycles = cycle + 1
            monitor_loss = float(
                monitor_metrics["monitor_tchebycheff_loss"]
            )
            # The monitor belongs to the model loaded BEFORE this cycle's update.
            if (
                len(feedback_selection.sequences) >= generation_config.target_selected
                and (
                    best_checkpoint is None
                    or monitor_loss < float(best_checkpoint["monitor_loss"])
                )
            ):
                best_checkpoint = {
                    "cycle": cycle,
                    "evaluation_cycle": cycle,
                    "weights_training_cycle": (
                        active_weights_training_cycle
                    ),
                    "feedback_candidates_csv": str(cycle_dir / "update_candidates.csv"),
                    "encoder": str(current_encoder),
                    "decoder": str(current_decoder),
                    "encoder_sha256": _file_sha256(current_encoder),
                    "decoder_sha256": _file_sha256(current_decoder),
                    "monitor_loss": monitor_loss,
                    "feedback_count": len(feedback_selection.sequences),
                    "fixed_sample_metrics": fixed_metrics,
                    "selection_rule": (
                        "lowest fixed-sample STCH loss among models collecting a full "
                        "feedback set under existing sequence, diversity and cluster rules"
                    ),
                }
                _write_json(output_dir / "best_checkpoint.json", best_checkpoint)
            stop = assess_iteration_stop(
                completed_cycles=completed_cycles,
                previous_tchebycheff_loss=previous_tchebycheff_loss,
                current_tchebycheff_loss=monitor_loss,
                final_candidate_count=len(archive),
                previous_stagnant_count=stagnant_count,
                config=stopping_config,
                effective_update_count=effective_update_count,
            )
            stagnant_count = stop.stagnant_count
            vae_updated = False
            update_result: dict[str, object]
            vae_update_seconds = 0.0
            should_update = bool(
                pipeline_config.get("update_vae", True)
                and len(feasible_sequences) >= generation_config.min_feasible_before_selection
                and len(feedback_selection.sequences) == generation_config.target_selected
                and feedback_selection.metrics["target_reached"]
                and not stop.should_stop
            )
            if should_update:
                if update_config.generated_feedback_only:
                    replay_pool = []
                elif replay_pool is None:
                    replay_pool = sample_replay_sequences(
                        replay_path,
                        int(vae_config.get("replay_pool_size", 4096)),
                        sequence_column=str(
                            vae_config.get("sequence_column", "sequence")
                        ),
                        max_length=update_config.feedback_max_length,
                        seed=update_config.seed,
                    )
                update_started = perf_counter()
                candidate = update_vae(
                    current_encoder,
                    current_decoder,
                    current_selection.sequences,
                    replay_pool,
                    property_predictor,
                    cycle_dir / "vae_update",
                    strategy=update_strategy,
                    property_predictors=guidance_predictors,
                    trainer=update_trainer,
                    current_preference_indices=(
                        current_selection.preference_indices
                    ),
                    historical_sequences=historical_selection.sequences,
                    historical_preference_indices=(
                        historical_selection.preference_indices
                    ),
                    generated_validation_sequences=validation_sequences,
                    empirical_activity_replay=empirical_activity_replay,
                    config=replace(
                        update_config,
                        seed=update_config.seed + cycle,
                    ),
                    guidance_config=guidance_config,
                )
                vae_update_seconds = perf_counter() - update_started
                update_result = _jsonable(candidate)
                update_result["trainer_accepted"] = bool(candidate.accepted)
                update_result["monitor_accepted"] = False
                if update_config.generated_feedback_only:
                    for sequence in feedback_selection.sequences:
                        feedback_use_counts[sequence] = feedback_use_counts.get(sequence, 0) + 1
                adopted = bool(candidate.accepted)
                if adopted:
                    try:
                        post_sequences = generate_fixed_vae_samples(
                            candidate.decoder_path,
                            latent_dim=int(vae_config["latent_dim"]),
                            sample_count=stopping_config.monitor_sample_count,
                            max_length=update_config.max_length,
                            temperature=float(vae_config.get("temperature", 0.85)),
                            seed=stopping_config.monitor_seed,
                            loaded_decoder=update_trainer.decoder,
                            **fixed_monitor_arguments,
                        )
                        post_batch = evaluator.evaluate(post_sequences)
                        if fixed_monitor_ids is not None:
                            post_batch = replace(post_batch, records=tuple(
                                {**record, "sample_id": str(fixed_monitor_ids[i]), "row_seed": int(fixed_monitor_arguments["row_seeds"][i])}
                                for i, record in enumerate(post_batch.records)
                            ))
                        _write_scored_batch(cycle_dir / "vae_updated_fixed_scores.csv", post_batch, quality_config)
                        update_result["pre_update_mic_components"] = fixed_metrics[
                            "mic_prediction_components_by_species"
                        ]
                        update_result["post_update_mic_components"] = _strict_monitor_metrics(
                            post_batch, quality_config,
                        )["mic_prediction_components_by_species"]
                        adopted, adoption_metrics = _updated_monitor_decision(
                            post_batch.objectives, post_batch.feasible,
                            previous_loss=monitor_loss, guidance=guidance_config,
                            stopping=stopping_config,
                        )
                        update_result.update(adoption_metrics)
                        update_result["monitor_accepted"] = bool(adopted)
                        if not adopted:
                            update_result["reasons"] = [*update_result.get("reasons", []), "fixed_monitor_stch_not_improved"]
                    except (ValueError, RuntimeError, FloatingPointError, tf.errors.OpError) as error:
                        adopted = False
                        update_result["monitor_accepted"] = False
                        update_result["monitor_rejection"] = "prediction_or_monitor_error"
                        update_result["monitor_error"] = str(error)
                        update_result["reasons"] = [*update_result.get("reasons", []), "fixed_monitor_prediction_error"]
                update_result["accepted"] = adopted
                update_result["adopted_for_next_cycle"] = adopted
                update_result["pre_update_monitor_loss"] = monitor_loss
                if adopted:
                    effective_update_count += 1
                    current_encoder = Path(candidate.encoder_path)
                    current_decoder = Path(candidate.decoder_path)
                    active_weights_training_cycle = cycle
                    latent_centres, latent_centre_origins = _choose_latent_centres(
                        feedback_selection,
                        cycle=cycle,
                        count=int(vae_config.get("latent_center_count", 256)),
                        preference_count=len(
                            guidance_config.preference_vectors
                        ),
                    )
                    update_result["latent_centre_composition"] = (
                        sequence_composition_metrics(latent_centres)
                    )
                    vae_updated = True
            elif stop.should_stop and selection.sequences:
                update_result = {
                    "accepted": False,
                    "adopted_for_next_cycle": False,
                    "skipped": True,
                    "reasons": [
                        "iteration_stopped_before_a_model_for_an_unused_cycle"
                    ],
                }
            elif (len(feasible_sequences) < generation_config.min_feasible_before_selection
                  or len(feedback_selection.sequences) != generation_config.target_selected):
                update_result = {
                    "accepted": False,
                    "adopted_for_next_cycle": False,
                    "skipped": True,
                    "reasons": ["insufficient_constrained_feedback_or_candidate_pool"],
                }
            else:
                update_result = {
                    "accepted": False,
                    "adopted_for_next_cycle": False,
                    "skipped": True,
                    "reasons": ["vae_update_disabled"],
                }
            update_result["elapsed_seconds"] = vae_update_seconds
            update_result["effective_update_count"] = effective_update_count
            recent_feedback.append(tuple(feedback_selection.sequences))
            recent_feedback = recent_feedback[-generation_config.recent_feedback_cycles:]
            _write_json(cycle_dir / "vae_update_result.json", update_result)

            cycle_summary = {
                "cycle": cycle,
                "timing_seconds": {
                    "cycle_total": perf_counter() - cycle_started,
                    "vae_update": vae_update_seconds,
                    "proposal_batches": collection_metrics["timing_seconds"],
                },
                "fixed_sample_metrics": fixed_metrics,
                "candidate_collection": collection_metrics,
                "basic_candidate_count": len(selection.sequences),
                "feedback_candidate_count": len(feedback_selection.sequences),
                "cross_cycle_candidate_count": len(archive),
                "vae_updated": vae_updated,
                "active_encoder_after_cycle": str(current_encoder),
                "active_decoder_after_cycle": str(current_decoder),
                "latent_centres_for_next_cycle": len(latent_centres),
                "vae_update_result": update_result,
                "stopping": _jsonable(stop),
            }
            cycle_summaries.append(cycle_summary)
            _write_json(cycle_dir / "summary.json", cycle_summary)
            previous_tchebycheff_loss = monitor_loss
            print(
                f"cycle={cycle:03d} decoded={raw_count} "
                f"basic_candidates={len(selection.sequences)} "
                f"vae_updated={vae_updated} stagnant={stagnant_count}"
            )
            if (
                generation_config.species_resolved_high_performance
                and raw_count >= generation_config.max_proposals
                and not feedback_selection.metrics["target_reached"]
            ):
                stop_reason = "constrained_feedback_shortfall_at_proposal_cap"
                break
            if stop.should_stop:
                stop_reason = stop.reason
                break
        if best_checkpoint is not None:
            current_encoder = Path(str(best_checkpoint["encoder"]))
            current_decoder = Path(str(best_checkpoint["decoder"]))
        if _final_harvest_should_run(
            final_harvest_config,
            stop_reason=stop_reason,
        ):
            with tf.device(guidance_devices[0]):
                harvest_encoder, harvest_decoder = _load_vae_models(
                    current_encoder,
                    current_decoder,
                    latent_dim=int(vae_config["latent_dim"]),
                    max_length=update_config.max_length,
                )
            decoder_weights = harvest_decoder.get_weights()
            for worker in guidance_workers:
                with tf.device(worker.device):
                    worker.decoder.set_weights(decoder_weights)
            final_harvest_summary = _collect_final_harvest(
                output_dir=output_dir,
                config=final_harvest_config,
                generation_config=generation_config,
                guidance_config=guidance_config,
                update_config=update_config,
                vae_config=vae_config,
                encoder_path=current_encoder,
                decoder_path=current_decoder,
                encoder=harvest_encoder,
                decoder=guidance_workers[0].decoder,
                property_predictor=property_predictor,
                evaluator=evaluator,
                guidance_workers=guidance_workers,
                history_sequences=set(archive.arrays()[0]),
                recent_feedback_sequences=tuple(
                    sequence
                    for feedback in recent_feedback
                    for sequence in feedback
                ),
                quality_config=quality_config,
                feedback_candidates_path=(
                    cycles_dir / f"cycle_{int(best_checkpoint['cycle']):03d}" / "update_candidates.csv"
                    if best_checkpoint is not None else None
                ),
                feedback_cycle=(int(best_checkpoint["cycle"]) if best_checkpoint else None),
            )
    finally:
        evaluator.close()

    last_encoder, last_decoder = current_encoder, current_decoder
    if best_checkpoint is not None:
        current_encoder = Path(str(best_checkpoint["encoder"]))
        current_decoder = Path(str(best_checkpoint["decoder"]))
    _write_all_candidates(output_dir, archive)
    global_selection: dict[str, object] | None = None
    sequences: tuple[str, ...] = ()
    if final_harvest_config.automatic_global_selection:
        final_selection = select_candidates(
            archive,
            quality_config=quality_config,
            generation_config=generation_config,
            preference_count=len(guidance_config.preference_vectors),
            constraint_config=constraints,
            composition_cluster_centroids=composition_cluster_centroids,
        )
        _write_candidate_selection(
            output_dir, final_selection,
            stem="selected_candidates", fasta_prefix="selected_candidate",
        )
        sequences = final_selection.sequences
        global_selection = final_selection.metrics
    summary = {
        "config": str(Path(config_path).resolve()),
        "objective_count": 2,
        "objectives": [
            "F1=pessimistic MIC target loss with support penalty",
            "F2=pessimistic HC50 target loss with support penalty",
        ],
        "robust_objective_config": asdict(objective_config),
        "empirical_activity_replay": (
            dict(empirical_activity_replay.metrics)
            if empirical_activity_replay is not None else None
        ),
        "cycles_completed": len(cycle_summaries),
        "stop_reason": stop_reason,
        "all_candidate_count": len(archive),
        "global_selection": global_selection,
        "selected_candidate_count": (
            len(sequences) if final_harvest_config.automatic_global_selection else None
        ),
        "selected_candidates_csv": (
            str(output_dir / "selected_candidates.csv")
            if final_harvest_config.automatic_global_selection
            else None
        ),
        "final_harvest": final_harvest_summary,
        "cnn_audit_enabled": False,
        "final_candidate_count": None,
        "all_candidates_fasta": str(output_dir / "all_candidates.fasta"),
        "all_candidates_csv": str(output_dir / "all_candidates.csv"),
        "all_candidates_audited_csv": None,
        "final_candidates_csv": None,
        "final_candidates_fasta": None,
        "final_independent_audit": None,
        "cycles": cycle_summaries,
        "final_encoder": str(current_encoder),
        "final_decoder": str(current_decoder),
        "best_checkpoint": best_checkpoint,
        "checkpoint_selection_status": (
            "best_qualified_checkpoint" if best_checkpoint is not None
            else "no_qualified_checkpoint_using_last_active"
        ),
        "last_active_encoder": str(last_encoder),
        "last_active_decoder": str(last_decoder),
        "composition_cluster_reference": composition_cluster_reference,
        "property_models": {
            "mic": [
                str(path) for path in property_predictor.mic_model_paths
            ],
            "hc50": [
                str(path) for path in property_predictor.hc50_model_paths
            ],
            "support": str(property_predictor.support_path),
        },
        "vae_model_type": "small_transformer_vae",
        "latent_guidance": "five-preference smooth Tchebycheff",
        "parallel_latent_guidance": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "devices": guidance_devices,
            "device_count": len(guidance_devices),
            "guidance_batch_size": generation_config.guidance_batch_size,
            "fixed_shards_independent_of_device_count": True,
        },
        "independent_audit_device": None,
        "predictors_frozen_during_generation": True,
        "reproducibility": {
            "generation_seed": generation_config.seed,
            "vae_update_seed": update_config.seed,
            "tchebycheff_seed": guidance_config.seed,
            "fixed_monitor_seed": stopping_config.monitor_seed,
            "tensorflow_deterministic_ops": True,
        },
        "evaluator_cache_key": evaluator.evaluator_key,
        "evaluator_cache_key_payload": evaluator.cache_key_payload,
    }
    _write_json(output_dir / "run_summary.json", summary)
    return summary


def _load_final_harvest_source(
    source_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, object]]:
    """Resolve the saved experiment and verify frozen predictor artifacts."""

    source_dir = source_dir.resolve()
    snapshot_path = source_dir / "intermediate" / "resolved_config.json"
    summary_path = source_dir / "generation" / "run_summary.json"
    calibration_path = source_dir / "intermediate" / "objective_calibration.json"
    # The snapshot retains AMP_OUTPUT_ROOT placeholders. Bind them to the source,
    # never to a caller's current training/output environment.
    snapshot = snapshot_path.read_text(encoding="utf-8")
    source_json_path = json.dumps(str(source_dir))[1:-1]
    config = json.loads(snapshot.replace("${AMP_OUTPUT_ROOT}", source_json_path))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    best = summary.get("best_checkpoint")
    if not best:
        raise ValueError("Harvest-only mode requires a qualified best_checkpoint.")
    if config.get("rank_correction", {}).get("enabled", False):
        raise ValueError("Harvest-only comparison requires an internal-predictor source run.")
    if config["predictor"]["robust_objectives"] != calibration["objectives"]:
        raise ValueError("Saved objective scales disagree with the calibrated source run.")
    base_dir = Path(__file__).resolve().parents[2]
    config["project_root"] = str(base_dir)
    predictor = config["predictor"]
    signature = calibration["predictor_signature"]
    predictor_source = Path(__file__).resolve().parents[1] / "predictors" / "property_model.py"
    if _file_sha256(predictor_source) != signature["adapter_source_sha256"]:
        raise ValueError("Predictor implementation differs from the frozen source run.")
    artifacts: dict[str, object] = {}
    for kind in ("mic", "hc50"):
        paths = [resolve_path(base_dir, value) for value in predictor[f"{kind}_model_paths"]]
        hashes = [_file_sha256(path) for path in paths]
        if hashes != signature[f"{kind}_model_sha256"]:
            raise ValueError(f"Frozen {kind} predictor weights differ from the source run.")
        artifacts[f"{kind}_models"] = [
            {"path": str(path), "sha256": digest} for path, digest in zip(paths, hashes)
        ]
    for kind in ("mic_metadata", "hc50_metadata", "support"):
        path = resolve_path(base_dir, predictor[f"{kind}_path"])
        digest = _file_sha256(path)
        if digest != signature[f"{kind}_sha256"]:
            raise ValueError(f"Frozen {kind} differs from the source run.")
        artifacts[kind] = {"path": str(path), "sha256": digest}
    for kind in ("encoder", "decoder"):
        path = resolve_path(base_dir, best[kind])
        actual_hash = _file_sha256(path)
        expected_hash = best.get(f"{kind}_sha256")
        if expected_hash is not None and actual_hash != expected_hash:
            raise ValueError(f"Frozen VAE {kind} weights differ from the selected checkpoint.")
        artifacts[kind] = {"path": str(path), "sha256": actual_hash}
    feedback_path = (
        source_dir / "intermediate" / "cycles"
        / f"cycle_{int(best['cycle']):03d}" / "update_candidates.csv"
    )
    provenance = {
        "source_experiment": str(source_dir),
        "source_config_sha256": _file_sha256(snapshot_path),
        "best_checkpoint": best,
        "feedback_candidates_csv": str(feedback_path),
        "feedback_sha256": _file_sha256(feedback_path),
        "artifacts": artifacts,
        "code_sha256": {
            path.name: _file_sha256(path)
            for path in (
                Path(__file__), Path(__file__).resolve().parents[1] / "gen_iter.py",
                predictor_source,
            )
        },
    }
    return config, summary, provenance


def run_final_harvest(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    sampling_mode: str = "mixed",
    target_count: int | None = None,
    seed: int | None = None,
    max_proposals: int | None = None,
) -> dict[str, object]:
    """Replay only final collection with saved weights, scales and budgets."""

    source_dir, output_dir = Path(source_dir).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Use a new harvest output directory: {output_dir}")
    config, source_summary, provenance = _load_final_harvest_source(source_dir)
    base_dir = Path(config["project_root"])
    harvest_config = replace(
        FinalHarvestConfig(**_known_kwargs(FinalHarvestConfig, config["final_harvest"])),
        sampling_mode=sampling_mode,
        **({"target_candidates": target_count} if target_count is not None else {}),
        **({"max_proposals": max_proposals} if max_proposals is not None else {}),
    )
    if not _final_harvest_should_run(harvest_config, stop_reason=source_summary["stop_reason"]):
        raise ValueError("Source run does not meet its saved final-harvest trigger.")
    generation_config = CandidateGenerationConfig(
        **_known_kwargs(CandidateGenerationConfig, config["generation"])
    )
    if seed is not None:
        generation_config = replace(generation_config, seed=int(seed))
    if max_proposals is not None:
        generation_config = replace(
            generation_config, max_proposals=int(max_proposals),
        )
    update_config = VAEUpdateConfig(
        **_known_kwargs(VAEUpdateConfig, config["vae_update"])
    )
    guidance_config = TchebycheffConfig(
        **_known_kwargs(TchebycheffConfig, config["tchebycheff"])
    )
    quality_config = CandidateQualityConfig(
        **_known_kwargs(CandidateQualityConfig, config["candidate_selection"])
    )
    constraints = ConstraintConfig(
        **_known_kwargs(ConstraintConfig, config["constraints"])
    )
    objective_config = RobustObjectiveConfig(**config["predictor"]["robust_objectives"])
    best = source_summary["best_checkpoint"]
    encoder_path = resolve_path(base_dir, best["encoder"])
    decoder_path = resolve_path(base_dir, best["decoder"])
    feedback_path = Path(str(provenance["feedback_candidates_csv"]))
    # Validate centre selection before allocating models or creating output files.
    _select_final_harvest_centres(
        feedback_path, cycle=int(best["cycle"]),
        count=int(config["vae"].get("latent_center_count", 256)),
        quality_config=quality_config,
        similarity_threshold=generation_config.diversity_identity_threshold,
    )
    history_path = source_dir / "generation" / "all_candidates.csv"
    history = set(pd.read_csv(history_path, usecols=["sequence"])["sequence"].map(normalize_sequence))
    recent: list[str] = []
    recent_paths: list[dict[str, str]] = []
    for cycle in source_summary["cycles"][-generation_config.recent_feedback_cycles:]:
        path = source_dir / "intermediate" / "cycles" / f"cycle_{int(cycle['cycle']):03d}" / "update_candidates.csv"
        recent.extend(pd.read_csv(path, usecols=["sequence"])["sequence"].map(normalize_sequence))
        recent_paths.append({"path": str(path), "sha256": _file_sha256(path)})
    provenance["history_sha256"] = _file_sha256(history_path)
    provenance["recent_feedback"] = recent_paths

    import tensorflow as tf

    devices = configure_visible_gpus(tf) or ("/CPU:0",)
    set_global_determinism(generation_config.seed, tf)
    workers: list[GuidanceWorker] = []
    encoder = None
    for index, device in enumerate(devices):
        with tf.device(device):
            predictor = _build_property_predictor(
                base_dir, config["predictor"], objective_config,
            )
            loaded_encoder, decoder = _load_vae_models(
                encoder_path if index == 0 else None, decoder_path,
                latent_dim=int(config["vae"]["latent_dim"]),
                max_length=update_config.max_length,
            )
        if index == 0:
            encoder = loaded_encoder
        workers.append(GuidanceWorker(device=device, decoder=decoder, predictor=predictor))
    output_dir.mkdir(parents=True, exist_ok=False)
    config["final_harvest"] = asdict(harvest_config)
    config["generation"] = asdict(generation_config)
    config["run_mode"] = "final_harvest_only"
    config.setdefault("pipeline", {}).update(
        output_dir=str(output_dir),
        intermediate_dir=str(output_dir),
        prediction_cache=str(output_dir / "predictions.sqlite"),
        update_vae=False,
    )
    config["vae"].update(
        encoder_path=str(encoder_path), decoder_path=str(decoder_path),
    )
    _write_json(output_dir / "resolved_config.json", config)
    _write_json(output_dir / "source_manifest.json", provenance)
    evaluator = CandidateEvaluator(
        property_predictor=workers[0].predictor, constraint_config=constraints,
        cache_path=output_dir / "predictions.sqlite",
    )
    try:
        result = _collect_final_harvest(
            output_dir=output_dir, config=harvest_config,
            generation_config=generation_config, guidance_config=guidance_config,
            update_config=update_config, vae_config=config["vae"],
            encoder_path=encoder_path, decoder_path=decoder_path,
            encoder=encoder, decoder=workers[0].decoder,
            property_predictor=workers[0].predictor, evaluator=evaluator,
            guidance_workers=workers, history_sequences=history,
            recent_feedback_sequences=recent, quality_config=quality_config,
            feedback_candidates_path=feedback_path, feedback_cycle=int(best["cycle"]),
        )
    finally:
        evaluator.close()
    result["source_manifest"] = str(output_dir / "source_manifest.json")
    result["predictors_frozen_during_generation"] = True
    result["vae_updated"] = False
    result["guidance_devices"] = list(devices)
    _write_json(output_dir / "run_summary.json", result)
    print(
        f"Final harvest: {result['accepted_candidate_count']}/{harvest_config.target_candidates}; "
        f"proposals={result['raw_decoded_count']}; mode={sampling_mode}; output={output_dir}"
    )
    return result


def _save_activity_queue(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or any(not np.array_equal(saved[name], values) for name, values in arrays.items()):
                raise ValueError(f"Existing fixed queue differs from reconstructed queue: {path}")
        return
    np.savez_compressed(path, **arrays)


def _decode_activity_queue(
    context: Mapping[str, Any], queue_path: Path, *, decoder_path: Path,
    latent_output_path: Path | None = None,
    conditions: np.ndarray | None = None,
) -> pd.DataFrame:
    """Decode frozen latents once with reproducible row seeds; never optimize or score."""
    from ..train import _generation_source
    import tensorflow as tf
    from stch_amp.reproducibility import configure_visible_gpus
    from stch_amp.gen_iter import _load_vae_models
    from stch_amp.vae.decoder_utils import infer_decoder_lengths, sample_decoder

    configure_visible_gpus(tf)
    source, _ = _generation_source(context)
    _, decoder = _load_vae_models(None, decoder_path,
        latent_dim=int(source["vae"]["latent_dim"]), max_length=40)
    with np.load(queue_path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    latents = arrays["latents"]
    inputs = [latents, conditions] if conditions is not None else latents
    lengths = infer_decoder_lengths(np.asarray(decoder.predict(inputs, batch_size=128, verbose=0)))
    sequences = sample_decoder(decoder, latents, lengths,
        temperature=float(source["vae"]["temperature"]), row_seeds=arrays["row_seeds"],
        sampling_mode="stateless_gumbel", conditions=conditions)
    extra = {"initial_scored_sequence": np.asarray(sequences, dtype=str),
             "scored_sequence": np.asarray(sequences, dtype=str),
             "best_step": np.zeros(len(latents), dtype=np.int32), "scored_length": lengths,
             "sampling_mode": np.asarray(["stateless_gumbel_retained"] * len(latents), dtype=str)}
    if latent_output_path is not None:
        _save_activity_queue(latent_output_path, {**arrays, "optimized_latents": latents,
                                       "decoded_lengths": lengths, **extra})
    return pd.DataFrame({"sample_id": arrays["sample_id"], "seed": arrays["seed"],
        "sequence": sequences, "latent_origin_id": arrays["latent_origin_id"],
        "row_seed": arrays["row_seeds"], "preference_index": arrays["preference_index"],
        "decoded_length": lengths, **extra})


def generate_activity_batch(
    source_dir: Path, output: Path, *, checkpoint_dir: Path | None = None,
    seed: int = 194297, stage: str = "all", activity_config: Path | None = None,
) -> dict[str, Any]:
    """Collect the first 10000 basic-compliant frozen draws, retaining every duplicate.

    Uses the original half-global/half-local sampler and per-row stateless seeds.
    External scoring runs separately after this cohort has been sealed.
    """
    from stch_amp.gen_iter import _known_kwargs
    from stch_amp.sequence.sequence_constraints import ConstraintConfig, evaluate_sequence

    from ..config_io import (
        file_digest as _file_digest,
        read_json as _read_json,
        write_json as _write_activity_json,
    )
    from ..train import ACTIVITY_CONFIG, _ACTIVITY_PILOT_SEEDS, _generation_source
    ROOT = Path(__file__).resolve().parents[2]
    if stage not in {"prepare", "generate", "all"}:
        raise ValueError("Frozen generation supports prepare/generate/all only.")
    root = output.resolve()
    source_dir = source_dir.resolve()
    activity_config = activity_config.resolve() if activity_config is not None else ACTIVITY_CONFIG
    config, base = load_config(activity_config)
    model = (checkpoint_dir.resolve() if checkpoint_dir is not None else
             source_dir / "training/measured_activity/models/activity/checkpoints/epoch_006")
    center_path = source_dir / "training/measured_activity/reference/control_centers.csv"
    context = {"config": config, "base": base, "root": root, "source_dir": source_dir,
               "reference_dir": center_path.parent, "model_dir": model,
               "activity_config_path": activity_config}
    root.mkdir(parents=True, exist_ok=True)
    source, _ = _generation_source(context)
    # The maximum physically possible charge is L; this disables only the upper veto.
    constraints = ConstraintConfig(**{
        **_known_kwargs(ConstraintConfig, source["constraints"]),
        "max_net_charge": float(source["constraints"]["max_length"]),
    })
    if seed in _ACTIVITY_PILOT_SEEDS:
        raise ValueError("Use a fresh generation seed, distinct from the pilot seeds.")
    inputs = [Path(__file__), activity_config, ROOT / "stch_amp/config_io.py",
              ROOT / "stch_amp/gen_iter.py", ROOT / "stch_amp/train.py", center_path,
              source_dir / "intermediate/reproducibility/input_configs/iterative_generation.json",
              ROOT / "stch_amp/vae/decoder_utils.py", ROOT / "stch_amp/sequence/sequence_constraints.py",
              model / "encoder.keras", model / "decoder.keras"]
    completed = _read_json(model.parent.parent / "completed.json")["artifacts"]
    for name in ("encoder", "decoder"):
        path = model / f"{name}.keras"
        if completed.get(str(path)) != _file_digest(path):
            raise ValueError("Selected checkpoint differs from the completed training record.")
    signature = {"protocol": "activity_ep6_charge_descriptive_full_batch_v3", "seed": seed,
                 "target": 10000, "max_proposals": 100352, "proposal_batch": 512,
                 "constraints": asdict(constraints), "local_fraction": .5,
                 "local_scale": float(source["vae"]["local_scale"]),
                 "temperature": float(source["vae"]["temperature"]),
                 "inputs": {str(p): _file_digest(p) for p in inputs}}
    path = root / "input_signature.json"
    if path.exists() and _read_json(path) != signature:
        raise ValueError("Frozen full-batch inputs changed; use a new output directory.")
    _write_activity_json(path, signature)
    if stage == "prepare":
        return {"status": "ready", "vae_updates": 0, "output": str(root)}
    cohort_path = root / "cohorts.csv"
    if stage in {"generate", "all"} and not cohort_path.exists():
        import tensorflow as tf
        from stch_amp.gen_iter import _load_vae_models
        from stch_amp.reproducibility import configure_visible_gpus, set_global_determinism
        from stch_amp.sequence.fasta_utils import encode_sequences
        configure_visible_gpus(tf)
        set_global_determinism(seed, tf)
        encoder, _ = _load_vae_models(model / "encoder.keras", model / "decoder.keras", latent_dim=64, max_length=40)
        centers = pd.read_csv(center_path).sequence.tolist()
        mean, logvar, _ = encoder.predict(encode_sequences(centers, 40), batch_size=128, verbose=0)
        mean, std = np.asarray(mean), np.exp(.5 * np.asarray(logvar))
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError("Nonfinite local centers.")
        rng = np.random.default_rng(seed)
        parts = []
        accepted = 0
        for start in range(0, signature["max_proposals"], 512):
            ids = rng.integers(len(centers), size=256)
            latents = np.concatenate([rng.normal(size=(256, 64)),
                mean[ids] + signature["local_scale"] * std[ids] * rng.normal(size=(256, 64))]).astype(np.float32)
            queue = {"latents": latents, "row_seeds": rng.integers(0, 2**31, size=512, dtype=np.int64),
                "sample_id": np.asarray([f"full:{seed}:{start+i}" for i in range(512)]),
                "seed": np.full(512, seed), "latent_origin_id": np.asarray(["global"]*256 + [str(i) for i in ids]),
                "preference_index": np.arange(start, start+512)}
            directory = root / "proposals" / f"batch_{start:06d}"
            queue_path = directory / "queue.npz"
            _save_activity_queue(queue_path, queue)
            data = _decode_activity_queue(context, queue_path, decoder_path=model / "decoder.keras",
                )
            evaluations = [evaluate_sequence(s, constraints) for s in data.sequence]
            data["basic_feasible"] = [item.feasible for item in evaluations]
            data["net_charge"] = [item.metrics.get("net_charge", np.nan) for item in evaluations]
            data["charge_above_8"] = data.net_charge > 8
            data["rule_reasons"] = ["|".join(item.reasons) for item in evaluations]
            data["sampling_scope"] = ["global"]*256 + ["local"]*256
            data["accepted"] = False
            eligible = data.index[data.basic_feasible & data.sequence.str.len().between(3, 40)]
            selected = eligible[:10000-accepted]
            data.loc[selected, "accepted"] = True
            data.to_csv(directory / "outputs.csv", index=False)
            parts.append(data.loc[selected].copy())
            accepted += len(selected)
            print(f"Frozen full batch: {accepted}/10000 accepted, {start+512} proposals", flush=True)
            if accepted == 10000:
                break
        if accepted != 10000:
            raise RuntimeError("Proposal budget exhausted; no external-score selection or silent supplementation.")
        rows = pd.concat(parts, ignore_index=True).assign(arm="activity_ep6_charge_descriptive")
        rows.to_csv(cohort_path, index=False)
        _write_activity_json(root / "generation.json", {"cohort_sha256": _file_digest(cohort_path),
            "proposals": start+512, "outputs": 10000, "vae_updates": 0,
            "selection": "first basic-compliant draws; no property-score selection",
            "proposal_artifacts": {str(p): _file_digest(p) for p in (root / "proposals").glob("*/*") if p.is_file()}})
    if not cohort_path.exists():
        raise ValueError("Generate the full cohort before scoring/reporting.")
    record = _read_json(root / "generation.json")
    for artifact, digest in record["proposal_artifacts"].items():
        if _file_digest(Path(artifact)) != digest:
            raise ValueError("Proposal audit artifact changed.")
    if _file_digest(cohort_path) != record["cohort_sha256"]:
        raise ValueError("Full cohort changed after generation.")
    rows = pd.read_csv(cohort_path, keep_default_na=False)
    if len(rows) != 10000 or rows.sample_id.duplicated().any() or not rows.sequence.equals(rows.scored_sequence):
        raise ValueError("Incomplete or mismatched full output cohort.")
    return {"status": "complete", "n_generated": len(rows), "vae_updates": 0,
            "output": str(root), "cohort_sha256": record["cohort_sha256"]}


__all__ = ["run_pipeline", "run_final_harvest", "generate_activity_batch"]
