"""Outer-cycle orchestration for short-peptide generation."""

from __future__ import annotations

import json
import math
import os
from time import perf_counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..config_io import (
    file_digest as _file_sha256,
    load_config,
    resolve_path,
    validate_feedback_config,
)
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
    VAEUpdateConfig,
    VAEUpdateTrainer,
    update_vae,
)
from .candidate_evaluator import CandidateEvaluator, EvaluationBatch
from .candidate_io import FINAL_COLUMNS, atomic_json, compact_frame, mean_stch_scores, read_candidate_frame, write_compact_selection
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
    sampling_mode: str = "mixed"

    def __post_init__(self) -> None:
        if self.sampling_mode not in {"global", "mixed"}:
            raise ValueError("final_harvest.sampling_mode must be global or mixed.")
        if not isinstance(self.enabled, bool):
            raise TypeError("final_harvest.enabled must be a boolean.")
        if not isinstance(self.only_on_converged, bool):
            raise TypeError("final_harvest.only_on_converged must be a boolean.")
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

    if config.fixed_candidate_count is not None:
        if generated_count < 0:
            raise ValueError("generated_count cannot be negative.")
        return config.proposal_batch_size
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
    if config.fixed_candidate_count is not None:
        return feasible_count >= config.fixed_candidate_count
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

    if config.fixed_candidate_count is not None:
        if generated_count < 0 or selected_count < 0:
            raise ValueError("Candidate counts cannot be negative.")
        return selected_count < config.fixed_candidate_count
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
) -> dict[str, object]:
    """Summarize basic-feasible fixed VAE samples with the original monitor loss."""

    values = np.asarray(objectives, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not len(values):
        raise ValueError("Monitor objectives must have non-empty shape [N, 2].")
    if not np.all(np.isfinite(values)):
        raise ValueError("Monitor objectives contain a non-finite value.")
    feasible_mask = np.asarray(feasible, dtype=bool)
    if feasible_mask.shape != (len(values),):
        raise ValueError("Monitor feasible mask must have shape [N].")

    vectors = np.asarray(config.preference_vectors, dtype=np.float64)
    ideal = np.asarray(config.ideal_point, dtype=np.float64)
    temperature = float(config.smooth_temperature)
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
    scores += config.augmentation_weight * scaled.sum(axis=2)
    losses_by_preference = np.mean(scores, axis=0)
    mean_objectives = np.mean(property_values, axis=0)
    return {
        "monitor_scope": "basic_feasible_fixed_decoder_samples",
        "monitor_mode": "legacy",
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
    joint &= hc > 2.0
    return {"strict_species_mic_pass_fraction": species_rates,
            "strict_four_target_joint_count": int(np.count_nonzero(joint)),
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
    if not np.any(feasible):
        return False, {"monitor_rejection": "no_finite_feasible_monitor_samples"}
    metrics = _monitor_tchebycheff_metrics(
        objectives, feasible, guidance,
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


def _cycle_feedback_path(cycle_dir: Path) -> Path:
    """Read new feedback exports while retaining access to existing experiments."""
    compact = cycle_dir / "feedback_2000.csv"
    if compact.is_file():
        return compact
    path = cycle_dir / "update_2000.cvs"
    legacy = cycle_dir / "update_candidates.csv"
    return legacy if not path.is_file() and legacy.is_file() else path


def _write_cycle_candidates(
    cycle_dir: Path,
    selection: CandidateSelection,
    feedback: CandidateSelection,
    quality: CandidateQualityConfig,
    guidance: TchebycheffConfig | None = None,
) -> dict[str, object]:
    """Export ranked top candidates and the exact current/full training cohorts."""
    if guidance is not None:
        current, historical = _split_feedback_sources(feedback)
        for name, cohort, is_feedback in (
            ("candidates_10000.csv", selection, False),
            ("feedback_1000.csv", current, True),
            ("feedback_2000.csv", feedback, True),
        ):
            write_compact_selection(cycle_dir / name, cohort, guidance, feedback=is_feedback)
        return {
            "candidates_csv": str(cycle_dir / "candidates_10000.csv"),
            "candidates_saved_count": len(selection.sequences),
            "candidates_ranking": "accepted generation order; no property-score truncation",
            "current_feedback_csv": str(cycle_dir / "feedback_1000.csv"),
            "current_feedback_count": len(current.sequences),
            "feedback_candidates_csv": str(cycle_dir / "feedback_2000.csv"),
            "historical_feedback_count": len(historical.sequences),
        }
    performance = _four_target_feedback_scores(selection.records, quality)
    ranked = sorted(
        range(len(selection.sequences)),
        key=lambda index: (float(performance[index]), selection.sequences[index]),
    )[:10_000]
    feedback_by_sequence = dict(zip(feedback.sequences, feedback.records))
    top_records = []
    for rank, index in enumerate(ranked, 1):
        record = dict(selection.records[index])
        record.update(feedback_by_sequence.get(selection.sequences[index], {}))
        record.update(
            performance_rank=rank,
            feedback_four_target_score=float(performance[index]),
        )
        top_records.append(record)
    current, _ = _split_feedback_sources(feedback)
    exports = (
        ("candidates_10000.csv", tuple(selection.sequences[i] for i in ranked),
         selection.objectives[ranked], tuple(top_records)),
        ("feedback_1000.csv", current.sequences, current.objectives, current.records),
        ("update_2000.cvs", feedback.sequences, feedback.objectives, feedback.records),
    )
    for name, sequences, objectives, records in exports:
        _write_candidate_csv(
            cycle_dir / name, sequences, objectives,
            np.asarray([float(row.get("constraint_violation", 0.0)) for row in records]),
            records,
        )
    return {
        "candidates_csv": str(cycle_dir / "candidates_10000.csv"),
        "candidates_saved_count": len(ranked),
        "candidates_ranking": "four-target minimax score ascending; sequence breaks ties",
        "current_feedback_csv": str(cycle_dir / "feedback_1000.csv"),
        "current_feedback_count": len(current.sequences),
        "feedback_candidates_csv": str(cycle_dir / "update_2000.cvs"),
        "historical_feedback_count": len(feedback.sequences) - len(current.sequences),
    }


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
    feedback = read_candidate_frame(feedback_path)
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


def run_pipeline(config_path: str | Path, *, resume: bool = False,
                 resume_check: bool = False, resume_prepare: bool = False) -> dict[str, object]:
    """Run generation or recover only after validating the saved experiment."""
    if resume or resume_check or resume_prepare:
        import fcntl
        from .resume import inspect_resume
        report = inspect_resume(config_path)
        if resume_check:
            return report
        lock_path = Path(report['intermediate_dir']) / 'resume.lock'
        with lock_path.open('a', encoding='utf-8') as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError('Another resume process already holds this experiment.') from error
            return _run_pipeline(config_path, resume_report=report, prepare_only=resume_prepare)
    return _run_pipeline(config_path)


def _run_pipeline(config_path: str | Path, *, resume_report: dict | None = None,
                  prepare_only: bool = False) -> dict[str, object]:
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
    if calibration_settings.get("mode", "legacy") != "legacy" or calibration_settings.get("fixed_path") is not None:
        raise ValueError("Objective scales must be calibrated from the labeled manifests.")
    constraints = ConstraintConfig(
        **_known_kwargs(ConstraintConfig, config.get("constraints", {}))
    )
    generation_config = CandidateGenerationConfig(
        **_known_kwargs(
            CandidateGenerationConfig,
            config.get("generation", {}),
        )
    )
    fixed_count = generation_config.fixed_candidate_count
    final_harvest_config = FinalHarvestConfig(
        **_known_kwargs(
            FinalHarvestConfig,
            config.get("final_harvest", {}),
        )
    )
    stopping_config = IterationStopConfig(
        **_known_kwargs(IterationStopConfig, config.get("stopping", {}))
    )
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
    update_config = VAEUpdateConfig.from_config(config.get("vae_update", {}))
    feedback_constraints = replace(
        constraints,
        max_run_length=update_config.feedback_max_run_length,
        max_length=update_config.feedback_max_length,
    )
    validate_feedback_config(asdict(generation_config), asdict(update_config))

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
        pool = merge_feedback_pools(
            pool, archive, cycle=cycle, excluded_sequences=(validation_archive | set(feedback_use_counts)
                if fixed_count is not None else validation_archive),
        )
        return select_feedback_candidates(
            pool,
            quality_config=quality_config,
            generation_config=selection_config,
            preference_count=len(guidance_config.preference_vectors),
            diversity_reference_sequences=reference_sequences,
            constraint_config=feedback_constraints,
            composition_cluster_centroids=composition_cluster_centroids,
            cluster_cap_fraction=update_config.feedback_cluster_cap_fraction,
            proposal_budget_exhausted=proposal_budget_exhausted,
        )

    guidance_config = TchebycheffConfig(
        **_known_kwargs(TchebycheffConfig, config.get("tchebycheff", {}))
    )
    if fixed_count is not None:
        preference_count = len(guidance_config.preference_vectors)
        if generation_config.target_selected % preference_count or generation_config.historical_feedback_count % preference_count:
            raise ValueError("Fixed feedback and historical quotas must divide evenly across preferences.")
        validation_count = max(1, round(generation_config.target_selected * update_config.validation_fraction))
        if fixed_count < generation_config.target_selected + validation_count:
            raise ValueError("fixed_candidate_count must cover feedback and independent validation.")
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
    if resume_report is not None and composition_cluster_reference is not None:
        saved_reference = json.loads((Path(resume_report['intermediate_dir']) / 'composition_cluster_reference.json').read_text(encoding='utf-8'))
        for key in ('source_sha256', 'seed', 'requested_cluster_count', 'feature_names'):
            if saved_reference[key] != _jsonable(composition_cluster_reference[key]):
                raise ValueError('Composition reference changed; resume refused.')
        composition_cluster_reference = saved_reference
        composition_cluster_centroids = np.asarray(saved_reference['centroids'], dtype=np.float64)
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
    if resume_report is None and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    if resume_report is None and cycles_dir.exists() and any(cycles_dir.iterdir()):
        raise FileExistsError(f"Cycle directory is not empty: {cycles_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    if resume_report is None:
        _write_json(intermediate_dir / "resolved_config.json", config)
    if composition_cluster_reference is not None and resume_report is None:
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
        if resume_report is None:
            calibration = property_predictor.calibrate_objective_scales(
                mic_manifest_path=resolve_path(base_dir, calibration_config["mic_manifest_path"]),
                hc50_manifest_path=resolve_path(base_dir, calibration_config["hc50_manifest_path"]),
                minimum_scale=float(calibration_config.get("minimum_scale", 0.1)),
            )
        else:
            calibration = json.loads((intermediate_dir / 'objective_calibration.json').read_text(encoding='utf-8'))
            property_predictor.objective_config = RobustObjectiveConfig(**calibration['objectives'])
            signature = property_predictor.cache_signature
            signature['robust_objectives'] = calibration['objectives']
            signature['objective_calibration'] = {
                name: {key: value for key, value in detail.items() if key != 'sequences'}
                for name, detail in calibration['calibration'].items()
            }
            if _jsonable(signature) != calibration['predictor_signature']:
                raise ValueError('Predictor artifacts/runtime differ from the saved generation cache.')
            property_predictor.objective_calibration = calibration
    objective_config = property_predictor.objective_config
    if resume_report is None:
        _write_json(intermediate_dir / "objective_calibration.json", calibration)
    config["predictor"]["robust_objectives"] = asdict(objective_config)
    if resume_report is None:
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
    if resume_report is not None and evaluator.evaluator_key != resume_report['cache_key']:
        evaluator.close()
        raise ValueError('Evaluator identity differs from the original cache; resume refused.')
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
    archive = CandidateArchive()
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
        first_cycle = 0
        if resume_report is not None:
            from .resume import restore_history
            fixed_decoder_path = None
            fixed_decoder = None

            def fixed_samples(path: Path, distributed: bool = False) -> Sequence[str]:
                nonlocal fixed_decoder_path, fixed_decoder
                key = (path, distributed)
                if key != fixed_decoder_path:
                    if distributed:
                        with update_strategy.scope():
                            _, fixed_decoder = _load_vae_models(None, path,
                                latent_dim=int(vae_config['latent_dim']), max_length=update_config.max_length)
                    else:
                        _, fixed_decoder = _load_vae_models(None, path,
                            latent_dim=int(vae_config['latent_dim']), max_length=update_config.max_length)
                    fixed_decoder_path = key
                return generate_fixed_vae_samples(path, latent_dim=int(vae_config['latent_dim']),
                    sample_count=stopping_config.monitor_sample_count, max_length=update_config.max_length,
                    temperature=float(vae_config.get('temperature', .85)), seed=stopping_config.monitor_seed,
                    loaded_decoder=fixed_decoder)

            def replay(number, batch, decoded, encoder_path, decoder_path, centres, origins, count):
                from .resume import load_historical_kernel
                historical_kernel = load_historical_kernel(config_path, resume_report)
                replay_guidance_config = (
                    replace(guidance_config, show_progress=False)
                    if count > generation_config.guidance_batch_size else guidance_config
                )
                encoder = None
                workers = []
                for index, device in enumerate(guidance_devices):
                    with tf.device(device):
                        loaded, decoder = _load_vae_models(encoder_path if index == 0 else None, decoder_path,
                            latent_dim=int(vae_config['latent_dim']), max_length=update_config.max_length)
                    if index == 0:
                        encoder = loaded
                    worker = GuidanceWorker(device, decoder, guidance_predictors[index])
                    if historical_kernel is not None:
                        with tf.device(device):
                            worker.kernels[(replay_guidance_config, int(vae_config['latent_dim']), False)] = historical_kernel(
                                decoder, guidance_predictors[index], replay_guidance_config, int(vae_config['latent_dim']))
                    workers.append(worker)
                result = _generate_vae_population_result(decoder_path,
                    property_predictor=property_predictor, guidance_config=guidance_config,
                    encoder_path=encoder_path, latent_center_sequences=centres, latent_center_origin_ids=origins,
                    latent_dim=int(vae_config['latent_dim']), population_size=count, max_length=update_config.max_length,
                    feedback_max_length=update_config.feedback_max_length, temperature=float(vae_config.get('temperature', .85)),
                    oversample_factor=1, local_fraction=float(vae_config.get('local_fraction', .7)),
                    local_scale=float(vae_config.get('local_scale', .35)), max_batches=1,
                    seed=generation_config.seed + number * 10000 + batch, preference_offset=decoded,
                    loaded_encoder=encoder, loaded_decoder=workers[0].decoder, guidance_workers=tuple(workers),
                    guidance_batch_size=generation_config.guidance_batch_size,
                    independent_row_seeds=generation_config.decoder_rng_mode == 'per_row')
                _write_json(intermediate_dir / 'resume' / f'replay_cycle_{number:03d}_batch_{batch:03d}_{os.getpid()}.json', {
                    'sequences': result.sequences, 'history': result.latent_history,
                    'guidance': result.latent_guidance,
                })
                return result

            restored = restore_history(config_path, config, resume_report, guidance_config,
                generation_config, quality_config, update_config, fixed_samples, replay)
            archive = restored['archive']
            validation_archive = restored['validation_archive']
            feedback_use_counts = restored['feedback_use_counts']
            recent_feedback = restored['recent_feedback']
            latent_centres, latent_centre_origins = restored['latent_centres'], restored['latent_centre_origins']
            current_encoder, current_decoder = restored['current_encoder'], restored['current_decoder']
            active_weights_training_cycle = restored['active_weights_training_cycle']
            cycle_summaries = restored['cycle_summaries']
            first_cycle = len(cycle_summaries)
            last = cycle_summaries[-1] if cycle_summaries else None
            if last is not None:
                previous_tchebycheff_loss = float(last['stopping']['metrics']['current_tchebycheff_loss'])
                stagnant_count = int(last['stopping']['stagnant_count'])
                effective_update_count = int(last['vae_update_result']['effective_update_count'])
            best_path = output_dir / 'best_checkpoint.json'
            best_checkpoint = json.loads(best_path.read_text(encoding='utf-8')) if best_path.exists() else None
            if best_checkpoint:
                if (int(best_checkpoint['cycle']) > first_cycle
                    or (fixed_count is None and int(best_checkpoint['cycle']) == first_cycle)):
                    raise ValueError('Best checkpoint points to an incomplete cycle; resume refused.')
                for kind in ('encoder', 'decoder'):
                    if _file_sha256(Path(best_checkpoint[kind])) != best_checkpoint[f'{kind}_sha256']:
                        raise ValueError('Best checkpoint weights changed; resume refused.')
            stop_reason = last['stopping']['reason'] if last is not None and last['stopping']['should_stop'] else None
            if prepare_only:
                return {'status': 'resume_prepared', 'cycles_completed': first_cycle,
                        'next_cycle': first_cycle, 'archive_count': len(archive),
                        'stagnant_count': stagnant_count, 'effective_update_count': effective_update_count}
            incomplete = cycles_dir / f'cycle_{first_cycle:03d}'
            if incomplete.exists():
                from datetime import datetime, timezone
                archived = intermediate_dir / 'resume' / ('failed_' + incomplete.name + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
                incomplete.rename(archived)
                print(f'Preserved incomplete cycle: {archived}', flush=True)
            print(f'Resuming at cycle={first_cycle:03d}; archive={len(archive)}; stagnant={stagnant_count}.', flush=True)
        cycles: Sequence[int] = range(first_cycle, first_cycle if stop_reason else stopping_config.max_cycles)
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
            loaded_input_encoder, loaded_input_decoder = current_encoder, current_decoder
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
            )
            fixed_batch = evaluator.evaluate(fixed_sequences)
            fixed_metrics = _write_scored_batch(
                None,
                fixed_batch,
                quality_config,
            )
            fixed_metrics.update(_strict_monitor_metrics(fixed_batch, quality_config))
            monitor_metrics = _monitor_tchebycheff_metrics(
                fixed_batch.objectives,
                fixed_batch.feasible,
                guidance_config,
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

            pool = CandidatePool()
            admission_diversity = _DiversityIndex(generation_config.diversity_identity_threshold)
            for previous_feedback in recent_feedback[-generation_config.recent_feedback_cycles:]:
                for sequence in previous_feedback:
                    admission_diversity.add(sequence)
            raw_count = 0
            raw_lengths: list[int] = []
            batch_index = 0
            batch_metrics: list[dict[str, object]] = []
            guidance_history: list[dict[str, object]] = []
            feedback_selection = (select_cycle_feedback(pool) if fixed_count is None else
                CandidateSelection((), np.empty((0, 2)), (), np.empty(0, dtype=np.int32),
                                   np.empty(0), {"target_reached": False}))
            last_selection_batch = 0
            feasible_sequences: set[str] = set()
            feedback_selection_batches: list[int] = []
            while True:
                should_generate = _should_generate_more(
                    raw_count,
                    len(pool) if fixed_count is not None else len(feedback_selection.sequences),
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
                    None,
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
                if fixed_count is None:
                    guidance_history.extend({**row, "batch": batch_index} for row in generation.latent_history)
                prediction_started = perf_counter()
                batch = evaluator.evaluate(generation.sequences)
                optimized_prediction_seconds = perf_counter() - prediction_started
                metrics["optimized_prediction_cache"] = dict(evaluator.last_cache_stats)
                admitted = []
                rejected_basic = rejected_similarity = 0
                for index, (sequence, record) in enumerate(zip(batch.sequences, batch.records)):
                    if fixed_count is not None and len(pool) + len(admitted) >= fixed_count:
                        break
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
                if fixed_count is None and _feedback_selection_due(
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
                (atomic_json if fixed_count is not None else _write_json)(cycle_dir / ("summary.json" if fixed_count is not None else "candidate_collection.json"), {
                    "status": "collecting", "cycle": cycle,
                    "complete": False, "raw_decoded_count": raw_count,
                    "batch_count": batch_index,
                    "basic_feasible_count": len(feasible_sequences),
                    "feedback_candidate_count": len(feedback_selection.sequences),
                })

            if fixed_count is not None:
                feedback_selection = select_cycle_feedback(pool)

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
            feedback_selection = replace(feedback_selection, records=tuple(
                {**record, "feedback_previous_use_count": feedback_use_counts.get(sequence, 0)}
                for sequence, record in zip(feedback_selection.sequences, feedback_selection.records)
            ))
            current_selection, historical_selection = _split_feedback_sources(feedback_selection)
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
            candidate_exports = _write_cycle_candidates(
                cycle_dir, selection, feedback_selection, quality_config,
                guidance=guidance_config if fixed_count is not None else None,
            )
            if fixed_count is None:
                _write_guidance_history(cycle_dir / "latent_guidance_history.csv", guidance_history)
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
            if fixed_count is not None:
                collection_metrics.update(
                    collection_target="fixed_basic_feasible_candidates",
                    stopped_after_target_reached=len(selection.sequences) == fixed_count,
                    maximum_proposals=None,
                    mean_stch_score=float(np.mean(mean_stch_scores(selection.objectives, guidance_config))),
                    stch_by_preference=[float(np.mean(selection.scores[selection.preference_indices == p]))
                        if np.any(selection.preference_indices == p) else None
                        for p in range(len(guidance_config.preference_vectors))],
                    candidate_quality=_strict_monitor_metrics(EvaluationBatch(
                        selection.sequences, selection.objectives, np.zeros(len(selection.sequences)),
                        np.ones(len(selection.sequences), dtype=bool), selection.records), quality_config),
                )
                collection_metrics.pop("batches", None)
            else:
                _write_json(cycle_dir / "candidate_collection.json", {
                "complete": True,
                "raw_decoded_count": raw_count,
                "batch_count": batch_index,
                "basic_feasible_count": len(selection.sequences),
                "feedback_candidate_count": len(feedback_selection.sequences),
                **candidate_exports,
                })
            validation_sequences: tuple[str, ...] = ()
            if feedback_selection.metrics["target_reached"]:
                validation_sequences = _generated_validation_candidates(
                    pool, excluded_sequences=set(archive.arrays()[0]) | set(feedback_selection.sequences) | validation_archive,
                    count=max(1, round(generation_config.target_selected * update_config.validation_fraction)),
                    seed=update_config.seed + cycle,
                )
                validation_archive.update(validation_sequences)
            archive.add_selection(selection)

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
                    "feedback_candidates_csv": candidate_exports["feedback_candidates_csv"],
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
                and len(feasible_sequences) >= (fixed_count or generation_config.min_feasible_before_selection)
                and len(feedback_selection.sequences) == generation_config.target_selected
                and feedback_selection.metrics["target_reached"]
                and not stop.should_stop
            )
            if should_update:
                if fixed_count is not None:
                    atomic_json(cycle_dir / "summary.json", {
                        "cycle": cycle, "status": "training_started", "training_started": True,
                        "feedback_sha256": _file_sha256(_cycle_feedback_path(cycle_dir)),
                        "validation_sequences": list(validation_sequences),
                    })
                    for sequence in feedback_selection.sequences:
                        feedback_use_counts[sequence] = feedback_use_counts.get(sequence, 0) + 1
                update_started = perf_counter()
                candidate = update_vae(
                    current_encoder,
                    current_decoder,
                    current_selection.sequences,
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
                    config=replace(
                        update_config,
                        seed=update_config.seed + cycle,
                    ),
                    guidance_config=guidance_config,
                    **({"save_metadata": False} if fixed_count is not None else {}),
                )
                vae_update_seconds = perf_counter() - update_started
                update_result = _jsonable(candidate)
                update_result["trainer_accepted"] = bool(candidate.accepted)
                update_result["monitor_accepted"] = False
                if fixed_count is None:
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
                        )
                        post_batch = evaluator.evaluate(post_sequences)
                        post_metrics = _write_scored_batch(None, post_batch, quality_config)
                        post_metrics.update(_strict_monitor_metrics(post_batch, quality_config))
                        post_metrics.update(
                            measurement_scope="fixed_decoder_samples",
                            seed=stopping_config.monitor_seed,
                            raw_length_metrics=_summarize_decoded_lengths(
                                [len(sequence) for sequence in post_sequences],
                                feedback_max_length=update_config.feedback_max_length,
                                decoder_max_length=update_config.max_length,
                            ),
                        )
                        update_result["post_update_fixed_metrics"] = post_metrics
                        update_result["pre_update_mic_components"] = fixed_metrics[
                            "mic_prediction_components_by_species"
                        ]
                        update_result["post_update_mic_components"] = post_metrics[
                            "mic_prediction_components_by_species"
                        ]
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

            cycle_summary = {
                "cycle": cycle,
                "timing_seconds": {
                    "cycle_total": perf_counter() - cycle_started,
                    "vae_update": vae_update_seconds,
                    "proposal_batches": collection_metrics["timing_seconds"],
                },
                "fixed_sample_metrics": fixed_metrics,
                "candidate_collection": collection_metrics,
                "candidate_exports": candidate_exports,
                "basic_candidate_count": len(selection.sequences),
                "feedback_candidate_count": len(feedback_selection.sequences),
                "cross_cycle_candidate_count": len(archive),
                "vae_updated": vae_updated,
                "active_encoder_after_cycle": str(current_encoder),
                "active_decoder_after_cycle": str(current_decoder),
                "latent_centres_for_next_cycle": len(latent_centres),
                "validation_sequences": list(validation_sequences),
                "vae_update_result": update_result,
                "stopping": _jsonable(stop),
            }
            if fixed_count is not None:
                cycle_summary.update(status="complete", training_started=should_update,
                    input_encoder=str(loaded_input_encoder), input_decoder=str(loaded_input_decoder))
                if should_update:
                    cycle_summary["feedback_sha256"] = _file_sha256(_cycle_feedback_path(cycle_dir))
                metrics = update_result.get("metrics", {})
                for name in ("training_sequences", "validation_sequences", "short_peptide_replay_sequences"):
                    metrics.pop(name, None)
            cycle_summaries.append(cycle_summary)
            (atomic_json if fixed_count is not None else _write_json)(cycle_dir / "summary.json", cycle_summary)
            from .resume import save_resume_cycle
            cache_connection = getattr(getattr(evaluator, 'cache', None), 'connection', None)
            cache_rowid = (cache_connection.execute('SELECT COALESCE(MAX(rowid),0) FROM predictions WHERE evaluator_key=?',
                           (evaluator.evaluator_key,)).fetchone()[0] if cache_connection is not None else 0)
            save_resume_cycle(intermediate_dir, config_path, cycle_summary, selection, evaluator.evaluator_key, cache_rowid)
            previous_tchebycheff_loss = monitor_loss
            print(
                f"cycle={cycle:03d} decoded={raw_count} "
                f"basic_candidates={len(selection.sequences)} "
                f"vae_updated={vae_updated} stagnant={stagnant_count}"
            )
            if (
                (fixed_count is not None or raw_count >= generation_config.max_proposals)
                and not feedback_selection.metrics["target_reached"]
            ):
                stop_reason = ("constrained_feedback_shortfall_in_fixed_cohort" if fixed_count is not None
                               else "constrained_feedback_shortfall_at_proposal_cap")
                if fixed_count is not None and feedback_selection.metrics.get("solver_status") not in (
                    2, "insufficient_candidates", "insufficient_high_performance_candidates",
                ):
                    stop_reason = "feedback_solver_unresolved"
                break
            if stop.should_stop:
                stop_reason = stop.reason
                break
        if best_checkpoint is not None:
            current_encoder = Path(str(best_checkpoint["encoder"]))
            current_decoder = Path(str(best_checkpoint["decoder"]))
        if fixed_count is None and _final_harvest_should_run(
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
            if not guidance_workers:
                decoders = [harvest_decoder]
                for device in guidance_devices[1:]:
                    with tf.device(device):
                        _, replica_decoder = _load_vae_models(None, current_decoder,
                            latent_dim=int(vae_config['latent_dim']), max_length=update_config.max_length)
                    decoders.append(replica_decoder)
                guidance_workers = tuple(GuidanceWorker(device, decoder, predictor)
                    for device, decoder, predictor in zip(guidance_devices, decoders, guidance_predictors, strict=True))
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
                    _cycle_feedback_path(cycles_dir / f"cycle_{int(best_checkpoint['cycle']):03d}")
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
    if fixed_count is None:
        _write_all_candidates(output_dir, archive)
    summary = {
        "config": str(Path(config_path).resolve()),
        "objective_count": 2,
        "objectives": [
            "F1=pessimistic MIC target loss with support penalty",
            "F2=pessimistic HC50 target loss with support penalty",
        ],
        "robust_objective_config": asdict(objective_config),
        "cycles_completed": len(cycle_summaries),
        "stop_reason": stop_reason,
        "all_candidate_count": len(archive),
        "global_selection": None,
        "selected_candidate_count": None,
        "selected_candidates_csv": None,
        "final_harvest": final_harvest_summary,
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
    if fixed_count is not None:
        summary["cycles"] = [{"cycle": item["cycle"], "summary_path": str(
            cycles_dir / f"cycle_{int(item['cycle']):03d}" / "summary.json")} for item in cycle_summaries]
        summary["all_candidates_csv"] = summary["all_candidates_fasta"] = None
        summary["output_schema"] = "compact_v2"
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
    feedback_path = Path(best.get(
        "feedback_candidates_csv",
        _cycle_feedback_path(source_dir / "intermediate" / "cycles" / f"cycle_{int(best['cycle']):03d}"),
    ))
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
    update_config = VAEUpdateConfig.from_config(config["vae_update"])
    guidance_config = TchebycheffConfig(
        **_known_kwargs(TchebycheffConfig, config["tchebycheff"])
    )
    quality_config = CandidateQualityConfig(
        **_known_kwargs(CandidateQualityConfig, config["candidate_selection"])
    )
    constraints = ConstraintConfig(
        **_known_kwargs(ConstraintConfig, config["constraints"])
    )
    objective_config = RobustObjectiveConfig(
        **_known_kwargs(RobustObjectiveConfig, config["predictor"]["robust_objectives"])
    )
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
        path = _cycle_feedback_path(
            source_dir / "intermediate" / "cycles" / f"cycle_{int(cycle['cycle']):03d}",
        )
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
    context: Mapping[str, Any], queue_path: Path | None, *, decoder_path: Path,
    latent_output_path: Path | None = None,
    queue_arrays: Mapping[str, np.ndarray] | None = None,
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
    if queue_arrays is None:
        if queue_path is None:
            raise ValueError("A saved queue or in-memory queue is required.")
        with np.load(queue_path, allow_pickle=False) as saved:
            arrays = {name: saved[name] for name in saved.files}
    else:
        arrays = dict(queue_arrays)
    latents = arrays["latents"]
    lengths = infer_decoder_lengths(np.asarray(decoder.predict(latents, batch_size=128, verbose=0)))
    sequences = sample_decoder(decoder, latents, lengths,
        temperature=float(source["vae"]["temperature"]), row_seeds=arrays["row_seeds"],
        sampling_mode="stateless_gumbel")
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


def _score_final_activity_cohort(
    source_dir: Path, output: Path, source: Mapping[str, Any],
    sequences: Sequence[str], constraints: ConstraintConfig,
) -> pd.DataFrame:
    """Score a sealed cohort with frozen internal predictors, preserving every row."""
    calibration = json.loads((source_dir / "intermediate/objective_calibration.json").read_text(encoding="utf-8"))
    objective = RobustObjectiveConfig(**calibration["objectives"])
    predictor = _build_property_predictor(Path(__file__).resolve().parents[2], source["predictor"], objective)
    signature = dict(predictor.cache_signature)
    signature["robust_objectives"] = calibration["objectives"]
    signature["objective_calibration"] = {
        name: {key: value for key, value in detail.items() if key != "sequences"}
        for name, detail in calibration["calibration"].items()
    }
    if _jsonable(signature) != calibration["predictor_signature"]:
        raise ValueError("Final internal predictors differ from the frozen iteration predictors.")
    predictor.objective_calibration = calibration
    input_path = output / "input_signature.json"
    protocol = json.loads(input_path.read_text(encoding="utf-8")).get("protocol") if input_path.is_file() else None
    cache_dir = output / ".cache" if protocol == "best_checkpoint_final_10000_v1" else output
    evaluator = CandidateEvaluator(property_predictor=predictor, constraint_config=constraints,
                                   cache_path=cache_dir / "predictions.sqlite", cache_namespace="final-internal-v2")
    try:
        batches = [evaluator.evaluate(sequences[start:start + 512]) for start in range(0, len(sequences), 512)]
        objectives = np.concatenate([batch.objectives for batch in batches])
        records = tuple(record for batch in batches for record in batch.records)
        if not all(np.all(batch.feasible) for batch in batches):
            raise ValueError("The sealed final cohort contains an infeasible sequence.")
        return compact_frame(sequences, objectives, records,
            TchebycheffConfig(**_known_kwargs(TchebycheffConfig, source["tchebycheff"])))
    finally:
        evaluator.close()


def _generate_compact_activity_batch(
    context: Mapping[str, Any], source: Mapping[str, Any], signature: Mapping[str, Any],
    constraints: ConstraintConfig, *, stage: str,
) -> dict[str, Any]:
    """Keep only a resumable queue state and the sealed nine-column final cohort."""
    from ..config_io import file_digest
    from ..sequence.sequence_constraints import evaluate_sequence
    output, source_dir = Path(context["root"]), Path(context["source_dir"])
    model = Path(context["model_dir"])
    direct_best = signature.get("protocol") == "best_checkpoint_final_10000_v1"
    basename = "final_10000" if direct_best else "cohorts"
    encoder_path = Path(context.get("encoder_path", model / "encoder.keras"))
    decoder_path = Path(context.get("decoder_path", model / "decoder.keras"))
    state_path, cohort_path = output / "generation_state.json", output / f"{basename}.csv"
    metadata_path = output / "generation.json"
    signature_hash = file_digest(output / "input_signature.json")

    def record_final_result(proposals: int) -> None:
        atomic_json(state_path, {"complete": True, "input_sha256": signature_hash, "next_start": proposals})
        run_path = source_dir / "generation/run_summary.json"
        if run_path.is_file():
            run = json.loads(run_path.read_text(encoding="utf-8"))
            run["final_result"] = {"csv": str(cohort_path), "fasta": str(output / f"{basename}.fasta"),
                                   "summary": str(metadata_path),
                                   "model_paths": {"encoder": str(encoder_path), "decoder": str(decoder_path)}}
            atomic_json(run_path, run)

    if stage == "prepare":
        return {"status": "ready", "output": str(output), "vae_updates": 0}
    if metadata_path.is_file():
        record = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (record.get("input_sha256") != signature_hash or file_digest(cohort_path) != record["cohort_sha256"]
            or file_digest(output / f"{basename}.fasta") != record["fasta_sha256"]):
            raise ValueError("Completed final cohort or its inputs changed.")
        frame = pd.read_csv(cohort_path)
        if tuple(frame.columns) != FINAL_COLUMNS or len(frame) != 10000:
            raise ValueError("Final result must have exactly 10000 rows and nine columns.")
        record_final_result(int(record["proposals"]))
        return {"status": "complete", "n_generated": 10000, "vae_updates": 0, "output": str(output)}
    rng = np.random.default_rng(signature["seed"])
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    if state and state.get("input_sha256") != signature_hash:
        raise ValueError("Final generation state belongs to different inputs.")
    sequences = state.get("sequences", [])
    start = int(state.get("next_start", 0))
    if state:
        rng.bit_generator.state = state["rng_state"]
    if len(sequences) > 10000 or start < 0 or start % 512:
        raise ValueError("Invalid final generation state.")
    if len(sequences) < 10000:
        import tensorflow as tf
        configure_visible_gpus(tf)
        set_global_determinism(signature["seed"], tf)
        from ..sequence.fasta_utils import encode_sequences
        encoder, _ = _load_vae_models(encoder_path, decoder_path, latent_dim=64, max_length=40)
        centers = pd.read_csv(Path(context["reference_dir"]) / "control_centers.csv").sequence.tolist()
        mean, logvar, _ = encoder.predict(encode_sequences(centers, 40), batch_size=128, verbose=0)
        mean, std = np.asarray(mean), np.exp(.5 * np.asarray(logvar))
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError("Nonfinite local centers.")
        for offset in range(start, signature["max_proposals"], 512):
            ids = rng.integers(len(centers), size=256)
            latents = np.concatenate([rng.normal(size=(256, 64)),
                mean[ids] + signature["local_scale"] * std[ids] * rng.normal(size=(256, 64))]).astype(np.float32)
            arrays = {"latents": latents, "row_seeds": rng.integers(0, 2**31, size=512, dtype=np.int64),
                "sample_id": np.asarray([f"full:{signature['seed']}:{offset+i}" for i in range(512)]),
                "seed": np.full(512, signature["seed"]),
                "latent_origin_id": np.asarray(["global"]*256 + [str(i) for i in ids]),
                "preference_index": np.arange(offset, offset+512)}
            data = _decode_activity_queue(context, None, decoder_path=decoder_path, queue_arrays=arrays)
            if len(data) != 512 or not data.sequence.equals(data.scored_sequence):
                raise ValueError("Final decoder rows differ from the frozen queue.")
            accepted = [s for s in data.sequence if 3 <= len(s) <= 40 and evaluate_sequence(s, constraints).feasible]
            sequences.extend(accepted[:10000-len(sequences)])
            start = offset + 512
            atomic_json(state_path, {"input_sha256": signature_hash, "next_start": start,
                "rng_state": rng.bit_generator.state, "sequences": sequences})
            if len(sequences) == 10000:
                break
    if len(sequences) != 10000:
        raise RuntimeError("Final sampling budget exhausted before the frozen cohort reached 10000 rows.")
    frame = _score_final_activity_cohort(source_dir, output, source, sequences, constraints)
    if tuple(frame.columns) != FINAL_COLUMNS or len(frame) != 10000 or frame.sequence.tolist() != sequences:
        raise ValueError("Final scoring changed the sealed cohort or its schema.")
    temporary = output / f"{basename}.pending.csv"
    frame.to_csv(temporary, index=False)
    os.replace(temporary, cohort_path)
    write_fasta(((f"final_{i+1:05d}", s) for i, s in enumerate(sequences)), output / f"{basename}.fasta")
    atomic_json(metadata_path, {"input_sha256": signature_hash, "cohort_sha256": file_digest(cohort_path),
        "fasta_sha256": file_digest(output / f"{basename}.fasta"), "proposals": start, "outputs": 10000,
        "vae_updates": 0, "selection": "first basic-compliant draws; duplicates retained; scoring after sealing",
        "source_best_checkpoint": str(source_dir / "generation/best_checkpoint.json"),
        "source_best_cycle": context.get("best_cycle"),
        "source_weights_training_cycle": context.get("weights_training_cycle"),
        "sampling": {name: signature[name] for name in (
            "seed", "local_scale", "max_proposals", "local_fraction", "temperature", "proposal_batch",
        ) if name in signature},
        "model_paths": {"encoder": str(encoder_path), "decoder": str(decoder_path)},
        "model_sha256": {"encoder": file_digest(encoder_path), "decoder": file_digest(decoder_path)}})
    record_final_result(start)
    return {"status": "complete", "n_generated": 10000, "vae_updates": 0, "output": str(output)}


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
    from ..train import ACTIVITY_CONFIG, _ACTIVITY_PILOT_SEEDS, _generation_source, _prepare_pipeline_references
    ROOT = Path(__file__).resolve().parents[2]
    if stage not in {"prepare", "generate", "all"}:
        raise ValueError("Frozen generation supports prepare/generate/all only.")
    root = output.resolve()
    source_dir = source_dir.resolve()
    activity_config = activity_config.resolve() if activity_config is not None else ACTIVITY_CONFIG
    config, base = load_config(activity_config)
    direct_best = checkpoint_dir is None
    model = checkpoint_dir.resolve() if checkpoint_dir is not None else source_dir / "generation"
    center_path = (root / ".cache/reference/control_centers.csv" if direct_best else
                   source_dir / "training/measured_activity/reference/control_centers.csv")
    context = {"config": config, "base": base, "root": root, "source_dir": source_dir,
               "reference_dir": center_path.parent, "model_dir": model,
               "activity_config_path": activity_config}
    root.mkdir(parents=True, exist_ok=True)
    source, best = _generation_source(context)
    if direct_best:
        if not {"encoder", "decoder", "encoder_sha256", "decoder_sha256", "cycle"}.issubset(best):
            raise ValueError("Final generation requires a valid best_checkpoint.json with model paths and checksums.")
        for name in ("encoder", "decoder"):
            path = Path(best[name])
            if not path.is_absolute():
                path = resolve_path(ROOT, path)
            if not path.is_file() or best.get(f"{name}_sha256") != _file_digest(path):
                raise ValueError(f"Best {name} checkpoint is missing or differs from its recorded checksum.")
            context[f"{name}_path"] = path
        context["best_cycle"] = int(best["cycle"])
        context["weights_training_cycle"] = best.get("weights_training_cycle")
        center_inputs = [source_dir / "generation/best_checkpoint.json",
            source_dir / "training/properties/mic_split_manifest.csv",
            source_dir / "training/properties/hc50_split_manifest.csv", ROOT / "stch_amp/train.py",
            Path(__file__), Path(__file__).with_name("candidate_selection.py")]
        feedback = Path(best.get("feedback_candidates_csv", _cycle_feedback_path(
            source_dir / "intermediate/cycles" / f"cycle_{int(best['cycle']):03d}")))
        center_inputs.append(feedback)
        center_signature = {str(p): _file_digest(p) for p in center_inputs}
        center_record = center_path.parent / "input_signature.json"
        if center_record.exists():
            record = _read_json(center_record)
            if record["inputs"] != center_signature or record["centers_sha256"] != _file_digest(center_path):
                raise ValueError("Final local-center inputs changed; use a fresh output directory.")
        else:
            if center_path.exists():
                raise ValueError("Final local centers have no input signature.")
            _prepare_pipeline_references(context, local_centers_only=True)
            _write_activity_json(center_record, {"inputs": center_signature, "centers_sha256": _file_digest(center_path)})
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
              *[Path(context.get(f"{name}_path", model / f"{name}.keras")) for name in ("encoder", "decoder")]]
    if direct_best:
        inputs.extend([source_dir / "generation/best_checkpoint.json", center_record])
    else:
        completed = _read_json(model.parent.parent / "completed.json")["artifacts"]
        for name in ("encoder", "decoder"):
            path = model / f"{name}.keras"
            if completed.get(str(path)) != _file_digest(path):
                raise ValueError("Selected checkpoint differs from the completed training record.")
    signature = {"protocol": ("best_checkpoint_final_10000_v1" if direct_best else "activity_ep6_charge_descriptive_full_batch_v3"), "seed": seed,
                 "target": 10000, "max_proposals": 100352, "proposal_batch": 512,
                 "constraints": asdict(constraints), "local_fraction": .5,
                 "local_scale": float(source["vae"]["local_scale"]),
                 "temperature": float(source["vae"]["temperature"]),
                 "inputs": {str(p): _file_digest(p) for p in inputs}}
    compact_output = direct_best or source.get("generation", {}).get("fixed_candidate_count") is not None
    if compact_output:
        signature["output_schema"] = "compact_final_v2"
        prediction_inputs = [source_dir / "intermediate/objective_calibration.json",
                             Path(__file__).with_name("candidate_io.py")]
        for kind in ("mic", "hc50"):
            prediction_inputs.extend(Path(p) for p in source["predictor"][f"{kind}_model_paths"])
            prediction_inputs.append(Path(source["predictor"][f"{kind}_metadata_path"]))
        prediction_inputs.extend([
            Path(source["predictor"]["support_path"]),
            ROOT / "stch_amp/predictors/property_model.py", ROOT / "stch_amp/predictors/prott5.py",
            ROOT / "stch_amp/vae/seq_vae.py", ROOT / "stch_amp/vae/tchebycheff.py",
            ROOT / "stch_amp/generation/candidate_evaluator.py",
        ])
        signature["inputs"].update({str(p): _file_digest(p) for p in prediction_inputs})
    path = root / "input_signature.json"
    if path.exists() and _read_json(path) != signature:
        raise ValueError("Frozen full-batch inputs changed; use a new output directory.")
    _write_activity_json(path, signature)
    if compact_output:
        return _generate_compact_activity_batch(context, source, signature, constraints, stage=stage)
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
