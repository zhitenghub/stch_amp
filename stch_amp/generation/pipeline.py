"""Outer-cycle orchestration for short-peptide generation."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..config_io import load_config, resolve_path
from ..gen_iter import (
    _generate_vae_population_result,
    _jsonable,
    _known_kwargs,
    _load_vae_models,
    _summarize_decoded_lengths,
    _write_candidate_csv,
    _write_all_candidates,
    _write_guidance_history,
    _write_independent_audit,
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
    sample_replay_sequences,
    update_vae,
)
from .candidate_evaluator import CandidateEvaluator
from .candidate_quality import CandidateQualityConfig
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
)
from .parallel_guidance import GuidanceWorker
from .progress import IterationStopConfig, assess_iteration_stop


def _validate_decoder_length_mode(
    decoder_path: Path,
    *,
    expected_training_max_length_limit: int | None = None,
) -> None:
    """Reject incompatible VAE checkpoints before generation starts."""

    metadata_path = decoder_path.parent / "vae_metadata.json"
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
) -> dict[str, object]:
    """Summarize property losses for basic-feasible fixed VAE samples."""

    values = np.asarray(objectives, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not len(values):
        raise ValueError("Monitor objectives must have non-empty shape [N, 2].")
    if not np.all(np.isfinite(values)):
        raise ValueError("Monitor objectives contain a non-finite value.")
    feasible_mask = np.asarray(feasible, dtype=bool)
    if feasible_mask.shape != (len(values),):
        raise ValueError("Monitor feasible mask must have shape [N].")
    property_values = values[feasible_mask]
    if not len(property_values):
        raise ValueError(
            "Monitor has no basic-feasible samples with property predictions."
        )

    vectors = np.asarray(config.preference_vectors, dtype=np.float64)
    ideal = np.asarray(config.ideal_point, dtype=np.float64)
    scaled = vectors[None, :, :] * (
        property_values[:, None, :] - ideal[None, None, :]
    )
    temperature = float(config.smooth_temperature)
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
        "monitor_scored_sample_count": int(len(property_values)),
        "monitor_tchebycheff_loss": float(np.mean(losses_by_preference)),
        "monitor_tchebycheff_loss_by_preference": [
            float(value) for value in losses_by_preference
        ],
        "monitor_mean_mic_objective": float(mean_objectives[0]),
        "monitor_mean_hc50_objective": float(mean_objectives[1]),
    }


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
                "source_cycle": cycle,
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


def _build_property_predictors(
    base_dir: Path,
    predictor_config: Mapping[str, Any],
    objective_config: RobustObjectiveConfig,
    *,
    include_audit: bool = True,
    audit_device: str | None = None,
) -> tuple[
    DifferentiablePropertyPredictor,
    DifferentiablePropertyPredictor | None,
]:
    primary = DifferentiablePropertyPredictor(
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
    audit_values = predictor_config.get("audit") if include_audit else None
    if not isinstance(audit_values, Mapping):
        return primary, None
    def build_audit() -> DifferentiablePropertyPredictor:
        return DifferentiablePropertyPredictor(
            mic_model_paths=[
                resolve_path(base_dir, audit_values["mic_model_path"])
            ],
            mic_metadata_path=resolve_path(
                base_dir,
                predictor_config["mic_metadata_path"],
            ),
            hc50_model_paths=[
                resolve_path(base_dir, audit_values["hc50_model_path"])
            ],
            hc50_metadata_path=resolve_path(
                base_dir,
                predictor_config["hc50_metadata_path"],
            ),
            objective_config=replace(
                objective_config,
                uncertainty_weight=0.0,
                ood_penalty_weight=0.0,
            ),
        )

    if audit_device is None:
        audit = build_audit()
    else:
        import tensorflow as tf

        with tf.device(audit_device):
            audit = build_audit()
    return primary, audit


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


def run_pipeline(config_path: str | Path) -> dict[str, object]:
    """Run iterative generation and periodic property-aware VAE updates."""

    config, base_dir = load_config(config_path)
    pipeline_config = config["pipeline"]
    predictor_config = config["predictor"]
    vae_config = config["vae"]
    objective_config = RobustObjectiveConfig(
        **_known_kwargs(
            RobustObjectiveConfig,
            predictor_config.get("robust_objectives", {}),
        )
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
    update_config = VAEUpdateConfig(
        **_known_kwargs(VAEUpdateConfig, config.get("vae_update", {}))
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

    def select_cycle_feedback(
        pool: CandidatePool, reference_sequences: Sequence[str] = (),
    ) -> CandidateSelection:
        return select_feedback_candidates(
            pool,
            quality_config=quality_config,
            generation_config=generation_config,
            preference_count=len(guidance_config.preference_vectors),
            length_bands=update_config.feedback_length_bands,
            diversity_reference_sequences=reference_sequences,
            constraint_config=feedback_constraints,
            composition_cluster_centroids=composition_cluster_centroids,
            cluster_cap_fraction=update_config.feedback_cluster_cap_fraction,
            rank_by_stch=update_config.feedback_rank_by_stch,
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
        property_predictor, audit_predictor = _build_property_predictors(
            base_dir,
            predictor_config,
            objective_config,
            include_audit=False,
        )
    guidance_predictors = [property_predictor]
    for device in guidance_devices[1:]:
        with tf.device(device):
            replica, _ = _build_property_predictors(
                base_dir,
                predictor_config,
                objective_config,
                include_audit=False,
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
    _validate_decoder_length_mode(
        current_decoder,
        expected_training_max_length_limit=update_config.feedback_max_length,
    )
    replay_path = resolve_path(base_dir, vae_config["replay_csv"])
    replay_pool: list[str] | None = None
    archive = CandidateArchive()
    feedback_archive = CandidateArchive()
    cycle_summaries: list[dict[str, object]] = []
    latent_centres: tuple[str, ...] = ()
    latent_centre_origins: tuple[str, ...] = ()
    best_checkpoint: dict[str, object] | None = None
    previous_tchebycheff_loss: float | None = None
    stagnant_count = 0
    stop_reason: str | None = None
    secondary_decoders: list[object] = []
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
            if guidance_devices[1:] and not secondary_decoders:
                for device in guidance_devices[1:]:
                    with tf.device(device):
                        _, replica_decoder = _load_vae_models(
                            None,
                            current_decoder,
                            latent_dim=int(vae_config["latent_dim"]),
                            max_length=update_config.max_length,
                        )
                    secondary_decoders.append(replica_decoder)
            elif secondary_decoders:
                decoder_weights = loaded_decoder.get_weights()
                for device, replica_decoder in zip(
                    guidance_devices[1:],
                    secondary_decoders,
                ):
                    with tf.device(device):
                        replica_decoder.set_weights(decoder_weights)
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
            write_fasta(
                (
                    (f"fixed_{index + 1:05d}", sequence)
                    for index, sequence in enumerate(fixed_sequences)
                ),
                cycle_dir / "vae_fixed_samples.fasta",
            )
            fixed_batch = evaluator.evaluate(fixed_sequences)
            fixed_metrics = _write_scored_batch(
                cycle_dir / "vae_fixed_scores.csv",
                fixed_batch,
                quality_config,
            )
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
            _write_json(cycle_dir / "vae_fixed_metrics.json", fixed_metrics)

            pool = CandidatePool()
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
                )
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
                raw_batch = evaluator.evaluate(generation.raw_sequences)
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
                batch = evaluator.evaluate(generation.sequences)
                pool.add(
                    batch.sequences,
                    batch.objectives,
                    batch.records,
                    generation.preference_indices,
                    guidance_config,
                )
                feasible_sequences.update(
                    sequence for sequence, record in zip(batch.sequences, batch.records)
                    if record.get("basic_feasible", False)
                )
                batch_index += 1
                if _feedback_selection_due(
                    len(feasible_sequences), batch_index, last_selection_batch,
                    raw_count, generation_config,
                ):
                    feedback_selection = select_cycle_feedback(pool)
                    last_selection_batch = batch_index
                    feedback_selection_batches.append(batch_index)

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
            }
            _write_json(cycle_dir / "candidate_collection.json", collection_metrics)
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
                    "encoder": str(current_encoder),
                    "decoder": str(current_decoder),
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
            )
            stagnant_count = stop.stagnant_count
            vae_updated = False
            update_result: dict[str, object]
            should_update = bool(
                pipeline_config.get("update_vae", True)
                and feedback_selection.sequences
                and not stop.should_stop
            )
            if should_update:
                if replay_pool is None:
                    replay_pool = sample_replay_sequences(
                        replay_path,
                        int(vae_config.get("replay_pool_size", 4096)),
                        sequence_column=str(
                            vae_config.get("sequence_column", "sequence")
                        ),
                        max_length=update_config.feedback_max_length,
                        seed=update_config.seed,
                    )
                candidate = update_vae(
                    current_encoder,
                    current_decoder,
                    feedback_selection.sequences,
                    replay_pool,
                    property_predictor,
                    cycle_dir / "vae_update",
                    strategy=update_strategy,
                    property_predictors=guidance_predictors,
                    current_preference_indices=(
                        feedback_selection.preference_indices
                    ),
                    historical_sequences=historical_selection.sequences,
                    historical_preference_indices=(
                        historical_selection.preference_indices
                    ),
                    config=replace(
                        update_config,
                        seed=update_config.seed + cycle,
                    ),
                    guidance_config=guidance_config,
                )
                update_result = _jsonable(candidate)
                update_result["adopted_for_next_cycle"] = bool(candidate.accepted)
                if candidate.accepted:
                    current_encoder = Path(candidate.encoder_path)
                    current_decoder = Path(candidate.decoder_path)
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
            elif not feedback_selection.sequences:
                update_result = {
                    "accepted": False,
                    "adopted_for_next_cycle": False,
                    "skipped": True,
                    "reasons": ["no_feedback_eligible_candidates"],
                }
            else:
                update_result = {
                    "accepted": False,
                    "adopted_for_next_cycle": False,
                    "skipped": True,
                    "reasons": ["vae_update_disabled"],
                }
            _write_json(cycle_dir / "vae_update_result.json", update_result)

            cycle_summary = {
                "cycle": cycle,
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
            if stop.should_stop:
                stop_reason = stop.reason
                break
    finally:
        evaluator.close()

    last_encoder, last_decoder = current_encoder, current_decoder
    if best_checkpoint is not None:
        current_encoder = Path(str(best_checkpoint["encoder"]))
        current_decoder = Path(str(best_checkpoint["decoder"]))
    _write_all_candidates(output_dir, archive)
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
    objectives = final_selection.objectives
    records = final_selection.records
    if audit_predictor is None:
        final_audit = None
        all_candidates_audited_path = None
        final_candidates_path = None
    else:
        all_candidates_audited_path = output_dir / "selected_candidates_audited.csv"
        final_candidates_path = output_dir / "final_candidates.csv"
        with tf.device("/CPU:0"):
            final_audit = _write_independent_audit(
                all_candidates_audited_path,
                sequences,
                objectives,
                records,
                audit_predictor,
                objective_config,
                final_candidates_path=final_candidates_path,
            )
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
        "global_selection": final_selection.metrics,
        "selected_candidate_count": len(sequences),
        "selected_candidates_csv": str(output_dir / "selected_candidates.csv"),
        "cnn_audit_enabled": False,
        "final_candidate_count": (
            None
            if final_audit is None
            else int(final_audit["both_models_target_pass_count"])
        ),
        "all_candidates_fasta": str(output_dir / "all_candidates.fasta"),
        "all_candidates_csv": str(output_dir / "all_candidates.csv"),
        "all_candidates_audited_csv": (
            None
            if all_candidates_audited_path is None
            else str(all_candidates_audited_path)
        ),
        "final_candidates_csv": (
            None
            if final_candidates_path is None
            else str(final_candidates_path)
        ),
        "final_candidates_fasta": (
            None
            if final_candidates_path is None
            else str(final_candidates_path.with_suffix(".fasta"))
        ),
        "final_independent_audit": final_audit,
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
        "independent_audit_device": (
            None if audit_predictor is None else "/CPU:0"
        ),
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


__all__ = ["run_pipeline"]
