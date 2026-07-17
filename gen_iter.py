from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .config_io import load_config, resolve_path
from .nsga2.candidate_evaluator import CandidateEvaluator, EvaluationBatch
from .nsga2.iteration_progress import (
    CandidateArchive,
    IterationStopConfig,
    assess_iteration_stop,
    can_update_vae,
    empty_candidate_archive,
    relative_archive_hypervolume_gain,
)
from .nsga2.nsga2_search import NSGA2Config, NSGA2Result, run_nsga2
from .predictors import HemoPI2Predictor, SolRNNPredictor, ToxinPred3Predictor
from .predictors.mic_model import SpeciesConditionedMICPredictor
from .reproducibility import set_global_determinism
from .sequence.fasta_utils import write_fasta
from .sequence.sequence_constraints import ConstraintConfig
from .vae.decoder_utils import sample_decoder
from .vae.vae_update import (
    VAEPromotionGateConfig,
    VAEUpdateConfig,
    VAEUpdateGateConfig,
    absolute_quality_mask,
    assess_vae_promotion,
    assess_vae_update,
    sample_uniref_replay,
    summarize_proposal_quality,
    update_vae,
)


def _known_kwargs(cls, values: Mapping[str, Any]) -> dict[str, Any]:
    names = {field.name for field in fields(cls)}
    unknown = sorted(set(values).difference(names))
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {unknown}")
    return dict(values)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(value), handle, indent=2, ensure_ascii=False)


def _flatten_record(record: Mapping[str, Any]) -> dict[str, object]:
    flattened: dict[str, object] = {}
    for key, value in record.items():
        if key == "pmic_by_species" and isinstance(value, Mapping):
            for species, pmic in value.items():
                flattened[f"pMIC_{species}"] = pmic
        elif isinstance(value, (list, tuple)):
            flattened[key] = ";".join(str(item) for item in value)
        elif isinstance(value, Mapping):
            flattened[key] = json.dumps(_jsonable(value), sort_keys=True)
        elif value is None or isinstance(value, (str, int, float, bool, np.generic)):
            flattened[key] = _jsonable(value)
        else:
            flattened[key] = str(value)
    return flattened


def _write_candidate_csv(
    path: Path,
    sequences: Sequence[str],
    objectives: np.ndarray,
    violations: np.ndarray,
    records: Sequence[Mapping[str, Any]],
    *,
    ranks: np.ndarray | None = None,
    crowding: np.ndarray | None = None,
) -> None:
    rows: list[dict[str, object]] = []
    for index, sequence in enumerate(sequences):
        row = _flatten_record(records[index])
        row.update(
            {
                "sequence": sequence,
                "F1": float(objectives[index, 0]),
                "F2": float(objectives[index, 1]),
                "F3": float(objectives[index, 2]),
                "constraint_violation": float(violations[index]),
                "feasible": bool(violations[index] <= 1e-12),
            }
        )
        if ranks is not None:
            row["pareto_rank"] = int(ranks[index])
        if crowding is not None:
            row["crowding_distance"] = float(crowding[index])
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("sequence,F1,F2,F3,constraint_violation,feasible\n", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_scored_batch(
    path: Path,
    batch: EvaluationBatch,
    quality_config: VAEUpdateGateConfig,
) -> dict[str, object]:
    absolute_mask = absolute_quality_mask(batch.objectives, quality_config)
    qualified_mask = np.asarray(batch.feasible, dtype=bool) & absolute_mask
    records = []
    for index, record in enumerate(batch.records):
        annotated = dict(record)
        annotated["absolute_quality_thresholds_met"] = bool(absolute_mask[index])
        annotated["qualified_for_vae_update"] = bool(qualified_mask[index])
        records.append(annotated)
    _write_candidate_csv(
        path,
        batch.sequences,
        batch.objectives,
        batch.constraint_violation,
        records,
    )
    metrics: dict[str, object] = dict(
        summarize_proposal_quality(
            batch.objectives,
            batch.feasible,
            quality_config,
        )
    )
    unique_count = len(set(batch.sequences))
    proposal_count = int(metrics["proposal_count"])
    metrics.update(
        {
            "feasible_fraction": int(metrics["feasible_count"])
            / max(proposal_count, 1),
            "unique_count": unique_count,
            "unique_fraction": unique_count / max(len(batch.sequences), 1),
            "quality_thresholds": {
                "min_broad_mic_score": quality_config.min_broad_mic_score,
                "min_hc50_um": quality_config.min_hc50_um,
                "min_p_soluble": quality_config.min_p_soluble,
            },
        }
    )
    return metrics


def _load_decoder(
    decoder_path: str | Path,
    *,
    latent_dim: int,
    max_length: int,
    label: str = "decoder",
) -> Any:
    try:
        from tensorflow import keras
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError("TensorFlow is required to sample the VAE decoder.") from exc
    decoder = keras.models.load_model(Path(decoder_path), compile=False)
    if int(decoder.input_shape[-1]) != int(latent_dim):
        raise ValueError(
            f"{label.capitalize()} latent width {decoder.input_shape[-1]} "
            f"does not match {latent_dim}."
        )
    if int(decoder.output_shape[1]) < max_length:
        raise ValueError(
            f"Requested sequence length exceeds the {label} output length."
        )
    return decoder


def generate_vae_population(
    decoder_path: str | Path,
    *,
    latent_dim: int,
    population_size: int,
    min_length: int,
    max_length: int,
    temperature: float,
    oversample_factor: int = 3,
    max_batches: int = 12,
    seed: int = 2025,
) -> list[str]:
    """Generate a unique VAE proposal pool; NSGA-II repairs it afterwards."""

    decoder = _load_decoder(
        decoder_path,
        latent_dim=latent_dim,
        max_length=max_length,
    )
    rng = np.random.default_rng(seed)
    unique: dict[str, None] = {}
    batch_size = max(population_size, population_size * oversample_factor)
    for _ in range(max_batches):
        z = rng.normal(size=(batch_size, latent_dim)).astype(np.float32)
        lengths = rng.integers(min_length, max_length + 1, size=batch_size, dtype=np.int32)
        sequences = sample_decoder(
            decoder,
            z,
            lengths,
            temperature=temperature,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        unique.update((sequence, None) for sequence in sequences if sequence)
        if len(unique) >= batch_size:
            break
    if not unique:
        raise RuntimeError("The VAE decoder did not produce any non-empty sequence.")
    return list(unique)[:batch_size]


def generate_fixed_vae_samples(
    decoder_path: str | Path,
    *,
    latent_dim: int,
    sample_count: int,
    min_length: int,
    max_length: int,
    temperature: float,
    seed: int,
) -> list[str]:
    """Generate a fixed comparison batch while retaining duplicate sequences."""

    if sample_count < 1:
        raise ValueError("sample_count must be positive.")
    if min_length < 1 or max_length < min_length:
        raise ValueError("Invalid fixed-sampling length range.")
    decoder = _load_decoder(
        decoder_path,
        latent_dim=latent_dim,
        max_length=max_length,
    )
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(sample_count, latent_dim)).astype(np.float32)
    lengths = rng.integers(
        min_length, max_length + 1, size=sample_count, dtype=np.int32
    )
    sequences = sample_decoder(
        decoder,
        z,
        lengths,
        temperature=temperature,
        seed=int(rng.integers(0, 2**31 - 1)),
    )
    if len(sequences) != sample_count:
        raise RuntimeError("The VAE decoder returned an incomplete fixed sample.")
    return sequences


def generate_paired_vae_samples(
    reference_decoder_path: str | Path,
    candidate_decoder_path: str | Path,
    *,
    latent_dim: int,
    sample_count: int,
    min_length: int,
    max_length: int,
    temperature: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Sample two decoders under identical latent and token-level randomness."""

    if sample_count < 1:
        raise ValueError("sample_count must be positive.")
    if min_length < 1 or max_length < min_length:
        raise ValueError("Invalid paired-sampling length range.")
    reference_decoder = _load_decoder(
        reference_decoder_path,
        latent_dim=latent_dim,
        max_length=max_length,
        label="reference decoder",
    )
    candidate_decoder = _load_decoder(
        candidate_decoder_path,
        latent_dim=latent_dim,
        max_length=max_length,
        label="candidate decoder",
    )

    rng = np.random.default_rng(seed)
    z = rng.normal(size=(sample_count, latent_dim)).astype(np.float32)
    lengths = rng.integers(
        min_length, max_length + 1, size=sample_count, dtype=np.int32
    )
    token_seed = int(rng.integers(0, 2**31 - 1))
    reference_sequences = sample_decoder(
        reference_decoder,
        z,
        lengths,
        temperature=temperature,
        seed=token_seed,
    )
    candidate_sequences = sample_decoder(
        candidate_decoder,
        z,
        lengths,
        temperature=temperature,
        seed=token_seed,
    )
    if len(reference_sequences) != sample_count or len(candidate_sequences) != sample_count:
        raise RuntimeError("A VAE decoder returned an incomplete paired sample.")
    return reference_sequences, candidate_sequences


def _construct_predictors(config: Mapping[str, Any], base_dir: Path):
    mic_config = config["mic"]
    hemo_config = config["hemopi2"]
    sol_config = config["solrnn"]
    toxin_config = config["toxinpred3"]
    mic = SpeciesConditionedMICPredictor(
        resolve_path(base_dir, mic_config["model_path"]),
        resolve_path(base_dir, mic_config["metadata_path"]),
    )
    hemo_python = hemo_config.get("python_executable") or sys.executable
    hemo = HemoPI2Predictor(
        tool_dir=resolve_path(base_dir, hemo_config["tool_dir"]),
        python_executable=hemo_python,
        batch_size=int(hemo_config.get("batch_size", 512)),
        timeout_seconds=float(hemo_config.get("timeout_seconds", 900)),
        max_length=int(hemo_config.get("max_length", 40)),
    )
    sol = SolRNNPredictor(
        resolve_path(base_dir, sol_config["model_dir"]),
        batch_size=int(sol_config.get("batch_size", 256)),
        verify_checksums=bool(sol_config.get("verify_checksums", True)),
    )
    toxin_python = toxin_config.get("python_executable") or sys.executable
    toxin = ToxinPred3Predictor(
        tool_dir=resolve_path(base_dir, toxin_config["tool_dir"]),
        python_executable=toxin_python,
        threshold=float(toxin_config.get("threshold", 0.38)),
        model=int(toxin_config.get("model", 2)),
        batch_size=int(toxin_config.get("batch_size", 512)),
        timeout_seconds=float(toxin_config.get("timeout_seconds", 900)),
    )
    return mic, hemo, sol, toxin


def _save_nsga_result(cycle_dir: Path, result: NSGA2Result) -> None:
    _write_candidate_csv(
        cycle_dir / "generation_000.csv",
        result.initial_population,
        result.initial_objectives,
        result.initial_constraint_violation,
        result.initial_records,
    )
    _write_candidate_csv(
        cycle_dir / "final_population.csv",
        result.population,
        result.objectives,
        result.constraint_violation,
        result.records,
        ranks=result.ranks,
        crowding=result.crowding_distance,
    )
    pareto_violations = np.zeros(len(result.pareto_sequences), dtype=np.float64)
    _write_candidate_csv(
        cycle_dir / "pareto_candidates.csv",
        result.pareto_sequences,
        result.pareto_objectives,
        pareto_violations,
        result.pareto_records,
    )
    write_fasta(
        (
            (f"pareto_{index + 1:04d}", sequence)
            for index, sequence in enumerate(result.pareto_sequences)
        ),
        cycle_dir / "pareto_candidates.fasta",
    )
    _write_json(cycle_dir / "generation_history.json", result.history)


def _merge_qualified_candidates(
    archive: CandidateArchive,
    result: NSGA2Result,
    quality_config: VAEUpdateGateConfig,
) -> CandidateArchive:
    qualified = absolute_quality_mask(result.pareto_objectives, quality_config)
    sequences = tuple(
        sequence
        for index, sequence in enumerate(result.pareto_sequences)
        if qualified[index]
    )
    records = tuple(
        record
        for index, record in enumerate(result.pareto_records)
        if qualified[index]
    )
    return archive.merge(sequences, result.pareto_objectives[qualified], records)


def _write_final_candidates(output_dir: Path, archive: CandidateArchive) -> None:
    violations = np.zeros(len(archive.sequences), dtype=np.float64)
    records = []
    for record in archive.records:
        annotated = dict(record)
        annotated["qualified_final_candidate"] = True
        records.append(annotated)
    _write_candidate_csv(
        output_dir / "final_candidates.csv",
        archive.sequences,
        archive.objectives,
        violations,
        records,
    )
    write_fasta(
        (
            (f"final_{index + 1:05d}", sequence)
            for index, sequence in enumerate(archive.sequences)
        ),
        output_dir / "final_candidates.fasta",
    )


def run_pipeline(config_path: str | Path) -> dict[str, object]:
    config, base_dir = load_config(config_path)
    pipeline_config = config["pipeline"]
    if "outer_cycles" in pipeline_config:
        raise ValueError(
            "pipeline.outer_cycles is obsolete; configure adaptive limits in "
            "the top-level stopping section."
        )
    vae_config = config["vae"]
    nsga_values = dict(config["nsga2"])
    constraint_config = ConstraintConfig(
        **_known_kwargs(ConstraintConfig, config.get("constraints", {}))
    )
    generations = int(nsga_values.get("generations", 10))
    if generations != 10 and not bool(pipeline_config.get("allow_nonstandard_generations", False)):
        raise ValueError(
            "The production pipeline requires exactly 10 NSGA-II generations. "
            "Set pipeline.allow_nonstandard_generations only for tests."
        )
    nsga_values["generations"] = generations
    nsga_values["constraints"] = constraint_config
    nsga_config = NSGA2Config(**_known_kwargs(NSGA2Config, nsga_values))
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency failure
        raise ModuleNotFoundError(
            "TensorFlow is required for VAE sampling and frozen model inference."
        ) from exc
    set_global_determinism(nsga_config.seed, tf)
    stopping_config = IterationStopConfig(
        **_known_kwargs(IterationStopConfig, config.get("stopping", {}))
    )
    output_dir = resolve_path(base_dir, pipeline_config["output_dir"])
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Choose a new pipeline.output_dir "
            "for each run so stale cycle artifacts cannot be mistaken for current results."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "resolved_config.json", config)
    cache_path = resolve_path(base_dir, pipeline_config["prediction_cache"])

    mic, hemo, sol, toxin = _construct_predictors(config["predictors"], base_dir)
    evaluator = CandidateEvaluator(
        mic_predictor=mic,
        hemopi2_predictor=hemo,
        solrnn_predictor=sol,
        toxinpred3_predictor=toxin,
        constraint_config=constraint_config,
        cache_path=cache_path,
        cache_namespace=str(pipeline_config.get("cache_namespace", "official-models-v1")),
        require_solrnn_in_domain=bool(
            pipeline_config.get("require_solrnn_in_domain", True)
        ),
    )
    current_encoder = resolve_path(base_dir, vae_config["encoder_path"])
    current_decoder = resolve_path(base_dir, vae_config["decoder_path"])
    uniref_path = resolve_path(base_dir, vae_config["uniref_csv"])
    gate_config = VAEUpdateGateConfig(
        **_known_kwargs(VAEUpdateGateConfig, config.get("update_gate", {}))
    )
    promotion_config = VAEPromotionGateConfig(
        **_known_kwargs(VAEPromotionGateConfig, config.get("promotion_gate", {}))
    )
    update_config = VAEUpdateConfig(
        **_known_kwargs(VAEUpdateConfig, config.get("vae_update", {}))
    )
    replay_pool: list[str] | None = None
    cycle_summaries: list[dict[str, object]] = []
    candidate_archive = empty_candidate_archive()
    previous_monitor_fraction: float | None = None
    stagnant_count = 0
    stop_reason: str | None = None
    try:
        for cycle in range(stopping_config.max_cycles):
            cycle_dir = output_dir / f"cycle_{cycle:03d}"
            cycle_dir.mkdir(parents=True, exist_ok=True)
            seed = int(nsga_config.seed + cycle * 10_000)
            fixed_sequences = generate_fixed_vae_samples(
                current_decoder,
                latent_dim=int(vae_config["latent_dim"]),
                sample_count=stopping_config.monitor_sample_count,
                min_length=constraint_config.min_length,
                max_length=constraint_config.max_length,
                temperature=float(vae_config.get("temperature", 0.85)),
                seed=stopping_config.monitor_seed,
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
                gate_config,
            )
            fixed_metrics["measurement_scope"] = (
                "fixed_decoder_samples_for_cross_cycle_comparison"
            )
            fixed_metrics["seed"] = stopping_config.monitor_seed
            _write_json(cycle_dir / "vae_fixed_metrics.json", fixed_metrics)

            initial = generate_vae_population(
                current_decoder,
                latent_dim=int(vae_config["latent_dim"]),
                population_size=nsga_config.population_size,
                min_length=constraint_config.min_length,
                max_length=constraint_config.max_length,
                temperature=float(vae_config.get("temperature", 0.85)),
                oversample_factor=int(vae_config.get("oversample_factor", 3)),
                seed=seed,
            )
            write_fasta(
                (
                    (f"vae_proposal_{index + 1:05d}", sequence)
                    for index, sequence in enumerate(initial)
                ),
                cycle_dir / "vae_proposals.fasta",
            )
            proposal_batch = evaluator.evaluate(initial)
            proposal_metrics = _write_scored_batch(
                cycle_dir / "vae_proposals_scored.csv",
                proposal_batch,
                gate_config,
            )
            proposal_metrics["measurement_scope"] = (
                "unique_raw_sequences_in_vae_proposals.fasta_before_nsga2"
            )
            _write_json(cycle_dir / "vae_proposal_metrics.json", proposal_metrics)
            cycle_nsga_config = NSGA2Config(
                **{
                    **asdict(nsga_config),
                    "seed": seed,
                    "constraints": constraint_config,
                }
            )
            result = run_nsga2(initial, evaluator, cycle_nsga_config)
            if result.generations_completed != generations:
                raise RuntimeError("NSGA-II did not complete the configured generations.")
            _save_nsga_result(cycle_dir, result)
            previous_archive = candidate_archive
            candidate_archive = _merge_qualified_candidates(
                previous_archive,
                result,
                gate_config,
            )
            archive_hypervolume_gain = relative_archive_hypervolume_gain(
                previous_archive,
                candidate_archive,
            )

            initial_feasible = (
                result.initial_constraint_violation <= nsga_config.constraint_tolerance
            )
            in_domain = [
                bool(record.get("solrnn_in_domain", False))
                for record in result.pareto_records
            ]
            if not len(result.pareto_sequences) or not np.any(initial_feasible):
                gate = {
                    "accepted": False,
                    "reasons": ["empty_pareto_or_no_feasible_initial_population"],
                    "metrics": {"pareto_size": len(result.pareto_sequences)},
                    "qualified_indices": [],
                }
            else:
                decision = assess_vae_update(
                    result.initial_objectives[initial_feasible],
                    result.pareto_objectives,
                    result.pareto_sequences,
                    in_domain=in_domain,
                    config=gate_config,
                )
                gate = _jsonable(decision)
            _write_json(cycle_dir / "vae_update_gate.json", gate)

            qualified_indices = tuple(int(index) for index in gate["qualified_indices"])
            qualified_sequences = tuple(
                result.pareto_sequences[index] for index in qualified_indices
            )
            write_fasta(
                (
                    (f"qualified_{index + 1:04d}", sequence)
                    for index, sequence in enumerate(qualified_sequences)
                ),
                cycle_dir / "vae_update_elites.fasta",
            )

            promoted = False
            update_result: dict[str, object] | None = None
            completed_cycles = cycle + 1
            update_requested = bool(
                gate["accepted"] and pipeline_config.get("update_vae", True)
            )
            update_allowed = can_update_vae(completed_cycles, stopping_config)
            if update_requested and update_allowed:
                if replay_pool is None:
                    replay_pool = sample_uniref_replay(
                        uniref_path,
                        int(vae_config.get("replay_pool_size", 4096)),
                        sequence_column=str(vae_config.get("sequence_column", "sequence")),
                        max_length=update_config.max_length,
                        seed=update_config.seed,
                    )
                candidate = update_vae(
                    current_encoder,
                    current_decoder,
                    qualified_sequences,
                    replay_pool,
                    cycle_dir / "vae_candidate",
                    config=update_config,
                )
                update_result = _jsonable(candidate)
                update_result["internal_safety_gate_accepted"] = bool(candidate.accepted)
                update_result["internal_safety_reasons"] = list(candidate.reasons)
                update_result["property_promotion_gate"] = None
                update_result["accepted"] = False
                update_result["promoted"] = False
                _write_json(cycle_dir / "vae_update_result.json", update_result)
                if candidate.accepted:
                    ab_dir = cycle_dir / "vae_promotion_ab"
                    reference_sequences, candidate_sequences = (
                        generate_paired_vae_samples(
                            current_decoder,
                            candidate.decoder_path,
                            latent_dim=int(vae_config["latent_dim"]),
                            sample_count=promotion_config.sample_count,
                            min_length=constraint_config.min_length,
                            max_length=constraint_config.max_length,
                            temperature=float(vae_config.get("temperature", 0.85)),
                            seed=promotion_config.seed,
                        )
                    )
                    write_fasta(
                        (
                            (f"paired_{index + 1:05d}", sequence)
                            for index, sequence in enumerate(reference_sequences)
                        ),
                        ab_dir / "reference_samples.fasta",
                    )
                    write_fasta(
                        (
                            (f"paired_{index + 1:05d}", sequence)
                            for index, sequence in enumerate(candidate_sequences)
                        ),
                        ab_dir / "candidate_samples.fasta",
                    )
                    reference_batch = evaluator.evaluate(reference_sequences)
                    candidate_batch = evaluator.evaluate(candidate_sequences)
                    reference_metrics = _write_scored_batch(
                        ab_dir / "reference_scores.csv",
                        reference_batch,
                        gate_config,
                    )
                    candidate_metrics = _write_scored_batch(
                        ab_dir / "candidate_scores.csv",
                        candidate_batch,
                        gate_config,
                    )
                    promotion = assess_vae_promotion(
                        reference_batch.objectives,
                        reference_batch.feasible,
                        candidate_batch.objectives,
                        candidate_batch.feasible,
                        config=promotion_config,
                        quality_config=gate_config,
                    )
                    promotion_gate = _jsonable(promotion)
                    promotion_gate["sampling"] = {
                        "paired": True,
                        "sample_count": promotion_config.sample_count,
                        "seed": promotion_config.seed,
                        "latent_vectors_shared": True,
                        "lengths_shared": True,
                        "token_sampling_seed_shared": True,
                        "duplicates_retained": True,
                    }
                    promotion_gate["reference_summary"] = reference_metrics
                    promotion_gate["candidate_summary"] = candidate_metrics
                    _write_json(ab_dir / "gate.json", promotion_gate)
                    update_result["property_promotion_gate"] = promotion_gate
                    update_result["reasons"] = list(promotion.reasons)
                    if promotion.accepted:
                        current_encoder = Path(candidate.encoder_path)
                        current_decoder = Path(candidate.decoder_path)
                        promoted = True
                update_result["accepted"] = promoted
                update_result["promoted"] = promoted
                _write_json(cycle_dir / "vae_update_result.json", update_result)
            elif update_requested:
                update_result = {
                    "accepted": False,
                    "promoted": False,
                    "skipped": True,
                    "reasons": ["no_later_cycle_available_to_evaluate_updated_vae"],
                }
                _write_json(cycle_dir / "vae_update_result.json", update_result)

            stop_decision = assess_iteration_stop(
                completed_cycles=completed_cycles,
                previous_monitor_qualified_fraction=previous_monitor_fraction,
                current_monitor_qualified_fraction=float(
                    fixed_metrics["qualified_fraction"]
                ),
                archive_hypervolume_gain=archive_hypervolume_gain,
                final_candidate_count=len(candidate_archive.sequences),
                vae_promoted=promoted,
                previous_stagnant_count=stagnant_count,
                config=stopping_config,
            )
            stagnant_count = stop_decision.stagnant_count

            summary = {
                "cycle": cycle,
                "generations_completed": result.generations_completed,
                "evaluated_unique_sequences": result.evaluation_count,
                "vae_proposal_count": len(initial),
                "vae_proposal_metrics": proposal_metrics,
                "vae_fixed_metrics": fixed_metrics,
                "pareto_size": len(result.pareto_sequences),
                "cross_cycle_final_candidate_count": len(
                    candidate_archive.sequences
                ),
                "cross_cycle_archive_hypervolume_gain": archive_hypervolume_gain,
                "qualified_update_elites": len(qualified_sequences),
                "update_gate_accepted": bool(gate["accepted"]),
                "vae_update_allowed": update_allowed,
                "vae_property_promotion_gate_accepted": bool(
                    update_result
                    and update_result.get("property_promotion_gate")
                    and update_result["property_promotion_gate"].get("accepted")
                ),
                "vae_promoted": promoted,
                "active_encoder_after_cycle": str(current_encoder),
                "active_decoder_after_cycle": str(current_decoder),
                "update_result": update_result,
                "stopping": _jsonable(stop_decision),
            }
            cycle_summaries.append(summary)
            _write_json(cycle_dir / "summary.json", summary)
            previous_monitor_fraction = float(fixed_metrics["qualified_fraction"])
            print(
                f"cycle={cycle:03d} generations={result.generations_completed} "
                f"final_candidates={len(candidate_archive.sequences)} "
                f"vae_updated={promoted} stagnant={stagnant_count}"
            )
            if stop_decision.should_stop:
                stop_reason = stop_decision.reason
                break
    finally:
        evaluator.close()

    _write_final_candidates(output_dir, candidate_archive)
    summary = {
        "config": str(Path(config_path).resolve()),
        "cycles_completed": len(cycle_summaries),
        "stop_reason": stop_reason,
        "final_candidate_count": len(candidate_archive.sequences),
        "final_candidates_fasta": str(output_dir / "final_candidates.fasta"),
        "final_candidates_csv": str(output_dir / "final_candidates.csv"),
        "cycles": cycle_summaries,
        "final_encoder": str(current_encoder),
        "final_decoder": str(current_decoder),
        "predictors_frozen": True,
        "reproducibility": {
            "nsga_seed": int(nsga_config.seed),
            "vae_update_seed": int(update_config.seed),
            "vae_promotion_seed": int(promotion_config.seed),
            "fixed_monitor_seed": int(stopping_config.monitor_seed),
            "tensorflow_deterministic_ops": True,
        },
        "evaluator_cache_key": evaluator.evaluator_key,
        "evaluator_cache_key_payload": evaluator.cache_key_payload,
    }
    _write_json(output_dir / "run_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate AMP candidates with VAE proposals and iterative NSGA-II."
    )
    parser.add_argument(
        "--config",
        default=str(
            Path(__file__).resolve().parent
            / "configs"
            / "iterative_nsga2.json"
        ),
    )
    args = parser.parse_args()
    run_pipeline(args.config)


if __name__ == "__main__":
    main()


__all__ = [
    "generate_fixed_vae_samples",
    "generate_paired_vae_samples",
    "generate_vae_population",
    "run_pipeline",
]
