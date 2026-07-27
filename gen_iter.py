"""Iterative Transformer-VAE generation with two-objective NSGA-II."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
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
from .predictors.property_model import (
    DifferentiablePropertyPredictor,
    RobustObjectiveConfig,
)
from .reproducibility import set_global_determinism
from .sequence.fasta_utils import encode_sequences, write_fasta
from .sequence.similarity_groups import kmer_jaccard_groups
from .sequence.sequence_constraints import ConstraintConfig
from .vae.decoder_utils import sample_decoder
from .vae.tchebycheff import TchebycheffConfig, optimize_latents
from .vae.vae_update import (
    EliteSelectionConfig,
    VAEUpdateConfig,
    elite_candidate_mask,
    elite_quality_mask,
    mic_uncertainty_quality_mask,
    ood_quality_mask,
    sample_uniref_replay,
    select_elite_sequences,
    summarize_proposal_quality,
    update_vae,
)


def _known_kwargs(cls: type, values: Mapping[str, Any]) -> dict[str, Any]:
    names = {field.name for field in fields(cls)}
    unknown = sorted(set(values).difference(names))
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {unknown}")
    return dict(values)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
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
        json.dump(
            _jsonable(value),
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


def _flatten_record(record: Mapping[str, Any]) -> dict[str, object]:
    flattened: dict[str, object] = {}
    for key, value in record.items():
        species_fields = {
            "mic_um_by_species": "MIC_uM",
            "log10_mic_by_species": "log10_MIC_uM",
            "standardized_log10_mic_by_species": "z_log10_MIC",
            "log10_mic_uncertainty_by_species": "std_log10_MIC",
            "robust_log10_mic_by_species": "robust_log10_MIC",
        }
        if key in species_fields and isinstance(value, Mapping):
            prefix = species_fields[key]
            for species, measurement in value.items():
                flattened[f"{prefix}_{species}"] = measurement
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
    values = np.asarray(objectives, dtype=np.float64)
    if values.shape != (len(sequences), 2):
        raise ValueError("Candidate objectives must have shape [N, 2].")
    rows: list[dict[str, object]] = []
    for index, sequence in enumerate(sequences):
        row = _flatten_record(records[index])
        row.update(
            {
                "sequence": sequence,
                "F1": float(values[index, 0]),
                "F2": float(values[index, 1]),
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
        path.write_text(
            "sequence,F1,F2,constraint_violation,feasible\n",
            encoding="utf-8",
        )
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
    elite_config: EliteSelectionConfig,
) -> dict[str, object]:
    property_mask = elite_quality_mask(
        batch.objectives,
        elite_config,
        records=batch.records,
    )
    uncertainty_mask = mic_uncertainty_quality_mask(batch.records, elite_config)
    support_mask = ood_quality_mask(batch.records, elite_config)
    elite_mask = (
        np.asarray(batch.feasible, dtype=bool)
        & property_mask
        & uncertainty_mask
        & support_mask
    )
    records: list[dict[str, object]] = []
    for index, record in enumerate(batch.records):
        annotated = dict(record)
        annotated["target_property_rule_met"] = bool(property_mask[index])
        annotated["mic_uncertainty_rule_met"] = bool(uncertainty_mask[index])
        annotated["support_region_rule_met"] = bool(support_mask[index])
        annotated["target_quality_candidate"] = bool(elite_mask[index])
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
            elite_config,
            records=batch.records,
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
            "target_quality_definition": {
                "max_robust_broad_log10_mic": (
                    elite_config.max_robust_broad_log10_mic
                ),
                "max_broad_log10_mic_uncertainty": (
                    elite_config.max_broad_log10_mic_uncertainty
                ),
                "min_robust_hc50_um": elite_config.min_robust_hc50_um,
                "max_mic_ood_penalty": elite_config.max_mic_ood_penalty,
                "max_hc50_ood_penalty": elite_config.max_hc50_ood_penalty,
                "near_log10_mic_margin": elite_config.near_log10_mic_margin,
                "near_log10_hc50_margin": elite_config.near_log10_hc50_margin,
            },
            "objective_median": (
                [float(value) for value in np.median(batch.objectives, axis=0)]
                if len(batch.objectives)
                else [None, None]
            ),
        }
    )
    return metrics


def _load_vae_models(
    encoder_path: str | Path | None,
    decoder_path: str | Path,
    *,
    latent_dim: int,
    max_length: int,
) -> tuple[object | None, object]:
    from .vae.seq_vae import load_decoder, load_encoder

    decoder = load_decoder(str(Path(decoder_path)))
    if int(decoder.input_shape[-1]) != latent_dim:
        raise ValueError("VAE Decoder latent width does not match vae.latent_dim.")
    if int(decoder.output_shape[1]) < max_length:
        raise ValueError("Requested sequence length exceeds Decoder output length.")
    encoder = None if encoder_path is None else load_encoder(str(Path(encoder_path)))
    return encoder, decoder


@dataclass(frozen=True)
class VAEPopulationResult:
    """Decoded proposals with latent-guidance diagnostics."""

    sequences: tuple[str, ...]
    latent_guidance: dict[str, object]
    latent_history: tuple[dict[str, object], ...]
    sampled_latents: np.ndarray
    latent_origin_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        latents = np.asarray(self.sampled_latents, dtype=np.float32).copy()
        if latents.ndim != 2 or latents.shape[0] != len(self.sequences):
            raise ValueError("sampled_latents must align with generated sequences.")
        if len(self.latent_origin_ids) != len(self.sequences):
            raise ValueError("latent_origin_ids must align with generated sequences.")
        if not np.all(np.isfinite(latents)):
            raise ValueError("sampled_latents contain a non-finite value.")
        latents.setflags(write=False)
        object.__setattr__(self, "sampled_latents", latents)


def _generate_vae_population_result(
    decoder_path: str | Path,
    *,
    property_predictor: DifferentiablePropertyPredictor | None,
    guidance_config: TchebycheffConfig,
    encoder_path: str | Path | None = None,
    latent_center_sequences: Sequence[str] = (),
    latent_center_origin_ids: Sequence[str] = (),
    latent_dim: int,
    population_size: int,
    min_length: int,
    max_length: int,
    temperature: float,
    oversample_factor: int = 3,
    local_fraction: float = 0.70,
    local_scale: float = 0.35,
    max_batches: int = 12,
    seed: int = 2025,
) -> VAEPopulationResult:
    if not 0.0 <= local_fraction <= 1.0:
        raise ValueError("local_fraction must be in [0, 1].")
    if not np.isfinite(local_scale) or local_scale < 0.0:
        raise ValueError("local_scale must be finite and non-negative.")
    encoder, decoder = _load_vae_models(
        encoder_path,
        decoder_path,
        latent_dim=latent_dim,
        max_length=max_length,
    )
    rng = np.random.default_rng(seed)
    target_count = max(population_size, population_size * oversample_factor)
    unique: dict[str, tuple[np.ndarray, str]] = {}
    center_mean: np.ndarray | None = None
    center_std: np.ndarray | None = None
    center_origins: tuple[str, ...] = ()
    if latent_center_sequences:
        if encoder is None:
            raise ValueError("encoder_path is required for elite-centred sampling.")
        tokens = encode_sequences(
            list(latent_center_sequences),
            max_length=int(encoder.input_shape[1]),
        )
        mean, log_variance, _ = encoder.predict(tokens, verbose=0)
        center_mean = np.asarray(mean, dtype=np.float32)
        center_std = np.exp(0.5 * np.asarray(log_variance, dtype=np.float32))
        center_origins = (
            tuple(str(value) for value in latent_center_origin_ids)
            if latent_center_origin_ids
            else tuple(f"elite:{index}" for index in range(len(center_mean)))
        )
        if len(center_origins) != len(center_mean):
            raise ValueError("latent_center_origin_ids must align with centres.")
    elif latent_center_origin_ids:
        raise ValueError("latent_center_origin_ids require centre sequences.")

    batch_summaries: list[dict[str, object]] = []
    history: list[dict[str, object]] = []
    batch_size = target_count
    for batch_index in range(max_batches):
        local_count = (
            int(round(batch_size * local_fraction))
            if center_mean is not None
            else 0
        )
        global_count = batch_size - local_count
        parts: list[np.ndarray] = []
        origins: list[str] = []
        if local_count:
            if center_std is None:
                raise RuntimeError("Elite latent centres are incomplete.")
            selected = rng.integers(0, len(center_mean), size=local_count)
            noise = rng.normal(size=(local_count, latent_dim)).astype(np.float32)
            parts.append(
                center_mean[selected] + local_scale * center_std[selected] * noise
            )
            origins.extend(f"local:{center_origins[index]}" for index in selected)
        if global_count:
            parts.append(
                rng.normal(size=(global_count, latent_dim)).astype(np.float32)
            )
            origins.extend(
                f"global:seed={seed}:batch={batch_index}:row={row}"
                for row in range(global_count)
            )
        latents = np.concatenate(parts, axis=0)
        permutation = rng.permutation(len(latents))
        latents = latents[permutation]
        origins = [origins[int(index)] for index in permutation]
        lengths = rng.integers(
            min_length,
            max_length + 1,
            size=len(latents),
            dtype=np.int32,
        )
        if guidance_config.enabled:
            if property_predictor is None:
                raise ValueError("Enabled latent guidance requires a property predictor.")
            guidance = optimize_latents(
                decoder,
                property_predictor,
                latents,
                lengths,
                guidance_config,
                preference_offset=batch_index * len(latents),
            )
            latents = guidance.latents
            batch_summaries.append(
                {
                    "batch": batch_index,
                    "applied": guidance.applied,
                    "reason": guidance.reason,
                    "initial_mean_objectives": guidance.initial_mean_objectives,
                    "final_mean_objectives": guidance.final_mean_objectives,
                    "mean_rms_displacement": guidance.mean_rms_displacement,
                    "max_rms_displacement": guidance.max_rms_displacement,
                }
            )
            history.extend(
                {"batch": batch_index, **asdict(step)} for step in guidance.history
            )
        sequences = sample_decoder(
            decoder,
            latents,
            lengths,
            temperature=temperature,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        if len(sequences) != len(latents):
            raise RuntimeError("Decoder returned a misaligned sequence batch.")
        for row, sequence in enumerate(sequences):
            if sequence:
                unique.setdefault(sequence, (latents[row].copy(), origins[row]))
        if len(unique) >= target_count:
            break
    if not unique:
        raise RuntimeError("Decoder did not produce any non-empty sequence.")
    selected_sequences = tuple(list(unique)[:target_count])
    selected_latents = np.stack(
        [unique[sequence][0] for sequence in selected_sequences]
    )
    selected_origins = tuple(unique[sequence][1] for sequence in selected_sequences)
    applied = sum(bool(item["applied"]) for item in batch_summaries)
    summary: dict[str, object] = {
        "enabled": guidance_config.enabled,
        "applied": applied > 0,
        "batches_attempted": len(batch_summaries),
        "batches_applied": applied,
        "steps": guidance_config.steps,
        "preference_vectors": guidance_config.preference_vectors,
        "ideal_point": guidance_config.ideal_point,
        "batches": batch_summaries,
    }
    return VAEPopulationResult(
        selected_sequences,
        summary,
        tuple(history),
        selected_latents,
        selected_origins,
    )


def generate_vae_population(
    decoder_path: str | Path,
    *,
    encoder_path: str | Path | None = None,
    latent_center_sequences: Sequence[str] = (),
    latent_center_origin_ids: Sequence[str] = (),
    latent_dim: int,
    population_size: int,
    min_length: int,
    max_length: int,
    temperature: float,
    oversample_factor: int = 3,
    local_fraction: float = 0.70,
    local_scale: float = 0.35,
    max_batches: int = 12,
    seed: int = 2025,
) -> list[str]:
    result = _generate_vae_population_result(
        decoder_path,
        property_predictor=None,
        guidance_config=TchebycheffConfig(enabled=False, show_progress=False),
        encoder_path=encoder_path,
        latent_center_sequences=latent_center_sequences,
        latent_center_origin_ids=latent_center_origin_ids,
        latent_dim=latent_dim,
        population_size=population_size,
        min_length=min_length,
        max_length=max_length,
        temperature=temperature,
        oversample_factor=oversample_factor,
        local_fraction=local_fraction,
        local_scale=local_scale,
        max_batches=max_batches,
        seed=seed,
    )
    return list(result.sequences)


def generate_directional_vae_population(
    decoder_path: str | Path,
    *,
    property_predictor: DifferentiablePropertyPredictor,
    tchebycheff_config: TchebycheffConfig,
    encoder_path: str | Path | None = None,
    latent_center_sequences: Sequence[str] = (),
    latent_center_origin_ids: Sequence[str] = (),
    latent_dim: int,
    population_size: int,
    min_length: int,
    max_length: int,
    temperature: float,
    oversample_factor: int = 3,
    local_fraction: float = 0.70,
    local_scale: float = 0.35,
    max_batches: int = 12,
    seed: int = 2025,
) -> VAEPopulationResult:
    return _generate_vae_population_result(
        decoder_path,
        property_predictor=property_predictor,
        guidance_config=tchebycheff_config,
        encoder_path=encoder_path,
        latent_center_sequences=latent_center_sequences,
        latent_center_origin_ids=latent_center_origin_ids,
        latent_dim=latent_dim,
        population_size=population_size,
        min_length=min_length,
        max_length=max_length,
        temperature=temperature,
        oversample_factor=oversample_factor,
        local_fraction=local_fraction,
        local_scale=local_scale,
        max_batches=max_batches,
        seed=seed,
    )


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
    if sample_count < 1:
        raise ValueError("sample_count must be positive.")
    _, decoder = _load_vae_models(
        None,
        decoder_path,
        latent_dim=latent_dim,
        max_length=max_length,
    )
    rng = np.random.default_rng(seed)
    latents = rng.normal(size=(sample_count, latent_dim)).astype(np.float32)
    lengths = rng.integers(
        min_length,
        max_length + 1,
        size=sample_count,
        dtype=np.int32,
    )
    sequences = sample_decoder(
        decoder,
        latents,
        lengths,
        temperature=temperature,
        seed=int(rng.integers(0, 2**31 - 1)),
    )
    if len(sequences) != sample_count:
        raise RuntimeError("Decoder returned an incomplete fixed sample.")
    return sequences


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
    _write_candidate_csv(
        cycle_dir / "pareto_candidates.csv",
        result.pareto_sequences,
        result.pareto_objectives,
        np.zeros(len(result.pareto_sequences), dtype=np.float64),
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


def _merge_elites(
    archive: CandidateArchive,
    result: NSGA2Result,
    config: EliteSelectionConfig,
) -> CandidateArchive:
    mask = elite_candidate_mask(
        result.pareto_objectives,
        result.pareto_records,
        config,
    )
    return archive.merge(
        tuple(
            sequence
            for index, sequence in enumerate(result.pareto_sequences)
            if mask[index]
        ),
        result.pareto_objectives[mask],
        tuple(
            record
            for index, record in enumerate(result.pareto_records)
            if mask[index]
        ),
    )


def _write_final_candidates(output_dir: Path, archive: CandidateArchive) -> None:
    records: list[dict[str, object]] = []
    for record in archive.records:
        annotated = dict(record)
        annotated["final_pareto_elite"] = True
        records.append(annotated)
    _write_candidate_csv(
        output_dir / "final_candidates.csv",
        archive.sequences,
        archive.objectives,
        np.zeros(len(archive.sequences), dtype=np.float64),
        records,
    )
    write_fasta(
        (
            (f"final_{index + 1:05d}", sequence)
            for index, sequence in enumerate(archive.sequences)
        ),
        output_dir / "final_candidates.fasta",
    )


def _rank_correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or np.std(left) <= 0.0 or np.std(right) <= 0.0:
        return None

    def average_ranks(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="mergesort")
        ranks = np.empty(len(values), dtype=np.float64)
        start = 0
        while start < len(values):
            stop = start + 1
            while stop < len(values) and values[order[stop]] == values[order[start]]:
                stop += 1
            ranks[order[start:stop]] = (start + stop - 1) / 2.0
            start = stop
        return ranks

    value = float(
        np.corrcoef(average_ranks(left), average_ranks(right))[0, 1]
    )
    return value if np.isfinite(value) else None


def _write_independent_audit(
    path: Path,
    sequences: Sequence[str],
    main_objectives: np.ndarray,
    main_records: Sequence[Mapping[str, object]],
    audit_predictor: DifferentiablePropertyPredictor,
    objective_config: RobustObjectiveConfig,
) -> dict[str, object]:
    """Check candidates with frozen CNNs that never guide optimization."""

    if len(main_records) != len(sequences):
        raise ValueError("Audit records must align with sequences.")
    if not sequences:
        _write_candidate_csv(
            path,
            (),
            np.empty((0, 2), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            (),
        )
        return {
            "candidate_count": 0,
            "target_agreement_fraction": None,
            "mic_rank_correlation": None,
            "hc50_rank_correlation": None,
        }
    prediction = audit_predictor.predict(sequences)
    primary_raw_mic = np.asarray(
        [float(record["broad_log10_mic_score"]) for record in main_records],
        dtype=np.float64,
    )
    primary_robust_mic = np.asarray(
        [float(record["robust_broad_log10_mic"]) for record in main_records],
        dtype=np.float64,
    )
    primary_raw_hc50 = np.asarray(
        [float(record["log10_hc50"]) for record in main_records],
        dtype=np.float64,
    )
    primary_robust_hc50 = np.asarray(
        [float(record["robust_log10_hc50"]) for record in main_records],
        dtype=np.float64,
    )
    audit_mic = np.asarray(
        prediction.broad_log10_mic_score,
        dtype=np.float64,
    )
    audit_hc50 = np.asarray(prediction.log10_hc50, dtype=np.float64)
    expected_shape = (len(sequences),)
    if audit_mic.shape != expected_shape or audit_hc50.shape != expected_shape:
        raise RuntimeError("Independent audit predictions have invalid shapes.")
    if not np.all(np.isfinite(audit_mic)) or not np.all(np.isfinite(audit_hc50)):
        raise RuntimeError("Independent audit predictions contain non-finite values.")
    mic_target = math.log10(objective_config.mic_target_um)
    hc50_target = math.log10(objective_config.hc50_target_um)
    main_pass = (
        (primary_robust_mic <= mic_target)
        & (primary_robust_hc50 >= hc50_target)
    )
    audit_pass = (audit_mic <= mic_target) & (audit_hc50 >= hc50_target)
    records: list[dict[str, object]] = []
    for index, main_record in enumerate(main_records):
        record = dict(main_record)
        record.update(
            {
                "audit_model_role": "independent_CNN_check_only",
                "audit_broad_log10_mic": float(audit_mic[index]),
                "audit_log10_hc50": float(audit_hc50[index]),
                "audit_mic_delta_from_primary_raw": float(
                    audit_mic[index] - primary_raw_mic[index]
                ),
                "audit_hc50_delta_from_primary_raw": float(
                    audit_hc50[index] - primary_raw_hc50[index]
                ),
                "primary_robust_targets_met": bool(main_pass[index]),
                "audit_targets_met": bool(audit_pass[index]),
                "audit_target_agreement": bool(
                    main_pass[index] == audit_pass[index]
                ),
            }
        )
        records.append(record)
    _write_candidate_csv(
        path,
        sequences,
        main_objectives,
        np.zeros(len(sequences), dtype=np.float64),
        records,
    )
    agreement = main_pass == audit_pass
    summary: dict[str, object] = {
        "candidate_count": len(sequences),
        "role": (
            "CNN audit only; excluded from latent guidance, NSGA-II and VAE update"
        ),
        "target_comparison": (
            "primary pessimistic estimate versus audit point estimate"
        ),
        "mic_mean_absolute_difference_from_primary_raw_log10": float(
            np.mean(np.abs(audit_mic - primary_raw_mic))
        ),
        "hc50_mean_absolute_difference_from_primary_raw_log10": float(
            np.mean(np.abs(audit_hc50 - primary_raw_hc50))
        ),
        "mic_rank_correlation": _rank_correlation(primary_raw_mic, audit_mic),
        "hc50_rank_correlation": _rank_correlation(
            primary_raw_hc50,
            audit_hc50,
        ),
        "primary_target_pass_count": int(np.count_nonzero(main_pass)),
        "audit_target_pass_count": int(np.count_nonzero(audit_pass)),
        "target_agreement_fraction": float(np.mean(agreement)),
        "disagreement_count": int(np.count_nonzero(~agreement)),
    }
    _write_json(path.with_name(f"{path.stem}_summary.json"), summary)
    return summary


def _write_guidance_history(
    path: Path,
    history: Sequence[Mapping[str, object]],
) -> None:
    fieldnames = [
        "batch",
        "step",
        "loss",
        "property_loss",
        "distance_loss",
        "mean_f1",
        "mean_f2",
        "mean_rms_displacement",
        "max_rms_displacement",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def run_pipeline(config_path: str | Path) -> dict[str, object]:
    config, base_dir = load_config(config_path)
    pipeline_config = config["pipeline"]
    predictor_config = config["predictor"]
    robust_objective_config = RobustObjectiveConfig(
        **_known_kwargs(
            RobustObjectiveConfig,
            predictor_config.get("robust_objectives", {}),
        )
    )
    if "outer_cycles" in pipeline_config:
        raise ValueError(
            "pipeline.outer_cycles is obsolete; use the top-level stopping section."
        )
    vae_config = config["vae"]
    constraint_config = ConstraintConfig(
        **_known_kwargs(ConstraintConfig, config.get("constraints", {}))
    )
    nsga_values = dict(config["nsga2"])
    generations = int(nsga_values.get("generations", 10))
    if generations != 10 and not bool(
        pipeline_config.get("allow_nonstandard_generations", False)
    ):
        raise ValueError("The formal pipeline requires exactly 10 NSGA-II generations.")
    nsga_values["generations"] = generations
    nsga_values["constraints"] = constraint_config
    nsga_config = NSGA2Config(**_known_kwargs(NSGA2Config, nsga_values))
    stopping_config = IterationStopConfig(
        **_known_kwargs(IterationStopConfig, config.get("stopping", {}))
    )
    elite_values = dict(config.get("elite_selection", {}))
    elite_values.setdefault(
        "max_robust_broad_log10_mic",
        math.log10(robust_objective_config.mic_target_um),
    )
    elite_values.setdefault(
        "min_robust_hc50_um",
        robust_objective_config.hc50_target_um,
    )
    elite_config = EliteSelectionConfig(
        **_known_kwargs(EliteSelectionConfig, elite_values)
    )
    update_config = VAEUpdateConfig(
        **_known_kwargs(VAEUpdateConfig, config.get("vae_update", {}))
    )
    guidance_config = TchebycheffConfig(
        **_known_kwargs(TchebycheffConfig, config.get("tchebycheff", {}))
    )
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError("TensorFlow is required for generation.") from exc
    set_global_determinism(nsga_config.seed, tf)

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

    property_predictor = DifferentiablePropertyPredictor(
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
        support_path=resolve_path(
            base_dir,
            predictor_config["support_path"],
        ),
        objective_config=robust_objective_config,
    )
    audit_config = predictor_config["audit"]
    audit_predictor = DifferentiablePropertyPredictor(
        mic_model_paths=[
            resolve_path(base_dir, audit_config["mic_model_path"])
        ],
        mic_metadata_path=resolve_path(
            base_dir,
            predictor_config["mic_metadata_path"],
        ),
        hc50_model_paths=[
            resolve_path(base_dir, audit_config["hc50_model_path"])
        ],
        hc50_metadata_path=resolve_path(
            base_dir,
            predictor_config["hc50_metadata_path"],
        ),
        objective_config=replace(
            robust_objective_config,
            uncertainty_weight=0.0,
            ood_penalty_weight=0.0,
        ),
    )
    evaluator = CandidateEvaluator(
        property_predictor=property_predictor,
        constraint_config=constraint_config,
        cache_path=resolve_path(base_dir, pipeline_config["prediction_cache"]),
        cache_namespace=str(
            pipeline_config.get("cache_namespace", "two-objective-model-v1")
        ),
    )
    current_encoder = resolve_path(base_dir, vae_config["encoder_path"])
    current_decoder = resolve_path(base_dir, vae_config["decoder_path"])
    uniref_path = resolve_path(base_dir, vae_config["uniref_csv"])
    replay_pool: list[str] | None = None
    archive = empty_candidate_archive()
    cycle_summaries: list[dict[str, object]] = []
    latent_centres: tuple[str, ...] = ()
    latent_centre_origins: tuple[str, ...] = ()
    previous_monitor_fraction: float | None = None
    stagnant_count = 0
    update_ever_succeeded = False
    stop_reason: str | None = None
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
            updated_vae_has_been_evaluated = update_ever_succeeded
            cycle_dir = cycles_dir / f"cycle_{cycle:03d}"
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
                elite_config,
            )
            fixed_metrics.update(
                {
                    "measurement_scope": "fixed_decoder_samples",
                    "seed": stopping_config.monitor_seed,
                }
            )
            _write_json(cycle_dir / "vae_fixed_metrics.json", fixed_metrics)

            generation = generate_directional_vae_population(
                current_decoder,
                property_predictor=property_predictor,
                tchebycheff_config=guidance_config,
                encoder_path=current_encoder,
                latent_center_sequences=latent_centres,
                latent_center_origin_ids=latent_centre_origins,
                latent_dim=int(vae_config["latent_dim"]),
                population_size=nsga_config.population_size,
                min_length=constraint_config.min_length,
                max_length=constraint_config.max_length,
                temperature=float(vae_config.get("temperature", 0.85)),
                oversample_factor=int(vae_config.get("oversample_factor", 3)),
                local_fraction=float(vae_config.get("local_fraction", 0.70)),
                local_scale=float(vae_config.get("local_scale", 0.35)),
                seed=seed,
            )
            initial = list(generation.sequences)
            _write_json(cycle_dir / "latent_guidance.json", generation.latent_guidance)
            _write_guidance_history(
                cycle_dir / "latent_guidance_history.csv",
                generation.latent_history,
            )
            _write_json(
                cycle_dir / "latent_sampling.json",
                {
                    "mode": (
                        "elite_centred_plus_global"
                        if latent_centres
                        else "global_standard_normal"
                    ),
                    "elite_centres": len(latent_centres),
                    "local_fraction": (
                        float(vae_config.get("local_fraction", 0.70))
                        if latent_centres
                        else 0.0
                    ),
                    "local_scale": float(vae_config.get("local_scale", 0.35)),
                    "tchebycheff_applied": bool(
                        generation.latent_guidance["applied"]
                    ),
                },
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
                elite_config,
            )
            proposal_metrics.update(
                {
                    "measurement_scope": "unique_vae_proposals_before_nsga2",
                    "tchebycheff_applied": bool(
                        generation.latent_guidance["applied"]
                    ),
                }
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
                raise RuntimeError("NSGA-II did not complete configured generations.")
            _save_nsga_result(cycle_dir, result)
            audit_summary = _write_independent_audit(
                cycle_dir / "pareto_audit.csv",
                result.pareto_sequences,
                result.pareto_objectives,
                result.pareto_records,
                audit_predictor,
                robust_objective_config,
            )

            previous_archive = archive
            archive = _merge_elites(previous_archive, result, elite_config)
            archive_gain = relative_archive_hypervolume_gain(
                previous_archive,
                archive,
            )
            feasible_initial = (
                result.initial_constraint_violation <= nsga_config.constraint_tolerance
            )
            if not len(result.pareto_sequences) or not np.any(feasible_initial):
                elite_selection: dict[str, object] = {
                    "accepted": False,
                    "reasons": ["empty_pareto_or_no_feasible_initial_population"],
                    "metrics": {"pareto_size": len(result.pareto_sequences)},
                    "elite_indices": [],
                }
            else:
                decision = select_elite_sequences(
                    result.initial_objectives[feasible_initial],
                    result.pareto_objectives,
                    result.pareto_sequences,
                    pareto_records=result.pareto_records,
                    config=elite_config,
                )
                elite_selection = _jsonable(decision)
            _write_json(cycle_dir / "elite_selection.json", elite_selection)
            elite_indices = tuple(
                int(index) for index in elite_selection["elite_indices"]
            )
            elites = tuple(result.pareto_sequences[index] for index in elite_indices)
            write_fasta(
                (
                    (f"elite_{index + 1:04d}", sequence)
                    for index, sequence in enumerate(elites)
                ),
                cycle_dir / "vae_update_elites.fasta",
            )

            completed_cycles = cycle + 1
            update_allowed = can_update_vae(completed_cycles, stopping_config)
            stop_before_update = assess_iteration_stop(
                completed_cycles=completed_cycles,
                previous_monitor_target_fraction=previous_monitor_fraction,
                current_monitor_target_fraction=float(
                    fixed_metrics["target_quality_fraction"]
                ),
                archive_hypervolume_gain=archive_gain,
                final_candidate_count=len(archive.sequences),
                vae_updated=False,
                updated_vae_has_been_evaluated=updated_vae_has_been_evaluated,
                previous_stagnant_count=stagnant_count,
                config=stopping_config,
            )
            base_update_requested = bool(
                elite_selection["accepted"]
                and pipeline_config.get("update_vae", True)
            )
            update_requested = bool(
                base_update_requested and not stop_before_update.should_stop
            )
            vae_updated = False
            update_result: dict[str, object] | None = None
            if update_requested and update_allowed:
                if replay_pool is None:
                    replay_pool = sample_uniref_replay(
                        uniref_path,
                        int(vae_config.get("replay_pool_size", 4096)),
                        sequence_column=str(
                            vae_config.get("sequence_column", "sequence")
                        ),
                        max_length=update_config.max_length,
                        seed=update_config.seed,
                    )
                candidate = update_vae(
                    current_encoder,
                    current_decoder,
                    elites,
                    replay_pool,
                    property_predictor,
                    cycle_dir / "vae_candidate",
                    config=update_config,
                    guidance_config=guidance_config,
                )
                update_result = _jsonable(candidate)
                update_result["adopted_for_next_cycle"] = bool(candidate.accepted)
                _write_json(cycle_dir / "vae_update_result.json", update_result)
                if candidate.accepted:
                    current_encoder = Path(candidate.encoder_path)
                    current_decoder = Path(candidate.decoder_path)
                    latent_centres = elites
                    groups = kmer_jaccard_groups(
                        elites,
                        kmer_size=3,
                        jaccard_threshold=0.5,
                    )
                    latent_centre_origins = tuple(
                        f"elite_similarity_group:{int(group)}"
                        for group in groups.labels
                    )
                    vae_updated = True
                    update_ever_succeeded = True
            elif base_update_requested:
                reason = (
                    "iteration_stopping_before_next_cycle"
                    if stop_before_update.should_stop
                    else "no_later_cycle_available_to_use_updated_vae"
                )
                update_result = {
                    "accepted": False,
                    "adopted_for_next_cycle": False,
                    "skipped": True,
                    "reasons": [reason],
                }
                _write_json(cycle_dir / "vae_update_result.json", update_result)

            stop = assess_iteration_stop(
                completed_cycles=completed_cycles,
                previous_monitor_target_fraction=previous_monitor_fraction,
                current_monitor_target_fraction=float(
                    fixed_metrics["target_quality_fraction"]
                ),
                archive_hypervolume_gain=archive_gain,
                final_candidate_count=len(archive.sequences),
                vae_updated=vae_updated,
                updated_vae_has_been_evaluated=updated_vae_has_been_evaluated,
                previous_stagnant_count=stagnant_count,
                config=stopping_config,
            )
            stagnant_count = stop.stagnant_count
            cycle_summary = {
                "cycle": cycle,
                "generations_completed": result.generations_completed,
                "evaluated_unique_sequences": result.evaluation_count,
                "vae_proposal_count": len(initial),
                "vae_proposal_metrics": proposal_metrics,
                "latent_guidance": generation.latent_guidance,
                "vae_fixed_metrics": fixed_metrics,
                "pareto_size": len(result.pareto_sequences),
                "independent_audit": audit_summary,
                "cross_cycle_final_candidate_count": len(archive.sequences),
                "cross_cycle_archive_hypervolume_gain": archive_gain,
                "elite_count": len(elites),
                "elite_selection_accepted": bool(elite_selection["accepted"]),
                "vae_update_allowed": update_allowed,
                "vae_updated": vae_updated,
                "active_encoder_after_cycle": str(current_encoder),
                "active_decoder_after_cycle": str(current_decoder),
                "latent_centres_for_next_cycle": len(latent_centres),
                "update_result": update_result,
                "stopping": _jsonable(stop),
            }
            cycle_summaries.append(cycle_summary)
            _write_json(cycle_dir / "summary.json", cycle_summary)
            previous_monitor_fraction = float(
                fixed_metrics["target_quality_fraction"]
            )
            print(
                f"cycle={cycle:03d} generations={result.generations_completed} "
                f"final_candidates={len(archive.sequences)} "
                f"vae_updated={vae_updated} stagnant={stagnant_count}"
            )
            if stop.should_stop:
                stop_reason = stop.reason
                break
    finally:
        evaluator.close()

    _write_final_candidates(output_dir, archive)
    final_audit = _write_independent_audit(
        output_dir / "final_candidates_audited.csv",
        archive.sequences,
        archive.objectives,
        archive.records,
        audit_predictor,
        robust_objective_config,
    )
    summary = {
        "config": str(Path(config_path).resolve()),
        "objective_count": 2,
        "objectives": [
            "F1=saturated pessimistic MIC loss + MIC support penalty",
            "F2=saturated pessimistic HC50 loss + HC50 support penalty",
        ],
        "robust_objective_config": asdict(robust_objective_config),
        "cycles_completed": len(cycle_summaries),
        "stop_reason": stop_reason,
        "final_candidate_count": len(archive.sequences),
        "final_candidates_fasta": str(output_dir / "final_candidates.fasta"),
        "final_candidates_csv": str(output_dir / "final_candidates.csv"),
        "final_candidates_audited_csv": str(
            output_dir / "final_candidates_audited.csv"
        ),
        "final_independent_audit": final_audit,
        "cycles": cycle_summaries,
        "final_encoder": str(current_encoder),
        "final_decoder": str(current_decoder),
        "property_models": {
            "mic": [
                str(path) for path in property_predictor.mic_model_paths
            ],
            "hc50": [
                str(path) for path in property_predictor.hc50_model_paths
            ],
            "support": str(property_predictor.support_path),
            "independent_audit_mic": [
                str(path) for path in audit_predictor.mic_model_paths
            ],
            "independent_audit_hc50": [
                str(path) for path in audit_predictor.hc50_model_paths
            ],
        },
        "vae_model_type": "small_transformer_vae",
        "latent_guidance": "preference-guided smooth Tchebycheff",
        "formal_pareto_stage": "10-generation discrete sequence NSGA-II per outer cycle",
        "predictor_frozen": True,
        "audit_predictor_used_for_optimization": False,
        "reproducibility": {
            "nsga_seed": nsga_config.seed,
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate AMP candidates with iterative two-objective NSGA-II."
    )
    parser.add_argument(
        "--config",
        default=str(
            Path(__file__).resolve().parent / "configs" / "iterative_nsga2.json"
        ),
    )
    args = parser.parse_args()
    run_pipeline(args.config)


if __name__ == "__main__":
    main()


__all__ = [
    "VAEPopulationResult",
    "generate_directional_vae_population",
    "generate_fixed_vae_samples",
    "generate_vae_population",
    "run_pipeline",
]
