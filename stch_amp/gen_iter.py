"""Iterative short-peptide generation with latent Tchebycheff guidance."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .config_io import load_config, resolve_path
from .generation.candidate_evaluator import EvaluationBatch
from .generation.candidate_quality import (
    CandidateQualityConfig,
    mic_uncertainty_quality_mask,
    ood_quality_mask,
    property_quality_mask,
    summarize_proposal_quality,
)
from .generation.candidate_selection import CandidateArchive
from .generation.parallel_guidance import (
    GuidanceWorker,
    optimize_latents_sharded,
)
from .predictors.property_model import (
    DifferentiablePropertyPredictor,
    RobustObjectiveConfig,
)
from .sequence.fasta_utils import encode_sequences, write_fasta
from .vae.decoder_utils import (
    DECODER_LENGTH_MODE,
    infer_decoder_lengths,
    sample_decoder,
)
from .vae.tchebycheff import TchebycheffConfig, optimize_latents


ALL_CANDIDATE_COLUMNS = (
    "sequence",
    "length",
    "rule_unique_residues",
    "rule_hydrophobic_fraction",
    "rule_net_charge",
    "broad_mic_um",
    "robust_broad_mic_um",
    "broad_log10_mic_uncertainty",
    "hc50_um",
    "robust_hc50_um",
    "log10_hc50_uncertainty",
    "mic_support_distance",
    "hc50_support_distance",
    "F1",
    "F2",
    "tchebycheff_preference_weights",
    "tchebycheff_score",
    "source_cycle",
)

RANK_CORRECTION_CANDIDATE_COLUMNS = (
    "internal_tchebycheff_score",
    "tchebycheff_score_source",
    "rank_corrected_log10_MIC_Staphylococcus aureus",
    "rank_corrected_log10_MIC_Escherichia coli",
    "rank_corrected_log10_MIC_Pseudomonas aeruginosa",
    "rank_corrected_log10_hc50",
    "rank_corrected_broad_log10_mic",
    "rank_corrected_F1",
    "rank_corrected_F2",
)

FINAL_CANDIDATE_COLUMNS = (
    *ALL_CANDIDATE_COLUMNS,
    "audit_broad_mic_um",
    "audit_hc50_um",
    "primary_robust_targets_met",
    "audit_targets_met",
    "both_models_targets_met",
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
    fieldnames: Sequence[str] | None = None,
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
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    selected_fieldnames = list(fieldnames) if fieldnames is not None else None
    if not rows:
        empty_fields = selected_fieldnames or [
            "sequence",
            "F1",
            "F2",
            "constraint_violation",
            "feasible",
        ]
        with path.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=empty_fields).writeheader()
        return
    if selected_fieldnames is None:
        selected_fieldnames = []
        for row in rows:
            for key in row:
                if key not in selected_fieldnames:
                    selected_fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=selected_fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def _write_scored_batch(
    path: Path,
    batch: EvaluationBatch,
    quality_config: CandidateQualityConfig,
) -> dict[str, object]:
    feasible_mask = np.asarray(batch.feasible, dtype=bool)
    property_mask = np.zeros(len(batch.sequences), dtype=bool)
    uncertainty_mask = np.zeros(len(batch.sequences), dtype=bool)
    support_mask = np.zeros(len(batch.sequences), dtype=bool)
    if np.any(feasible_mask):
        feasible_records = tuple(
            record
            for index, record in enumerate(batch.records)
            if feasible_mask[index]
        )
        property_mask[feasible_mask] = property_quality_mask(
            batch.objectives[feasible_mask],
            quality_config,
            records=feasible_records,
        )
        uncertainty_mask[feasible_mask] = mic_uncertainty_quality_mask(
            feasible_records,
            quality_config,
        )
        support_mask[feasible_mask] = ood_quality_mask(
            feasible_records,
            quality_config,
        )
    quality_mask = (
        feasible_mask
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
        annotated["target_quality_candidate"] = bool(quality_mask[index])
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
                    quality_config.max_robust_broad_log10_mic
                ),
                "max_broad_log10_mic_uncertainty": (
                    quality_config.max_broad_log10_mic_uncertainty
                ),
                "min_robust_hc50_um": quality_config.min_robust_hc50_um,
                "max_mic_ood_penalty": quality_config.max_mic_ood_penalty,
                "max_hc50_ood_penalty": quality_config.max_hc50_ood_penalty,
                "near_log10_mic_margin": quality_config.near_log10_mic_margin,
                "near_log10_hc50_margin": quality_config.near_log10_hc50_margin,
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
    latent_shape = decoder.input_shape[0] if len(decoder.inputs) == 2 else decoder.input_shape
    if int(latent_shape[-1]) != latent_dim:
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
    preference_indices: np.ndarray
    raw_sequences: tuple[str, ...] = ()
    raw_sampled_latents: np.ndarray | None = None
    raw_checkpoint_latents: tuple[tuple[int, np.ndarray], ...] = ()

    def __post_init__(self) -> None:
        latents = np.asarray(self.sampled_latents, dtype=np.float32).copy()
        if latents.ndim != 2 or latents.shape[0] != len(self.sequences):
            raise ValueError("sampled_latents must align with generated sequences.")
        if len(self.latent_origin_ids) != len(self.sequences):
            raise ValueError("latent_origin_ids must align with generated sequences.")
        preference_indices = np.asarray(
            self.preference_indices,
            dtype=np.int32,
        ).copy()
        if preference_indices.shape != (len(self.sequences),):
            raise ValueError("preference_indices must align with generated sequences.")
        if not np.all(np.isfinite(latents)):
            raise ValueError("sampled_latents contain a non-finite value.")
        latents.setflags(write=False)
        preference_indices.setflags(write=False)
        object.__setattr__(self, "sampled_latents", latents)
        object.__setattr__(self, "preference_indices", preference_indices)
        if self.raw_sampled_latents is not None:
            raw_latents = np.asarray(self.raw_sampled_latents, dtype=np.float32).copy()
            if raw_latents.ndim != 2 or raw_latents.shape[0] != len(self.raw_sequences):
                raise ValueError("raw_sampled_latents must align with raw_sequences.")
            if not np.all(np.isfinite(raw_latents)):
                raise ValueError("raw_sampled_latents contain a non-finite value.")
            raw_latents.setflags(write=False)
            object.__setattr__(self, "raw_sampled_latents", raw_latents)
        for step, checkpoint in self.raw_checkpoint_latents:
            values = np.asarray(checkpoint, dtype=np.float32)
            if values.ndim != 2 or values.shape[0] != len(self.raw_sequences):
                raise ValueError(f"raw checkpoint {step} does not align with raw_sequences.")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"raw checkpoint {step} contains a non-finite value.")


def _summarize_decoded_lengths(
    lengths: Sequence[int],
    *,
    feedback_max_length: int | None = None,
    decoder_max_length: int | None = None,
) -> dict[str, object]:
    """Summarize unfiltered Decoder lengths without hiding long outputs."""

    values = np.asarray(lengths, dtype=np.int32)
    if values.ndim != 1 or not len(values):
        raise ValueError("At least one decoded length is required.")
    if np.any(values < 0):
        raise ValueError("Decoded lengths cannot be negative.")
    if decoder_max_length is not None and (
        decoder_max_length < 1 or np.any(values > decoder_max_length)
    ):
        raise ValueError("Decoded lengths must fit within the Decoder width.")
    if feedback_max_length is not None and feedback_max_length < 1:
        raise ValueError("feedback_max_length must be positive when provided.")

    unique_lengths, counts = np.unique(values, return_counts=True)
    summary: dict[str, object] = {
        "decoded_length_min": int(values.min()),
        "decoded_length_q1": float(np.percentile(values, 25)),
        "decoded_length_median": float(np.median(values)),
        "decoded_length_q3": float(np.percentile(values, 75)),
        "decoded_length_max": int(values.max()),
        "empty_decoded_count": int(np.count_nonzero(values == 0)),
        "decoded_length_distribution": {
            str(int(length)): int(count)
            for length, count in zip(unique_lengths, counts, strict=True)
        },
    }
    if feedback_max_length is not None:
        above_feedback = int(np.count_nonzero(values > feedback_max_length))
        summary.update(
            {
                "feedback_max_length": feedback_max_length,
                "above_feedback_max_count": above_feedback,
                "above_feedback_max_fraction": above_feedback / len(values),
            }
        )
    if decoder_max_length is not None:
        at_limit = int(np.count_nonzero(values == decoder_max_length))
        summary.update(
            {
                "decoder_max_length": decoder_max_length,
                "at_decoder_limit_count": at_limit,
                "at_decoder_limit_fraction": at_limit / len(values),
            }
        )
    return summary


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
    max_length: int,
    temperature: float,
    feedback_max_length: int | None = None,
    oversample_factor: int = 3,
    local_fraction: float = 0.70,
    local_scale: float = 0.35,
    max_batches: int = 12,
    seed: int = 2025,
    preference_offset: int = 0,
    loaded_encoder: object | None = None,
    loaded_decoder: object | None = None,
    guidance_workers: Sequence[GuidanceWorker] = (),
    guidance_batch_size: int | None = None,
    checkpoint_steps: Sequence[int] = (),
    independent_row_seeds: bool = False,
) -> VAEPopulationResult:
    if not 0.0 <= local_fraction <= 1.0:
        raise ValueError("local_fraction must be in [0, 1].")
    if not np.isfinite(local_scale) or local_scale < 0.0:
        raise ValueError("local_scale must be finite and non-negative.")
    if loaded_decoder is None:
        encoder, decoder = _load_vae_models(
            encoder_path,
            decoder_path,
            latent_dim=latent_dim,
            max_length=max_length,
        )
    else:
        encoder = loaded_encoder
        decoder = loaded_decoder
        if int(decoder.input_shape[-1]) != latent_dim:
            raise ValueError("VAE Decoder latent width does not match vae.latent_dim.")
        if int(decoder.output_shape[1]) < max_length:
            raise ValueError("Requested sequence length exceeds Decoder output length.")
        if latent_center_sequences and encoder is None:
            raise ValueError("A loaded Encoder is required for centred sampling.")
    rng = np.random.default_rng(seed)
    target_count = max(population_size, population_size * oversample_factor)
    unique: dict[str, tuple[np.ndarray, str, int]] = {}
    center_mean: np.ndarray | None = None
    center_std: np.ndarray | None = None
    center_origins: tuple[str, ...] = ()
    if latent_center_sequences:
        if encoder is None:
            raise ValueError("encoder_path is required for candidate-centred sampling.")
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
            else tuple(f"candidate:{index}" for index in range(len(center_mean)))
        )
        if len(center_origins) != len(center_mean):
            raise ValueError("latent_center_origin_ids must align with centres.")
    elif latent_center_origin_ids:
        raise ValueError("latent_center_origin_ids require centre sequences.")

    batch_summaries: list[dict[str, object]] = []
    history: list[dict[str, object]] = []
    decoded_lengths: list[int] = []
    raw_sequences: list[str] = []
    raw_sampled_latents: list[np.ndarray] = []
    raw_checkpoint_parts: dict[int, list[np.ndarray]] = {}
    decoded_count = 0
    local_proposal_count = 0
    global_proposal_count = 0
    batch_size = target_count
    for batch_index in range(max_batches):
        local_count = (
            int(round(batch_size * local_fraction))
            if center_mean is not None
            else 0
        )
        global_count = batch_size - local_count
        local_proposal_count += local_count
        global_proposal_count += global_count
        parts: list[np.ndarray] = []
        origins: list[str] = []
        if local_count:
            if center_std is None:
                raise RuntimeError("Candidate latent centres are incomplete.")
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
        row_seeds = None
        if independent_row_seeds or (
            guidance_config.enabled and guidance_config.guidance_input_mode == "hard_straight_through"
        ):
            row_seeds = np.asarray(
                [
                    np.random.SeedSequence([seed, batch_index, row]).generate_state(1)[0]
                    for row in range(len(latents))
                ],
                dtype=np.uint32,
            )
        initial_latents = latents.copy() if checkpoint_steps else None
        initial_logits = np.asarray(
            decoder.predict(latents, verbose=0),
            dtype=np.float32,
        )[:, :max_length, :]
        lengths = infer_decoder_lengths(initial_logits)
        decoded_lengths.extend(int(value) for value in lengths)
        batch_preference_offset = (
            int(preference_offset) + batch_index * len(latents)
        )
        preference_indices = (
            np.arange(len(latents), dtype=np.int32) + batch_preference_offset
        ) % len(guidance_config.preference_vectors)
        scored_sequences = None
        if guidance_config.enabled:
            if property_predictor is None:
                raise ValueError("Enabled latent guidance requires a property predictor.")
            shard_summaries: list[dict[str, object]] = []
            guidance_devices: tuple[str, ...] = ()
            if guidance_workers:
                if guidance_batch_size is None:
                    raise ValueError(
                        "guidance_batch_size is required with guidance_workers."
                    )
                sharded = optimize_latents_sharded(
                    guidance_workers,
                    latents,
                    lengths,
                    guidance_config,
                    guidance_batch_size=guidance_batch_size,
                    preference_offset=batch_preference_offset,
                    checkpoint_steps=checkpoint_steps,
                    row_seeds=row_seeds,
                )
                guidance = sharded.guidance
                shard_summaries = [
                    asdict(summary) for summary in sharded.shards
                ]
                guidance_devices = sharded.devices
                history.extend(
                    {"batch": batch_index, **row}
                    for row in sharded.history
                )
            else:
                guidance = optimize_latents(
                    decoder,
                    property_predictor,
                    latents,
                    lengths,
                    guidance_config,
                    preference_offset=batch_preference_offset,
                    checkpoint_steps=checkpoint_steps,
                    row_seeds=row_seeds,
                )
                history.extend(
                    {"batch": batch_index, **asdict(step)}
                    for step in guidance.history
                )
            latents = guidance.latents
            if guidance_config.guidance_input_mode == "hard_straight_through":
                if len(guidance.scored_sequences) != len(latents):
                    raise RuntimeError("Hard guidance did not retain every scored sequence.")
                if not np.array_equal(guidance.scored_lengths, lengths):
                    raise RuntimeError("Guidance scoring lengths changed unexpectedly.")
                scored_sequences = list(guidance.scored_sequences)
            if checkpoint_steps:
                if initial_latents is None:
                    raise RuntimeError("Initial latent checkpoint was not retained.")
                for step, values in guidance.checkpoint_latents:
                    raw_checkpoint_parts.setdefault(step, []).append(values)
            batch_summaries.append(
                {
                    "batch": batch_index,
                    "actual_steps": guidance.actual_steps,
                    "best_step": guidance.best_step if not shard_summaries else None,
                    "stop_reason": guidance.stop_reason,
                    "initial_loss": guidance.initial_loss,
                    "final_loss": guidance.final_loss,
                    "best_loss": guidance.best_loss,
                    "applied": guidance.applied,
                    "reason": guidance.reason,
                    "initial_mean_objectives": guidance.initial_mean_objectives,
                    "final_mean_objectives": guidance.final_mean_objectives,
                    "mean_rms_displacement": guidance.mean_rms_displacement,
                    "max_rms_displacement": guidance.max_rms_displacement,
                    "devices": guidance_devices,
                    "device_count": len(guidance_devices),
                    "guidance_batch_size": guidance_batch_size,
                    "shard_count": len(shard_summaries),
                    "shards": shard_summaries,
                    "sequence_audit": [
                        {
                            "sample_id": f"{seed}:{batch_index}:{row}",
                            "row_seed": int(guidance.row_seeds[row]),
                            "length": int(lengths[row]),
                            "best_step": int(guidance.best_steps[row]),
                            "scored_sequence": sequence,
                            "output_sequence": sequence,
                        }
                        for row, sequence in enumerate(guidance.scored_sequences)
                    ],
                }
            )
        decoder_arguments = {
            "temperature": temperature,
            "seed": int(rng.integers(0, 2**31 - 1)),
        }
        if row_seeds is not None:
            decoder_arguments["row_seeds"] = row_seeds
        if scored_sequences is not None:
            sequences = scored_sequences
        else:
            sequences = sample_decoder(
                decoder, latents, lengths, **decoder_arguments,
            )
        if len(sequences) != len(latents):
            raise RuntimeError("Decoder returned a misaligned sequence batch.")
        decoded_count += len(sequences)
        raw_sequences.extend(sequences)
        if initial_latents is not None:
            raw_sampled_latents.extend(initial_latents)
        for row, sequence in enumerate(sequences):
            if sequence:
                unique.setdefault(
                    sequence,
                    (
                        latents[row].copy(),
                        origins[row],
                        int(preference_indices[row]),
                    ),
                )
        if len(unique) >= target_count:
            break
    if not unique:
        raise RuntimeError("Decoder did not produce any non-empty sequence.")
    selected_sequences = tuple(list(unique)[:target_count])
    selected_latents = np.stack(
        [unique[sequence][0] for sequence in selected_sequences]
    )
    selected_origins = tuple(unique[sequence][1] for sequence in selected_sequences)
    selected_preferences = np.asarray(
        [unique[sequence][2] for sequence in selected_sequences],
        dtype=np.int32,
    )
    applied = sum(bool(item["applied"]) for item in batch_summaries)
    summary: dict[str, object] = {
        "enabled": guidance_config.enabled,
        "applied": applied > 0,
        "batches_attempted": len(batch_summaries),
        "batches_applied": applied,
        "max_steps": guidance_config.steps,
        "min_steps": guidance_config.min_steps,
        "patience": guidance_config.patience,
        "guidance_input_mode": guidance_config.guidance_input_mode,
        "min_relative_improvement": guidance_config.min_relative_improvement,
        "preference_vectors": guidance_config.preference_vectors,
        "ideal_point": guidance_config.ideal_point,
        "decoder_length_mode": DECODER_LENGTH_MODE,
        **_summarize_decoded_lengths(
            decoded_lengths,
            feedback_max_length=feedback_max_length,
            decoder_max_length=max_length,
        ),
        "decoded_count": decoded_count,
        "local_proposal_count": local_proposal_count,
        "global_proposal_count": global_proposal_count,
        "unique_decoded_count": len(unique),
        "batches": batch_summaries,
    }
    return VAEPopulationResult(
        selected_sequences,
        summary,
        tuple(history),
        selected_latents,
        selected_origins,
        selected_preferences,
        tuple(raw_sequences),
        (
            np.asarray(raw_sampled_latents, dtype=np.float32)
            if checkpoint_steps
            else None
        ),
        tuple(
            (step, np.concatenate(parts, axis=0))
            for step, parts in sorted(raw_checkpoint_parts.items())
        ),
    )


def generate_vae_population(
    decoder_path: str | Path,
    *,
    encoder_path: str | Path | None = None,
    latent_center_sequences: Sequence[str] = (),
    latent_center_origin_ids: Sequence[str] = (),
    latent_dim: int,
    population_size: int,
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
    max_length: int,
    temperature: float,
    oversample_factor: int = 3,
    local_fraction: float = 0.70,
    local_scale: float = 0.35,
    max_batches: int = 12,
    seed: int = 2025,
    preference_offset: int = 0,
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
        max_length=max_length,
        temperature=temperature,
        oversample_factor=oversample_factor,
        local_fraction=local_fraction,
        local_scale=local_scale,
        max_batches=max_batches,
        seed=seed,
        preference_offset=preference_offset,
    )


def generate_fixed_vae_samples(
    decoder_path: str | Path,
    *,
    latent_dim: int,
    sample_count: int,
    max_length: int,
    temperature: float,
    seed: int,
    loaded_decoder: object | None = None,
    row_seeds: np.ndarray | Sequence[int] | None = None,
    fixed_latents: np.ndarray | None = None,
) -> list[str]:
    if sample_count < 1:
        raise ValueError("sample_count must be positive.")
    if loaded_decoder is None:
        _, decoder = _load_vae_models(
            None,
            decoder_path,
            latent_dim=latent_dim,
            max_length=max_length,
        )
    else:
        decoder = loaded_decoder
        if int(decoder.input_shape[-1]) != latent_dim:
            raise ValueError(
                "VAE Decoder latent width does not match vae.latent_dim."
            )
        if int(decoder.output_shape[1]) < max_length:
            raise ValueError(
                "Requested sequence length exceeds Decoder output length."
            )
    rng = np.random.default_rng(seed)
    latents = (
        rng.normal(size=(sample_count, latent_dim)).astype(np.float32)
        if fixed_latents is None else np.asarray(fixed_latents, dtype=np.float32)
    )
    if latents.shape != (sample_count, latent_dim) or not np.isfinite(latents).all():
        raise ValueError("fixed_latents must have finite shape [sample_count, latent_dim].")
    logits = np.asarray(
        decoder.predict(latents, verbose=0),
        dtype=np.float32,
    )[:, :max_length, :]
    lengths = infer_decoder_lengths(logits)
    decoder_arguments = {
        "temperature": temperature,
        "seed": int(rng.integers(0, 2**31 - 1)),
    }
    if row_seeds is not None:
        decoder_arguments["row_seeds"] = row_seeds
    sequences = sample_decoder(decoder, latents, lengths, **decoder_arguments)
    if len(sequences) != sample_count:
        raise RuntimeError("Decoder returned an incomplete fixed sample.")
    return sequences


def _write_all_candidates(output_dir: Path, archive: CandidateArchive) -> None:
    sequences, objectives, source_records, preferences, scores = archive.arrays()
    records: list[dict[str, object]] = []
    for index, record in enumerate(source_records):
        annotated = dict(record)
        annotated["broad_mic_um"] = 10.0 ** float(
            annotated["broad_log10_mic_score"]
        )
        annotated["robust_broad_mic_um"] = 10.0 ** float(
            annotated["robust_broad_log10_mic"]
        )
        annotated["robust_hc50_um"] = 10.0 ** float(
            annotated["robust_log10_hc50"]
        )
        annotated["selected_for_final_archive"] = True
        annotated["tchebycheff_preference_index"] = int(preferences[index])
        annotated["tchebycheff_score"] = float(scores[index])
        records.append(annotated)
    _write_candidate_csv(
        output_dir / "all_candidates.csv",
        sequences,
        objectives,
        np.zeros(len(sequences), dtype=np.float64),
        records,
        fieldnames=(
            (*ALL_CANDIDATE_COLUMNS, *RANK_CORRECTION_CANDIDATE_COLUMNS)
            if any("rank_corrected_F1" in record for record in records)
            else ALL_CANDIDATE_COLUMNS
        ),
    )
    write_fasta(
        (
            (f"final_{index + 1:05d}", sequence)
            for index, sequence in enumerate(sequences)
        ),
        output_dir / "all_candidates.fasta",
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
    *,
    final_candidates_path: Path | None = None,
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
            fieldnames=(
                FINAL_CANDIDATE_COLUMNS
                if final_candidates_path is not None
                else None
            ),
        )
        if final_candidates_path is not None:
            _write_candidate_csv(
                final_candidates_path,
                (),
                np.empty((0, 2), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                (),
                fieldnames=FINAL_CANDIDATE_COLUMNS,
            )
            write_fasta((), final_candidates_path.with_suffix(".fasta"))
        return {
            "candidate_count": 0,
            "both_models_target_pass_count": 0,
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
        record["broad_mic_um"] = 10.0 ** float(primary_raw_mic[index])
        record["robust_broad_mic_um"] = 10.0 ** float(
            primary_robust_mic[index]
        )
        record["robust_hc50_um"] = 10.0 ** float(
            primary_robust_hc50[index]
        )
        record.update(
            {
                "audit_model_role": "independent_CNN_check_only",
                "audit_broad_log10_mic": float(audit_mic[index]),
                "audit_log10_hc50": float(audit_hc50[index]),
                "audit_broad_mic_um": 10.0 ** float(audit_mic[index]),
                "audit_hc50_um": 10.0 ** float(audit_hc50[index]),
                "audit_mic_delta_from_primary_raw": float(
                    audit_mic[index] - primary_raw_mic[index]
                ),
                "audit_hc50_delta_from_primary_raw": float(
                    audit_hc50[index] - primary_raw_hc50[index]
                ),
                "primary_robust_targets_met": bool(main_pass[index]),
                "audit_targets_met": bool(audit_pass[index]),
                "both_models_targets_met": bool(
                    main_pass[index] and audit_pass[index]
                ),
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
        fieldnames=(
            FINAL_CANDIDATE_COLUMNS
            if final_candidates_path is not None
            else None
        ),
    )
    both_pass = main_pass & audit_pass
    if final_candidates_path is not None:
        passed_indices = np.flatnonzero(both_pass)
        passed_sequences = tuple(sequences[index] for index in passed_indices)
        passed_objectives = main_objectives[passed_indices]
        passed_records = tuple(records[index] for index in passed_indices)
        _write_candidate_csv(
            final_candidates_path,
            passed_sequences,
            passed_objectives,
            np.zeros(len(passed_sequences), dtype=np.float64),
            passed_records,
            fieldnames=FINAL_CANDIDATE_COLUMNS,
        )
        write_fasta(
            (
                (f"both_models_passed_{index + 1:05d}", sequence)
                for index, sequence in enumerate(passed_sequences)
            ),
            final_candidates_path.with_suffix(".fasta"),
        )
    agreement = main_pass == audit_pass
    summary: dict[str, object] = {
        "candidate_count": len(sequences),
        "role": (
            "CNN audit only; excluded from latent guidance and VAE update"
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
        "both_models_target_pass_count": int(np.count_nonzero(both_pass)),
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
        "shard",
        "device",
        "start",
        "stop",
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
    """Run the current Tchebycheff-guided short-peptide pipeline."""

    from .generation.pipeline import run_pipeline as run_generation_pipeline

    return run_generation_pipeline(config_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate short AMP candidates with two-objective latent guidance."
    )
    parser.add_argument(
        "--config",
        default=str(
            Path(__file__).resolve().parent / "configs" / "iterative_generation.json"
        ),
    )
    parser.add_argument(
        "--harvest-only-from", type=Path,
        help="Completed experiment root; reuse its best checkpoint without training.",
    )
    parser.add_argument("--harvest-output", type=Path, help="New output directory for harvest-only mode.")
    parser.add_argument("--harvest-sampling", choices=("global", "mixed"), default="mixed")
    parser.add_argument("--harvest-target-count", type=int)
    parser.add_argument("--harvest-seed", type=int)
    parser.add_argument("--harvest-max-proposals", type=int)
    args = parser.parse_args()
    if args.harvest_only_from is not None:
        if args.harvest_output is None:
            parser.error("--harvest-output is required with --harvest-only-from.")
        from .generation.pipeline import run_final_harvest

        run_final_harvest(
            args.harvest_only_from, args.harvest_output,
            sampling_mode=args.harvest_sampling,
            target_count=args.harvest_target_count,
            seed=args.harvest_seed,
            max_proposals=args.harvest_max_proposals,
        )
    elif (
        args.harvest_output is not None or args.harvest_sampling != "mixed"
        or args.harvest_target_count is not None or args.harvest_seed is not None
        or args.harvest_max_proposals is not None
    ):
        parser.error("Harvest options require --harvest-only-from.")
    else:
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
