from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass, fields, is_dataclass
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
from .sequence.fasta_utils import encode_sequences, write_fasta
from .sequence.sequence_constraints import ConstraintConfig
from .vae.decoder_utils import sample_decoder
from .vae.latent_hypervolume import (
    LatentHypervolumeConfig,
    load_property_surrogate,
    optimize_latents,
)
from .vae.property_surrogate import (
    PropertyDataset,
    PropertySurrogateConfig,
    merge_property_datasets,
    property_dataset_from_records,
)
from .vae.vae_update import (
    EliteSelectionConfig,
    VAEUpdateConfig,
    elite_quality_mask,
    sample_uniref_replay,
    select_elite_sequences,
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
    elite_config: EliteSelectionConfig,
) -> dict[str, object]:
    property_mask = elite_quality_mask(batch.objectives, elite_config)
    elite_mask = np.asarray(batch.feasible, dtype=bool) & property_mask
    records = []
    for index, record in enumerate(batch.records):
        annotated = dict(record)
        annotated["broad_target_property_rule_met"] = bool(property_mask[index])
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
                "min_broad_activity_score": elite_config.min_broad_activity_score,
                "min_hc50_um": elite_config.min_hc50_um,
                "min_p_soluble": elite_config.min_p_soluble,
                "near_activity_margin": elite_config.near_activity_margin,
                "near_log10_hc50_margin": elite_config.near_log10_hc50_margin,
                "near_solubility_margin": elite_config.near_solubility_margin,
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
    from .vae.seq_vae import load_decoder

    decoder = load_decoder(str(Path(decoder_path)))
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


@dataclass(frozen=True)
class VAEPopulationResult:
    """Decoded VAE proposals and latent-search diagnostics."""

    sequences: tuple[str, ...]
    latent_optimization: dict[str, object]
    latent_history: tuple[dict[str, object], ...]
    sampled_latents: np.ndarray | None = None
    latent_origin_ids: tuple[str, ...] = ()
    source_decoder_id: str | None = None

    def __post_init__(self) -> None:
        if self.sampled_latents is None:
            if self.latent_origin_ids or self.source_decoder_id is not None:
                raise ValueError("Latent metadata requires sampled_latents.")
            return
        latents = np.asarray(self.sampled_latents, dtype=np.float32).copy()
        if latents.ndim != 2 or latents.shape[0] != len(self.sequences):
            raise ValueError("sampled_latents must align with generated sequences.")
        if not np.all(np.isfinite(latents)):
            raise ValueError("sampled_latents contain non-finite values.")
        if len(self.latent_origin_ids) != len(self.sequences):
            raise ValueError("latent_origin_ids must align with generated sequences.")
        if not self.source_decoder_id:
            raise ValueError("source_decoder_id is required with sampled_latents.")
        latents.setflags(write=False)
        object.__setattr__(self, "sampled_latents", latents)


def _generate_vae_population_result(
    decoder_path: str | Path,
    *,
    encoder_path: str | Path | None = None,
    latent_center_sequences: Sequence[str] = (),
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
    property_surrogate_path: str | Path | None = None,
    latent_hypervolume_config: LatentHypervolumeConfig | None = None,
) -> VAEPopulationResult:
    """Generate global and optional elite-centred latent proposals."""

    if not 0.0 <= local_fraction <= 1.0:
        raise ValueError("local_fraction must be in [0, 1].")
    if not np.isfinite(local_scale) or local_scale < 0.0:
        raise ValueError("local_scale must be finite and non-negative.")

    decoder = _load_decoder(
        decoder_path,
        latent_dim=latent_dim,
        max_length=max_length,
    )
    rng = np.random.default_rng(seed)
    unique: dict[str, tuple[np.ndarray, str]] = {}
    source_decoder_id = str(Path(decoder_path).resolve())
    batch_size = max(population_size, population_size * oversample_factor)
    hypervolume_config = (
        latent_hypervolume_config
        if latent_hypervolume_config is not None
        else LatentHypervolumeConfig(enabled=False)
    )
    surrogate = None
    if hypervolume_config.enabled and property_surrogate_path is not None:
        surrogate = load_property_surrogate(
            property_surrogate_path,
            latent_dim=latent_dim,
        )
    if not hypervolume_config.enabled:
        skip_reason: str | None = "disabled"
    elif property_surrogate_path is None:
        skip_reason = "no_active_validated_surrogate"
    else:
        skip_reason = None
    batch_summaries: list[dict[str, object]] = []
    history: list[dict[str, object]] = []
    decode_batches_attempted = 0
    center_mean: np.ndarray | None = None
    center_std: np.ndarray | None = None
    if latent_center_sequences:
        if encoder_path is None:
            raise ValueError("encoder_path is required for elite-centred sampling.")
        from .vae.seq_vae import load_encoder

        encoder = load_encoder(str(Path(encoder_path)))
        center_tokens = encode_sequences(
            latent_center_sequences,
            max_length=int(encoder.input_shape[1]),
        )
        mean, log_variance, _ = encoder.predict(center_tokens, verbose=0)
        center_mean = np.asarray(mean, dtype=np.float32)
        center_std = np.exp(0.5 * np.asarray(log_variance, dtype=np.float32))
        if center_mean.shape[1] != latent_dim:
            raise ValueError("Elite latent centres do not match vae.latent_dim.")
    for batch_index in range(max_batches):
        local_count = (
            int(round(batch_size * local_fraction))
            if center_mean is not None
            else 0
        )
        global_count = batch_size - local_count
        latent_parts: list[np.ndarray] = []
        if local_count:
            center_indices = rng.integers(0, len(center_mean), size=local_count)
            noise = rng.normal(size=(local_count, latent_dim)).astype(np.float32)
            latent_parts.append(
                center_mean[center_indices]
                + local_scale * center_std[center_indices] * noise
            )
        if global_count:
            latent_parts.append(
                rng.normal(size=(global_count, latent_dim)).astype(np.float32)
            )
        z = np.concatenate(latent_parts, axis=0)
        rng.shuffle(z, axis=0)
        origin_ids = tuple(
            f"{source_decoder_id}:seed={seed}:batch={batch_index}:row={row}"
            for row in range(len(z))
        )
        if surrogate is not None:
            optimization = optimize_latents(
                surrogate,
                z,
                hypervolume_config,
                seed=int(hypervolume_config.seed + seed + batch_index),
            )
            z = optimization.latents
            batch_summaries.append(
                {
                    "batch": batch_index,
                    "applied": optimization.applied,
                    "reason": optimization.reason,
                    "initial_approximate_hypervolume": (
                        optimization.initial_hypervolume
                    ),
                    "final_approximate_hypervolume": (
                        optimization.final_hypervolume
                    ),
                    "mean_rms_displacement": (
                        optimization.mean_rms_displacement
                    ),
                    "max_rms_displacement": optimization.max_rms_displacement,
                    "effective_seed": optimization.effective_seed,
                }
            )
            history.extend(
                {
                    "batch": batch_index,
                    **asdict(step),
                }
                for step in optimization.history
            )
        lengths = rng.integers(
            min_length,
            max_length + 1,
            size=batch_size,
            dtype=np.int32,
        )
        sequences = sample_decoder(
            decoder,
            z,
            lengths,
            temperature=temperature,
            seed=int(rng.integers(0, 2**31 - 1)),
        )
        if len(sequences) != len(z):
            raise RuntimeError("The VAE decoder returned a misaligned sequence batch.")
        decode_batches_attempted += 1
        for row, sequence in enumerate(sequences):
            if sequence:
                unique.setdefault(sequence, (z[row].copy(), origin_ids[row]))
        if len(unique) >= batch_size:
            break
    if not unique:
        raise RuntimeError("The VAE decoder did not produce any non-empty sequence.")
    initial_hypervolumes = [
        float(batch["initial_approximate_hypervolume"])
        for batch in batch_summaries
    ]
    final_hypervolumes = [
        float(batch["final_approximate_hypervolume"])
        for batch in batch_summaries
    ]
    optimized_batches = sum(bool(batch["applied"]) for batch in batch_summaries)
    if surrogate is not None and optimized_batches == 0:
        skip_reason = "no_batch_improved"
    latent_optimization: dict[str, object] = {
        "enabled": hypervolume_config.enabled,
        "applied": optimized_batches > 0,
        "skip_reason": skip_reason,
        "surrogate_path": (
            None
            if property_surrogate_path is None
            else str(Path(property_surrogate_path))
        ),
        "batches_attempted": len(batch_summaries),
        "batches_optimized": optimized_batches,
        "decode_batches_attempted": decode_batches_attempted,
        "direction_samples": hypervolume_config.direction_samples,
        "configured_steps": hypervolume_config.steps,
        "reference_point": list(hypervolume_config.reference_point),
        "mean_initial_approximate_hypervolume": (
            None
            if not initial_hypervolumes
            else float(np.mean(initial_hypervolumes))
        ),
        "mean_final_approximate_hypervolume": (
            None
            if not final_hypervolumes
            else float(np.mean(final_hypervolumes))
        ),
        "mean_rms_displacement": (
            0.0
            if not batch_summaries
            else float(
                np.mean(
                    [float(batch["mean_rms_displacement"]) for batch in batch_summaries]
                )
            )
        ),
        "max_rms_displacement": (
            0.0
            if not batch_summaries
            else max(
                float(batch["max_rms_displacement"])
                for batch in batch_summaries
            )
        ),
        "batches": batch_summaries,
    }
    selected_sequences = tuple(list(unique)[:batch_size])
    selected_latents = np.stack(
        [unique[sequence][0] for sequence in selected_sequences]
    ).astype(np.float32, copy=False)
    selected_origins = tuple(
        unique[sequence][1] for sequence in selected_sequences
    )
    return VAEPopulationResult(
        sequences=selected_sequences,
        latent_optimization=latent_optimization,
        latent_history=tuple(history),
        sampled_latents=selected_latents,
        latent_origin_ids=selected_origins,
        source_decoder_id=source_decoder_id,
    )


def generate_vae_population(
    decoder_path: str | Path,
    *,
    encoder_path: str | Path | None = None,
    latent_center_sequences: Sequence[str] = (),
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
    """Generate VAE proposals without directional latent optimization."""

    result = _generate_vae_population_result(
        decoder_path,
        encoder_path=encoder_path,
        latent_center_sequences=latent_center_sequences,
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
    encoder_path: str | Path | None = None,
    latent_center_sequences: Sequence[str] = (),
    latent_dim: int,
    population_size: int,
    min_length: int,
    max_length: int,
    temperature: float,
    property_surrogate_path: str | Path | None,
    latent_hypervolume_config: LatentHypervolumeConfig,
    oversample_factor: int = 3,
    local_fraction: float = 0.70,
    local_scale: float = 0.35,
    max_batches: int = 12,
    seed: int = 2025,
) -> VAEPopulationResult:
    """Generate proposals after optional directional optimization of one z batch."""

    return _generate_vae_population_result(
        decoder_path,
        encoder_path=encoder_path,
        latent_center_sequences=latent_center_sequences,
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
        property_surrogate_path=property_surrogate_path,
        latent_hypervolume_config=latent_hypervolume_config,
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


def _merge_elite_candidates(
    archive: CandidateArchive,
    result: NSGA2Result,
    elite_config: EliteSelectionConfig,
) -> CandidateArchive:
    elite = elite_quality_mask(result.pareto_objectives, elite_config)
    in_domain = np.asarray(
        [bool(record.get("solrnn_in_domain", False)) for record in result.pareto_records],
        dtype=bool,
    )
    elite &= in_domain
    sequences = tuple(
        sequence
        for index, sequence in enumerate(result.pareto_sequences)
        if elite[index]
    )
    records = tuple(
        record
        for index, record in enumerate(result.pareto_records)
        if elite[index]
    )
    return archive.merge(sequences, result.pareto_objectives[elite], records)


def _write_final_candidates(output_dir: Path, archive: CandidateArchive) -> None:
    violations = np.zeros(len(archive.sequences), dtype=np.float64)
    records = []
    for record in archive.records:
        annotated = dict(record)
        annotated["broad_elite_final_candidate"] = True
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


def _write_property_dataset(path: Path, dataset: PropertyDataset) -> None:
    """Persist the frozen-predictor labels used to train g(z)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["sequence", "broad_activity_score", "log10_hc50", "p_soluble"]
        )
        for sequence, values in zip(dataset.sequences, dataset.values):
            writer.writerow([sequence, *[float(value) for value in values]])


def _write_property_dataset_npz(path: Path, dataset: PropertyDataset) -> None:
    """Persist labels and optional generation latents without pickle objects."""

    path.parent.mkdir(parents=True, exist_ok=True)
    latent_width = (
        0 if dataset.sampled_latents is None else dataset.sampled_latents.shape[1]
    )
    latents = (
        np.empty((len(dataset.sequences), latent_width), dtype=np.float32)
        if dataset.sampled_latents is None
        else dataset.sampled_latents
    )
    np.savez_compressed(
        path,
        sequences=np.asarray(dataset.sequences, dtype=str),
        properties=dataset.values,
        property_names=np.asarray(
            ["broad_activity_score", "log10_hc50", "p_soluble"],
            dtype=str,
        ),
        sampled_latents=latents,
        sampled_latent_mask=dataset.sampled_latent_mask,
        latent_origin_ids=np.asarray(
            [value or "" for value in dataset.latent_origin_ids],
            dtype=str,
        ),
        source_decoder_ids=np.asarray(
            [value or "" for value in dataset.source_decoder_ids],
            dtype=str,
        ),
    )


def _write_latent_history(
    path: Path,
    history: Sequence[Mapping[str, object]],
) -> None:
    """Persist the step-by-step latent hypervolume trajectory."""

    fieldnames = [
        "batch",
        "step",
        "loss",
        "approximate_hypervolume",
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
    intermediate_dir = resolve_path(base_dir, pipeline_config["intermediate_dir"])
    if output_dir == intermediate_dir:
        raise ValueError("pipeline.output_dir and pipeline.intermediate_dir must differ.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Choose a new pipeline.output_dir "
            "for each run so stale final results cannot be mistaken for current results."
        )
    cycles_dir = intermediate_dir / "cycles"
    if cycles_dir.exists() and any(cycles_dir.iterdir()):
        raise FileExistsError(
            f"Cycle directory is not empty: {cycles_dir}. Choose a new "
            "pipeline.intermediate_dir for each run."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    _write_json(intermediate_dir / "resolved_config.json", config)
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
    elite_config = EliteSelectionConfig(
        **_known_kwargs(
            EliteSelectionConfig,
            config.get("elite_selection", {}),
        )
    )
    update_config = VAEUpdateConfig(
        **_known_kwargs(VAEUpdateConfig, config.get("vae_update", {}))
    )
    surrogate_config = PropertySurrogateConfig(
        **_known_kwargs(
            PropertySurrogateConfig,
            config.get("property_surrogate", {}),
        )
    )
    hypervolume_values = config.get("latent_hypervolume")
    hypervolume_config = (
        LatentHypervolumeConfig(enabled=False)
        if hypervolume_values is None
        else LatentHypervolumeConfig(
            **_known_kwargs(LatentHypervolumeConfig, hypervolume_values)
        )
    )
    replay_pool: list[str] | None = None
    cycle_summaries: list[dict[str, object]] = []
    candidate_archive = empty_candidate_archive()
    property_dataset = PropertyDataset((), np.empty((0, 3), dtype=np.float32))
    current_surrogate: Path | None = None
    latent_center_sequences: tuple[str, ...] = ()
    previous_monitor_fraction: float | None = None
    stagnant_count = 0
    stop_reason: str | None = None
    try:
        cycles = range(stopping_config.max_cycles)
        if bool(pipeline_config.get("show_progress", False)):
            try:
                from tqdm.auto import tqdm
            except ModuleNotFoundError as exc:  # pragma: no cover
                raise ModuleNotFoundError(
                    "tqdm is required when pipeline.show_progress is enabled."
                ) from exc
            cycles = tqdm(
                cycles,
                total=stopping_config.max_cycles,
                desc="Outer VAE cycles",
                unit="cycle",
            )
        for cycle in cycles:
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
            fixed_metrics["measurement_scope"] = (
                "fixed_decoder_samples_for_cross_cycle_comparison"
            )
            fixed_metrics["seed"] = stopping_config.monitor_seed
            _write_json(cycle_dir / "vae_fixed_metrics.json", fixed_metrics)

            proposal_generation = generate_directional_vae_population(
                current_decoder,
                encoder_path=current_encoder,
                latent_center_sequences=latent_center_sequences,
                latent_dim=int(vae_config["latent_dim"]),
                population_size=nsga_config.population_size,
                min_length=constraint_config.min_length,
                max_length=constraint_config.max_length,
                temperature=float(vae_config.get("temperature", 0.85)),
                oversample_factor=int(vae_config.get("oversample_factor", 3)),
                local_fraction=float(vae_config.get("local_fraction", 0.70)),
                local_scale=float(vae_config.get("local_scale", 0.35)),
                seed=seed,
                property_surrogate_path=(
                    current_surrogate if cycle > 0 else None
                ),
                latent_hypervolume_config=hypervolume_config,
            )
            initial = list(proposal_generation.sequences)
            latent_optimization = dict(proposal_generation.latent_optimization)
            if (
                cycle == 0
                and hypervolume_config.enabled
                and not latent_optimization["applied"]
            ):
                latent_optimization["skip_reason"] = (
                    "initial_cycle_collects_surrogate_training_data"
                )
            _write_json(
                cycle_dir / "latent_hypervolume.json",
                latent_optimization,
            )
            _write_latent_history(
                cycle_dir / "latent_hypervolume_history.csv",
                proposal_generation.latent_history,
            )
            _write_json(
                cycle_dir / "latent_sampling.json",
                {
                    "mode": (
                        "elite_centred_plus_global"
                        if latent_center_sequences
                        else "global_standard_normal"
                    ),
                    "elite_centres": len(latent_center_sequences),
                    "local_fraction": (
                        float(vae_config.get("local_fraction", 0.70))
                        if latent_center_sequences
                        else 0.0
                    ),
                    "local_scale": float(vae_config.get("local_scale", 0.35)),
                    "hypervolume_optimization_applied": bool(
                        latent_optimization["applied"]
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
            if tuple(proposal_batch.sequences) != proposal_generation.sequences:
                raise RuntimeError(
                    "Proposal evaluation changed sequence order; latent pairs are unsafe."
                )
            proposal_metrics = _write_scored_batch(
                cycle_dir / "vae_proposals_scored.csv",
                proposal_batch,
                elite_config,
            )
            proposal_metrics["measurement_scope"] = (
                "unique_vae_proposals_before_nsga2"
            )
            proposal_metrics["latent_hypervolume_applied"] = bool(
                latent_optimization["applied"]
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

            cycle_property_data = merge_property_datasets(
                property_dataset_from_records(
                    fixed_batch.sequences,
                    fixed_batch.records,
                ),
                property_dataset_from_records(
                    proposal_batch.sequences,
                    proposal_batch.records,
                    sampled_latents=proposal_generation.sampled_latents,
                    latent_origin_ids=(
                        proposal_generation.latent_origin_ids
                        if proposal_generation.sampled_latents is not None
                        else None
                    ),
                    source_decoder_id=proposal_generation.source_decoder_id,
                ),
                property_dataset_from_records(
                    result.evaluated_sequences,
                    result.evaluated_records,
                ),
            )
            property_dataset = merge_property_datasets(
                property_dataset,
                cycle_property_data,
            )
            _write_property_dataset(
                cycle_dir / "property_surrogate_training_data.csv",
                property_dataset,
            )
            _write_property_dataset_npz(
                cycle_dir / "property_surrogate_training_data.npz",
                property_dataset,
            )
            previous_archive = candidate_archive
            candidate_archive = _merge_elite_candidates(
                previous_archive,
                result,
                elite_config,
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
                elite_selection = {
                    "accepted": False,
                    "reasons": ["empty_pareto_or_no_feasible_initial_population"],
                    "metrics": {"pareto_size": len(result.pareto_sequences)},
                    "elite_indices": [],
                }
            else:
                decision = select_elite_sequences(
                    result.initial_objectives[initial_feasible],
                    result.pareto_objectives,
                    result.pareto_sequences,
                    in_domain=in_domain,
                    config=elite_config,
                )
                elite_selection = _jsonable(decision)
            _write_json(
                cycle_dir / "elite_selection.json",
                elite_selection,
            )

            elite_indices = tuple(
                int(index) for index in elite_selection["elite_indices"]
            )
            elite_sequences = tuple(
                result.pareto_sequences[index] for index in elite_indices
            )
            write_fasta(
                (
                    (f"elite_{index + 1:04d}", sequence)
                    for index, sequence in enumerate(elite_sequences)
                ),
                cycle_dir / "vae_update_elites.fasta",
            )

            vae_updated = False
            update_result: dict[str, object] | None = None
            completed_cycles = cycle + 1
            update_requested = bool(
                elite_selection["accepted"]
                and pipeline_config.get("update_vae", True)
            )
            update_allowed = can_update_vae(completed_cycles, stopping_config)
            enough_property_data = (
                len(property_dataset.sequences) >= surrogate_config.min_samples
            )
            if update_requested and update_allowed and enough_property_data:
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
                    elite_sequences,
                    replay_pool,
                    property_dataset,
                    cycle_dir / "vae_candidate",
                    config=update_config,
                    surrogate_config=surrogate_config,
                    existing_surrogate_path=current_surrogate,
                    property_prediction_function=(
                        evaluator.predict_property_records
                    ),
                )
                update_result = _jsonable(candidate)
                update_result["adopted_for_next_cycle"] = bool(candidate.accepted)
                if candidate.accepted:
                    current_encoder = Path(candidate.encoder_path)
                    current_decoder = Path(candidate.decoder_path)
                    current_surrogate = Path(candidate.surrogate_path)
                    latent_center_sequences = elite_sequences
                    vae_updated = True
                _write_json(cycle_dir / "vae_update_result.json", update_result)
            elif update_requested and not enough_property_data:
                update_result = {
                    "accepted": False,
                    "adopted_for_next_cycle": False,
                    "skipped": True,
                    "reasons": ["insufficient_property_examples_for_surrogate"],
                    "available_property_examples": len(property_dataset.sequences),
                    "required_property_examples": surrogate_config.min_samples,
                }
                _write_json(cycle_dir / "vae_update_result.json", update_result)
            elif update_requested:
                update_result = {
                    "accepted": False,
                    "adopted_for_next_cycle": False,
                    "skipped": True,
                    "reasons": ["no_later_cycle_available_to_use_updated_vae"],
                }
                _write_json(cycle_dir / "vae_update_result.json", update_result)

            stop_decision = assess_iteration_stop(
                completed_cycles=completed_cycles,
                previous_monitor_target_fraction=previous_monitor_fraction,
                current_monitor_target_fraction=float(
                    fixed_metrics["target_quality_fraction"]
                ),
                archive_hypervolume_gain=archive_hypervolume_gain,
                final_candidate_count=len(candidate_archive.sequences),
                vae_updated=vae_updated,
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
                "latent_hypervolume": latent_optimization,
                "vae_fixed_metrics": fixed_metrics,
                "pareto_size": len(result.pareto_sequences),
                "cross_cycle_final_candidate_count": len(
                    candidate_archive.sequences
                ),
                "cross_cycle_archive_hypervolume_gain": archive_hypervolume_gain,
                "elite_count": len(elite_sequences),
                "elite_selection_accepted": bool(elite_selection["accepted"]),
                "property_surrogate_examples": len(property_dataset.sequences),
                "vae_update_allowed": update_allowed,
                "vae_updated": vae_updated,
                "active_encoder_after_cycle": str(current_encoder),
                "active_decoder_after_cycle": str(current_decoder),
                "active_property_surrogate_after_cycle": (
                    None if current_surrogate is None else str(current_surrogate)
                ),
                "latent_centres_for_next_cycle": len(latent_center_sequences),
                "update_result": update_result,
                "stopping": _jsonable(stop_decision),
            }
            cycle_summaries.append(summary)
            _write_json(cycle_dir / "summary.json", summary)
            previous_monitor_fraction = float(
                fixed_metrics["target_quality_fraction"]
            )
            print(
                f"cycle={cycle:03d} generations={result.generations_completed} "
                f"final_candidates={len(candidate_archive.sequences)} "
                f"vae_updated={vae_updated} stagnant={stagnant_count}"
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
        "final_property_surrogate": (
            None if current_surrogate is None else str(current_surrogate)
        ),
        "vae_model_type": "small_transformer_vae",
        "formal_pareto_stage": "10-generation discrete sequence NSGA-II only",
        "elite_definition_count": 1,
        "predictors_frozen": True,
        "reproducibility": {
            "nsga_seed": int(nsga_config.seed),
            "vae_update_seed": int(update_config.seed),
            "property_surrogate_seed": int(surrogate_config.seed),
            "latent_hypervolume_seed": int(hypervolume_config.seed),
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
    "VAEPopulationResult",
    "generate_directional_vae_population",
    "generate_fixed_vae_samples",
    "generate_vae_population",
    "run_pipeline",
]
