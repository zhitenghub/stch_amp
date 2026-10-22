"""Run independent latent-guidance shards on all visible GPUs."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from numbers import Integral
from typing import Sequence

import numpy as np
import tensorflow as tf

from ..vae.tchebycheff import (
    LatentGuidanceKernel,
    LatentGuidanceResult,
    TchebycheffConfig,
    optimize_latents,
)


@dataclass(frozen=True)
class GuidanceWorker:
    """One Decoder and property-predictor replica pinned to one device."""

    device: str
    decoder: object
    predictor: object
    # One entry per worker; decoder variables are synchronized between cycles.
    kernels: dict[tuple[TchebycheffConfig, int, bool], LatentGuidanceKernel] = field(
        default_factory=dict, repr=False, compare=False,
    )


@dataclass(frozen=True)
class GuidanceShard:
    """A stable half-open slice of one proposal batch."""

    index: int
    start: int
    stop: int

    @property
    def size(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True)
class GuidanceShardSummary:
    """Diagnostics for one completed latent-guidance shard."""

    shard: int
    device: str
    start: int
    stop: int
    applied: bool
    reason: str | None
    initial_mean_objectives: tuple[float, float]
    final_mean_objectives: tuple[float, float]
    mean_rms_displacement: float
    max_rms_displacement: float
    actual_steps: int
    best_step: int
    stop_reason: str | None
    initial_loss: float | None
    final_loss: float | None
    best_loss: float | None


@dataclass(frozen=True)
class ShardedGuidanceResult:
    """Merged guidance result and per-device diagnostics."""

    guidance: LatentGuidanceResult
    shards: tuple[GuidanceShardSummary, ...]
    history: tuple[dict[str, object], ...]
    devices: tuple[str, ...]
    guidance_batch_size: int


def split_guidance_shards(
    count: int,
    guidance_batch_size: int,
) -> tuple[GuidanceShard, ...]:
    """Split a batch independently of how many GPUs are visible."""

    if isinstance(count, bool) or not isinstance(count, Integral):
        raise TypeError("count must be an integer.")
    if isinstance(guidance_batch_size, bool) or not isinstance(
        guidance_batch_size,
        Integral,
    ):
        raise TypeError("guidance_batch_size must be an integer.")
    if count < 1:
        raise ValueError("count must be positive.")
    if guidance_batch_size < 1:
        raise ValueError("guidance_batch_size must be positive.")
    return tuple(
        GuidanceShard(
            index=index,
            start=start,
            stop=min(start + guidance_batch_size, count),
        )
        for index, start in enumerate(range(0, count, guidance_batch_size))
    )


def _run_shard(
    worker: GuidanceWorker,
    shard: GuidanceShard,
    latents: np.ndarray,
    lengths: np.ndarray,
    config: TchebycheffConfig,
    *,
    preference_offset: int,
    total_count: int,
    checkpoint_steps: Sequence[int] = (),
    row_seeds: np.ndarray | None = None,
) -> LatentGuidanceResult:
    with tf.device(worker.device):
        mask_empty_rows = bool(np.any(lengths[shard.start:shard.stop] == 0))
        key = (config, latents.shape[1], mask_empty_rows)
        if key not in worker.kernels:
            worker.kernels.clear()
            worker.kernels[key] = LatentGuidanceKernel(
                worker.decoder, worker.predictor, config, latents.shape[1],
                mask_empty_rows=mask_empty_rows,
            )
        optional = {}
        if checkpoint_steps:
            optional["checkpoint_steps"] = checkpoint_steps
        if row_seeds is not None:
            optional["row_seeds"] = row_seeds[shard.start:shard.stop]
        return optimize_latents(
            worker.decoder,
            worker.predictor,
            latents[shard.start : shard.stop],
            lengths[shard.start : shard.stop],
            config,
            preference_offset=preference_offset + shard.start,
            gradient_scale=shard.size / total_count,
            kernel=worker.kernels[key],
            **optional,
        )


def _history_rows(
    shard: GuidanceShard,
    device: str,
    result: LatentGuidanceResult,
) -> list[dict[str, object]]:
    return [
        {
            "shard": shard.index,
            "device": device,
            "start": shard.start,
            "stop": shard.stop,
            "step": step.step,
            "loss": step.loss,
            "property_loss": step.property_loss,
            "distance_loss": step.distance_loss,
            "mean_f1": step.mean_f1,
            "mean_f2": step.mean_f2,
            "mean_rms_displacement": step.mean_rms_displacement,
            "max_rms_displacement": step.max_rms_displacement,
        }
        for step in result.history
    ]


def _weighted_objective_mean(
    results: Sequence[tuple[GuidanceShard, LatentGuidanceResult]],
    attribute: str,
    lengths: np.ndarray,
) -> tuple[float, float]:
    weighted = np.zeros(2, dtype=np.float64)
    count = 0
    for shard, result in results:
        valid_count = int(np.count_nonzero(lengths[shard.start:shard.stop] > 0))
        weighted += valid_count * np.asarray(
            getattr(result, attribute),
            dtype=np.float64,
        )
        count += valid_count
    return tuple(float(value) for value in weighted / count) if count else (0., 0.)


def _merge_results(
    original_latents: np.ndarray,
    completed: Sequence[
        tuple[GuidanceShard, GuidanceWorker, LatentGuidanceResult]
    ],
    *,
    guidance_batch_size: int,
    lengths: np.ndarray,
) -> ShardedGuidanceResult:
    ordered = tuple(sorted(completed, key=lambda item: item[0].start))
    weighted_results = tuple((shard, result) for shard, _, result in ordered)
    initial_mean = _weighted_objective_mean(
        weighted_results,
        "initial_mean_objectives",
        lengths,
    )
    summaries = tuple(
        GuidanceShardSummary(
            shard=shard.index,
            device=worker.device,
            start=shard.start,
            stop=shard.stop,
            applied=result.applied,
            reason=result.reason,
            initial_mean_objectives=result.initial_mean_objectives,
            final_mean_objectives=result.final_mean_objectives,
            mean_rms_displacement=result.mean_rms_displacement,
            max_rms_displacement=result.max_rms_displacement,
            actual_steps=result.actual_steps,
            best_step=result.best_step,
            stop_reason=result.stop_reason,
            initial_loss=result.initial_loss,
            final_loss=result.final_loss,
            best_loss=result.best_loss,
        )
        for shard, worker, result in ordered
    )
    history = tuple(
        row
        for shard, worker, result in ordered
        for row in _history_rows(shard, worker.device, result)
    )
    failed = tuple(
        summary
        for summary in summaries
        if not summary.applied
    )
    devices = tuple(dict.fromkeys(summary.device for summary in summaries))
    initial_sequences = tuple(
        sequence for _, _, result in ordered for sequence in result.initial_sequences
    )
    scored_sequences = tuple(
        sequence for _, _, result in ordered for sequence in result.scored_sequences
    )
    audit = {}
    if initial_sequences or scored_sequences:
        if len(initial_sequences) != len(original_latents) or len(scored_sequences) != len(original_latents):
            raise RuntimeError("Guidance shards returned incomplete scored sequences.")
        for name in ("scored_lengths", "row_seeds", "best_steps"):
            parts = [getattr(result, name) for _, _, result in ordered]
            if any(part is None for part in parts):
                raise RuntimeError(f"Guidance shard is missing {name}.")
            audit[name] = np.concatenate(parts)
        audit.update(initial_sequences=initial_sequences, scored_sequences=scored_sequences)
    if failed:
        reason = ";".join(
            f"shard_{summary.shard}:{summary.reason or 'not_applied'}"
            for summary in failed
        )
        if audit:
            audit["scored_sequences"] = initial_sequences
            audit["best_steps"] = np.zeros(len(original_latents), dtype=np.int32)
        guidance = LatentGuidanceResult(
            np.asarray(original_latents, dtype=np.float32).copy(),
            False,
            reason,
            initial_mean,
            initial_mean,
            0.0,
            0.0,
            (),
            **audit,
        )
        return ShardedGuidanceResult(
            guidance,
            summaries,
            history,
            devices,
            guidance_batch_size,
        )

    final_mean = _weighted_objective_mean(
        weighted_results,
        "final_mean_objectives",
        lengths,
    )
    total_count = len(original_latents)
    mean_displacement = sum(
        shard.size * result.mean_rms_displacement
        for shard, _, result in ordered
    ) / total_count
    max_displacement = max(
        result.max_rms_displacement for _, _, result in ordered
    )
    merged_latents = np.concatenate(
        [result.latents for _, _, result in ordered],
        axis=0,
    )
    checkpoint_keys = tuple(
        step for step, _ in ordered[0][2].checkpoint_latents
    )
    if any(
        tuple(step for step, _ in result.checkpoint_latents) != checkpoint_keys
        for _, _, result in ordered[1:]
    ):
        raise RuntimeError("Guidance shards returned different checkpoints.")
    merged_checkpoints = tuple(
        (
            step,
            np.concatenate(
                [
                    dict(result.checkpoint_latents)[step]
                    for _, _, result in ordered
                ],
                axis=0,
            ),
        )
        for step in checkpoint_keys
    )
    if merged_latents.shape != original_latents.shape:
        raise RuntimeError("Merged latent shards do not match the input shape.")
    if not np.all(np.isfinite(merged_latents)):
        raise RuntimeError("Merged latent shards contain non-finite values.")
    guidance = LatentGuidanceResult(
        merged_latents,
        True,
        None,
        initial_mean,
        final_mean,
        float(mean_displacement),
        float(max_displacement),
        (),
        actual_steps=max(result.actual_steps for _, result in weighted_results),
        stop_reason="see_shards",
        checkpoint_latents=merged_checkpoints,
        **audit,
    )
    return ShardedGuidanceResult(
        guidance,
        summaries,
        history,
        devices,
        guidance_batch_size,
    )


def optimize_latents_sharded(
    workers: Sequence[GuidanceWorker],
    latents: np.ndarray,
    lengths: np.ndarray,
    config: TchebycheffConfig,
    *,
    guidance_batch_size: int,
    preference_offset: int = 0,
    checkpoint_steps: Sequence[int] = (),
    row_seeds: np.ndarray | None = None,
) -> ShardedGuidanceResult:
    """Optimize fixed logical shards on one or more device workers."""

    workers = tuple(workers)
    if not workers:
        raise ValueError("At least one guidance worker is required.")
    if any(not str(worker.device).strip() for worker in workers):
        raise ValueError("Every guidance worker requires a device name.")
    if len({id(worker.decoder) for worker in workers}) != len(workers):
        raise ValueError("Guidance workers must not share a Decoder instance.")
    if len({id(worker.predictor) for worker in workers}) != len(workers):
        raise ValueError(
            "Guidance workers must not share a property-predictor instance."
        )
    values = np.asarray(latents, dtype=np.float32)
    sequence_lengths = np.asarray(lengths, dtype=np.int32)
    if values.ndim != 2 or not len(values):
        raise ValueError("latents must be a non-empty [N, latent_dim] array.")
    if sequence_lengths.shape != (len(values),):
        raise ValueError("lengths must align with latents.")
    if row_seeds is not None:
        row_seeds = np.asarray(row_seeds)
        if row_seeds.shape != (len(values),) or not np.issubdtype(row_seeds.dtype, np.integer):
            raise ValueError("row_seeds must contain one integer per latent row.")
    if not np.all(np.isfinite(values)):
        raise ValueError("latents contain non-finite values.")
    shards = split_guidance_shards(len(values), guidance_batch_size)
    shard_config = (
        config
        if len(shards) == 1
        else replace(config, show_progress=False)
    )
    active_workers = workers[: min(len(workers), len(shards))]
    assignments = tuple(
        (shard, active_workers[shard.index % len(active_workers)])
        for shard in shards
    )
    completed: list[
        tuple[GuidanceShard, GuidanceWorker, LatentGuidanceResult]
    ] = []

    progress = None
    if config.show_progress and len(shards) > 1:
        try:
            from tqdm.auto import tqdm
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise ModuleNotFoundError(
                "tqdm is required when Tchebycheff progress is enabled."
            ) from exc
        progress = tqdm(
            total=len(shards),
            desc="Latent guidance shards",
            unit="shard",
            leave=False,
        )

    if len(active_workers) == 1:
        try:
            for shard, worker in assignments:
                result = _run_shard(
                    worker,
                    shard,
                    values,
                    sequence_lengths,
                    shard_config,
                    preference_offset=preference_offset,
                    total_count=len(values),
                    checkpoint_steps=checkpoint_steps,
                    row_seeds=row_seeds,
                )
                completed.append((shard, worker, result))
                if progress is not None:
                    progress.update(1)
        finally:
            if progress is not None:
                progress.close()
    else:
        executors = tuple(
            ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"guidance_gpu_{index}",
            )
            for index in range(len(active_workers))
        )
        futures: dict[
            Future[LatentGuidanceResult],
            tuple[GuidanceShard, GuidanceWorker],
        ] = {}
        try:
            for shard, worker in assignments:
                worker_index = shard.index % len(active_workers)
                future = executors[worker_index].submit(
                    _run_shard,
                    worker,
                    shard,
                    values,
                    sequence_lengths,
                    shard_config,
                    preference_offset=preference_offset,
                    total_count=len(values),
                    checkpoint_steps=checkpoint_steps,
                    row_seeds=row_seeds,
                )
                futures[future] = (shard, worker)
            for future in as_completed(futures):
                shard, worker = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    for pending in futures:
                        pending.cancel()
                    raise RuntimeError(
                        "Latent-guidance shard "
                        f"{shard.index} failed on {worker.device}."
                    ) from exc
                completed.append((shard, worker, result))
                if progress is not None:
                    progress.update(1)
        finally:
            for executor in executors:
                executor.shutdown(wait=True, cancel_futures=True)
            if progress is not None:
                progress.close()

    if len(completed) != len(shards):
        raise RuntimeError("Latent guidance did not complete every shard.")
    return _merge_results(
        values,
        completed,
        guidance_batch_size=guidance_batch_size,
        lengths=sequence_lengths,
    )


__all__ = [
    "GuidanceShard",
    "GuidanceShardSummary",
    "GuidanceWorker",
    "ShardedGuidanceResult",
    "optimize_latents_sharded",
    "split_guidance_shards",
]
