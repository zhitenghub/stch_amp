"""Baseline latent generation primitives; outer feedback is implemented separately."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence
import numpy as np
from .generation.parallel_guidance import GuidanceWorker, optimize_latents_sharded
from .predictors.property_model import DifferentiablePropertyPredictor
from .sequence.fasta_utils import encode_sequences
from .vae.decoder_utils import DECODER_LENGTH_MODE, infer_decoder_lengths, sample_decoder
from .vae.tchebycheff import TchebycheffConfig, optimize_latents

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
    preference_indices: np.ndarray
    raw_sequences: tuple[str, ...] = ()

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
    decoded_count = 0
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
                )
                history.extend(
                    {"batch": batch_index, **asdict(step)}
                    for step in guidance.history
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
                    "devices": guidance_devices,
                    "device_count": len(guidance_devices),
                    "guidance_batch_size": guidance_batch_size,
                    "shard_count": len(shard_summaries),
                    "shards": shard_summaries,
                }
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
        decoded_count += len(sequences)
        raw_sequences.extend(sequences)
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
        "steps": guidance_config.steps,
        "preference_vectors": guidance_config.preference_vectors,
        "ideal_point": guidance_config.ideal_point,
        "decoder_length_mode": DECODER_LENGTH_MODE,
        **_summarize_decoded_lengths(
            decoded_lengths,
            feedback_max_length=feedback_max_length,
            decoder_max_length=max_length,
        ),
        "decoded_count": decoded_count,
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
    latents = rng.normal(size=(sample_count, latent_dim)).astype(np.float32)
    logits = np.asarray(
        decoder.predict(latents, verbose=0),
        dtype=np.float32,
    )[:, :max_length, :]
    lengths = infer_decoder_lengths(logits)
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

