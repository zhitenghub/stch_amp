from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pytest

import stch_amp.generation.parallel_guidance as parallel
from stch_amp.generation.parallel_guidance import (
    GuidanceWorker,
    optimize_latents_sharded,
    split_guidance_shards,
)
from stch_amp.vae.tchebycheff import (
    LatentGuidanceResult,
    TchebycheffConfig,
    TchebycheffStep,
)


def _fake_result(
    latents: np.ndarray,
    *,
    applied: bool = True,
    reason: str | None = None,
) -> LatentGuidanceResult:
    values = np.asarray(latents, dtype=np.float32)
    optimized = values + 0.25 if applied else values.copy()
    initial = (float(values[:, 0].mean()), 1.0)
    final = (float(optimized[:, 0].mean()), 0.5) if applied else initial
    return LatentGuidanceResult(
        latents=optimized,
        applied=applied,
        reason=reason,
        initial_mean_objectives=initial,
        final_mean_objectives=final,
        mean_rms_displacement=0.25 if applied else 0.0,
        max_rms_displacement=0.25 if applied else 0.0,
        history=(
            TchebycheffStep(
                step=1,
                loss=1.0,
                property_loss=0.9,
                distance_loss=0.1,
                mean_f1=initial[0],
                mean_f2=initial[1],
                mean_rms_displacement=0.25 if applied else 0.0,
                max_rms_displacement=0.25 if applied else 0.0,
            ),
        ),
    )


def _workers(count: int) -> tuple[GuidanceWorker, ...]:
    return tuple(
        GuidanceWorker(
            device="/CPU:0",
            decoder=f"decoder_{index}",
            predictor=f"predictor_{index}",
        )
        for index in range(count)
    )


def test_split_guidance_shards_uses_fixed_boundaries():
    shards = split_guidance_shards(10, 4)

    assert [(shard.start, shard.stop) for shard in shards] == [
        (0, 4),
        (4, 8),
        (8, 10),
    ]


def test_historical_kernels_survive_parallel_progress_configuration(monkeypatch):
    config = TchebycheffConfig(steps=1, min_steps=1, show_progress=True)
    shard_config = replace(config, show_progress=False)
    workers = _workers(2)
    kernels = [object(), object()]
    for worker, kernel in zip(workers, kernels):
        worker.kernels[(shard_config, 2, False)] = kernel

    monkeypatch.setattr(parallel, 'LatentGuidanceKernel',
        lambda *args, **kwargs: pytest.fail('Must reuse the preserved historical kernel'))

    def optimize(decoder, predictor, latents, lengths, passed_config, **kwargs):
        index = int(decoder[-1])
        assert passed_config == shard_config
        assert kwargs['kernel'] is kernels[index]
        return _fake_result(latents)

    monkeypatch.setattr(parallel, 'optimize_latents', optimize)
    result = optimize_latents_sharded(workers, np.zeros((4, 2), np.float32),
        np.full(4, 4, np.int32), config, guidance_batch_size=2)
    assert result.guidance.applied
    for worker, kernel in zip(workers, kernels):
        assert next(iter(worker.kernels.values())) is kernel


@pytest.mark.parametrize("fail_one_shard", [False, True])
def test_shards_preserve_scored_sequences_seeds_and_whole_batch_rollback(monkeypatch, fail_one_shard):
    def fake_optimize(decoder, predictor, latents, lengths, config, **kwargs):
        ids = latents[:, 0].astype(int)
        applied = not (fail_one_shard and ids[0] == 2)
        initial = tuple("A" + "ACDEFGHIK"[i] + "K" for i in ids)
        scored = tuple("R" + "ACDEFGHIK"[i] + "K" for i in ids) if applied else initial
        return replace(_fake_result(latents, applied=applied, reason=None if applied else "nonfinite_loss"),
                       initial_sequences=initial, scored_sequences=scored,
                       scored_lengths=lengths.copy(), row_seeds=kwargs['row_seeds'].copy(),
                       best_steps=np.full(len(ids), int(applied), dtype=np.int32))
    monkeypatch.setattr(parallel, 'optimize_latents', fake_optimize)
    latents = np.column_stack([np.arange(6), np.zeros(6)]).astype(np.float32)
    seeds = np.asarray([82, 98, 123, 94, 7, 9], dtype=np.uint32)
    result = optimize_latents_sharded(_workers(2), latents, np.full(6, 3, np.int32),
        TchebycheffConfig(steps=1, min_steps=1, show_progress=False), guidance_batch_size=2, row_seeds=seeds)
    np.testing.assert_array_equal(result.guidance.row_seeds, seeds)
    np.testing.assert_array_equal(result.guidance.scored_lengths, 3)
    assert len(result.guidance.scored_sequences) == 6
    if fail_one_shard:
        assert result.guidance.scored_sequences == result.guidance.initial_sequences
        np.testing.assert_array_equal(result.guidance.latents, latents)
        np.testing.assert_array_equal(result.guidance.best_steps, 0)
    else:
        assert all(s[0] == 'R' for s in result.guidance.scored_sequences)
        np.testing.assert_array_equal(result.guidance.best_steps, 1)


def test_compiled_worker_reuse_preserves_parallel_results():
    import tensorflow as tf

    class Decoder:
        def __init__(self):
            self.offset = tf.Variable(0.0)

        def __call__(self, latents, training=False):
            del training
            value = latents[:, None, :1] + self.offset
            logits = tf.concat([tf.zeros_like(value), value,
                                tf.zeros((tf.shape(latents)[0], 1, 19))], axis=2)
            return tf.tile(logits, [1, 4, 1])

    class Predictor:
        def guidance_objectives(self, probabilities, lengths):
            del lengths
            value = tf.reduce_mean(probabilities[:, :, 1], axis=1)
            return tf.stack([-value, value * 0.5], axis=1)

    workers = tuple(GuidanceWorker("/CPU:0", Decoder(), Predictor()) for _ in range(2))
    config = TchebycheffConfig(steps=3, min_steps=3, show_progress=False)
    latents = np.zeros((7, 2), dtype=np.float32)
    lengths = np.full(7, 4, dtype=np.int32)
    serial = optimize_latents_sharded(
        workers[:1], latents, lengths, config, guidance_batch_size=3,
    )
    parallel_result = optimize_latents_sharded(
        workers, latents, lengths, config, guidance_batch_size=3,
    )
    assert serial.guidance.applied and parallel_result.guidance.applied
    np.testing.assert_allclose(serial.guidance.latents, parallel_result.guidance.latents)
    for worker in workers:
        assert len(worker.kernels) == 1
        kernel = next(iter(worker.kernels.values()))
        assert kernel.gradient.experimental_get_tracing_count() == 1
        assert kernel.evaluate.experimental_get_tracing_count() == 1

    kernels = [next(iter(worker.kernels.values())) for worker in workers]
    for worker in workers:
        worker.decoder.offset.assign(2.0)
    changed = optimize_latents_sharded(
        workers, latents, lengths, config, guidance_batch_size=3,
    )
    assert changed.guidance.initial_mean_objectives != parallel_result.guidance.initial_mean_objectives
    for worker, kernel in zip(workers, kernels):
        assert next(iter(worker.kernels.values())) is kernel
        assert kernel.gradient.experimental_get_tracing_count() == 1
        assert kernel.evaluate.experimental_get_tracing_count() == 1

    mixed_lengths = lengths.copy()
    mixed_lengths[[1, 3, 4, 5]] = 0
    mixed = optimize_latents_sharded(workers, latents, mixed_lengths, config, guidance_batch_size=3)
    assert mixed.guidance.applied
    empty = mixed_lengths == 0
    np.testing.assert_array_equal(mixed.guidance.latents[empty], latents[empty])
    assert all(sequence == '' for sequence, is_empty in zip(mixed.guidance.scored_sequences, empty) if is_empty)
    restored = optimize_latents_sharded(workers, latents, lengths, config, guidance_batch_size=3)
    np.testing.assert_allclose(restored.guidance.latents, changed.guidance.latents)


def test_sharded_guidance_merges_by_input_order(monkeypatch):
    calls: list[tuple[str, int, float]] = []

    def fake_optimize(
        decoder,
        predictor,
        latents,
        lengths,
        config,
        *,
        preference_offset,
        gradient_scale,
        kernel,
    ):
        del predictor, lengths, config
        start = int(latents[0, 0])
        time.sleep(0.02 if start == 0 else 0.0)
        calls.append((decoder, preference_offset, gradient_scale))
        return _fake_result(latents)

    monkeypatch.setattr(parallel, "optimize_latents", fake_optimize)
    latents = np.arange(16, dtype=np.float32).reshape(8, 2)
    result = optimize_latents_sharded(
        _workers(2),
        latents,
        np.full(8, 12, dtype=np.int32),
        TchebycheffConfig(steps=1, min_steps=1, show_progress=False),
        guidance_batch_size=2,
        preference_offset=10,
    )

    np.testing.assert_allclose(result.guidance.latents, latents + 0.25)
    assert [summary.start for summary in result.shards] == [0, 2, 4, 6]
    assert sorted(calls) == sorted(
        [
            ("decoder_0", 10, 0.25),
            ("decoder_1", 12, 0.25),
            ("decoder_0", 14, 0.25),
            ("decoder_1", 16, 0.25),
        ]
    )
    assert [row["shard"] for row in result.history] == [0, 1, 2, 3]


def test_worker_count_does_not_change_logical_shards(monkeypatch):
    def fake_optimize(
        decoder,
        predictor,
        latents,
        lengths,
        config,
        **kwargs,
    ):
        del decoder, predictor, lengths, config, kwargs
        return _fake_result(latents)

    monkeypatch.setattr(parallel, "optimize_latents", fake_optimize)
    latents = np.arange(24, dtype=np.float32).reshape(12, 2)
    lengths = np.full(12, 15, dtype=np.int32)
    config = TchebycheffConfig(steps=1, min_steps=1, show_progress=False)

    single = optimize_latents_sharded(
        _workers(1),
        latents,
        lengths,
        config,
        guidance_batch_size=3,
    )
    multiple = optimize_latents_sharded(
        _workers(4),
        latents,
        lengths,
        config,
        guidance_batch_size=3,
    )

    np.testing.assert_array_equal(
        single.guidance.latents,
        multiple.guidance.latents,
    )
    assert [(item.start, item.stop) for item in single.shards] == [
        (item.start, item.stop) for item in multiple.shards
    ]


def test_not_applied_shard_rolls_back_the_whole_batch(monkeypatch):
    def fake_optimize(
        decoder,
        predictor,
        latents,
        lengths,
        config,
        **kwargs,
    ):
        del decoder, predictor, lengths, config, kwargs
        if int(latents[0, 0]) == 4:
            return _fake_result(
                latents,
                applied=False,
                reason="nonfinite_gradient",
            )
        return _fake_result(latents)

    monkeypatch.setattr(parallel, "optimize_latents", fake_optimize)
    latents = np.arange(12, dtype=np.float32).reshape(6, 2)
    result = optimize_latents_sharded(
        _workers(2),
        latents,
        np.full(6, 12, dtype=np.int32),
        TchebycheffConfig(steps=1, min_steps=1, show_progress=False),
        guidance_batch_size=2,
    )

    assert not result.guidance.applied
    assert "shard_1:nonfinite_gradient" in str(result.guidance.reason)
    np.testing.assert_array_equal(result.guidance.latents, latents)


def test_worker_exception_identifies_shard_and_device(monkeypatch):
    def fake_optimize(
        decoder,
        predictor,
        latents,
        lengths,
        config,
        **kwargs,
    ):
        del decoder, predictor, lengths, config, kwargs
        if int(latents[0, 0]) == 4:
            raise MemoryError("test failure")
        return _fake_result(latents)

    monkeypatch.setattr(parallel, "optimize_latents", fake_optimize)
    latents = np.arange(12, dtype=np.float32).reshape(6, 2)

    with pytest.raises(
        RuntimeError,
        match=r"shard 1 failed on /CPU:0",
    ):
        optimize_latents_sharded(
            _workers(2),
            latents,
            np.full(6, 12, dtype=np.int32),
            TchebycheffConfig(steps=1, min_steps=1, show_progress=False),
            guidance_batch_size=2,
        )
