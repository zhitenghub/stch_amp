from __future__ import annotations

import csv

import numpy as np
import pytest

import amp_iterative_gen.gen_iter as pipeline
from amp_iterative_gen.gen_iter import (
    VAEPopulationResult,
    _write_scored_batch,
    generate_directional_vae_population,
    generate_fixed_vae_samples,
    generate_vae_population,
)
from amp_iterative_gen.nsga2.candidate_evaluator import EvaluationBatch
from amp_iterative_gen.vae.tchebycheff import (
    LatentGuidanceResult,
    TchebycheffConfig,
    TchebycheffStep,
)
from amp_iterative_gen.vae.vae_update import EliteSelectionConfig


def _save_toy_decoder(path, *, latent_dim: int = 4, max_length: int = 10) -> None:
    from tensorflow import keras

    latent = keras.Input(shape=(latent_dim,))
    values = keras.layers.Dense(max_length * 21)(latent)
    logits = keras.layers.Reshape((max_length, 21))(values)
    keras.Model(latent, logits).save(path)


def test_population_result_requires_aligned_finite_latents():
    with pytest.raises(ValueError, match="align"):
        VAEPopulationResult(
            sequences=("ACDEF",),
            latent_guidance={},
            latent_history=(),
            sampled_latents=np.zeros((2, 4), dtype=np.float32),
            latent_origin_ids=("z:0",),
        )


def test_vae_population_generation_is_repeatable(tmp_path):
    path = tmp_path / "decoder.keras"
    _save_toy_decoder(path)

    first = generate_vae_population(
        path,
        latent_dim=4,
        population_size=4,
        min_length=5,
        max_length=8,
        temperature=1.0,
        oversample_factor=2,
        max_batches=2,
        seed=9,
    )
    repeated = generate_vae_population(
        path,
        latent_dim=4,
        population_size=4,
        min_length=5,
        max_length=8,
        temperature=1.0,
        oversample_factor=2,
        max_batches=2,
        seed=9,
    )

    assert len(first) >= 4
    assert all(5 <= len(sequence) <= 8 for sequence in first)
    assert first == repeated


def test_fixed_sampling_retains_duplicates_and_is_repeatable(tmp_path):
    from tensorflow import keras

    latent = keras.Input(shape=(4,))
    bias = np.zeros(10 * 21, dtype=np.float32)
    bias.reshape(10, 21)[:, 1] = 100.0
    values = keras.layers.Dense(
        10 * 21,
        kernel_initializer="zeros",
        bias_initializer=keras.initializers.Constant(bias),
    )(latent)
    logits = keras.layers.Reshape((10, 21))(values)
    path = tmp_path / "decoder.keras"
    keras.Model(latent, logits).save(path)

    first = generate_fixed_vae_samples(
        path,
        latent_dim=4,
        sample_count=8,
        min_length=5,
        max_length=5,
        temperature=1.0,
        seed=17,
    )
    repeated = generate_fixed_vae_samples(
        path,
        latent_dim=4,
        sample_count=8,
        min_length=5,
        max_length=5,
        temperature=1.0,
        seed=17,
    )

    assert first == repeated
    assert len(first) == 8
    assert len(set(first)) == 1


def test_directional_generation_optimizes_each_latent_batch(monkeypatch):
    optimization_calls: list[np.ndarray] = []
    decoding_calls: list[np.ndarray] = []
    sequence_index = 0

    class FakeDecoder:
        input_shape = (None, 4)
        output_shape = (None, 8, 21)

    monkeypatch.setattr(
        pipeline,
        "_load_vae_models",
        lambda *args, **kwargs: (None, FakeDecoder()),
    )

    def fake_optimize(decoder, predictor, latents, lengths, config, **kwargs):
        del decoder, predictor, lengths, config, kwargs
        optimization_calls.append(np.asarray(latents).copy())
        return LatentGuidanceResult(
            latents=np.asarray(latents) + 0.1,
            applied=True,
            reason=None,
            initial_mean_objectives=(1.0, 1.0),
            final_mean_objectives=(0.9, 0.9),
            mean_rms_displacement=0.1,
            max_rms_displacement=0.1,
            history=(
                TchebycheffStep(1, 1.0, 0.9, 0.1, 0.9, 0.9, 0.1, 0.1),
            ),
        )

    def fake_decode(decoder, latents, lengths, *, temperature, seed):
        nonlocal sequence_index
        del decoder, lengths, temperature, seed
        decoding_calls.append(np.asarray(latents).copy())
        alphabet = "ACDEFGHIKLMNPQRSTVWY"
        result = []
        for _ in latents:
            start = sequence_index % (len(alphabet) - 5)
            result.append(alphabet[start : start + 5])
            sequence_index += 1
        return result

    monkeypatch.setattr(pipeline, "optimize_latents", fake_optimize)
    monkeypatch.setattr(pipeline, "sample_decoder", fake_decode)
    result = generate_directional_vae_population(
        "decoder.keras",
        property_predictor=object(),
        tchebycheff_config=TchebycheffConfig(
            steps=1,
            show_progress=False,
        ),
        latent_dim=4,
        population_size=5,
        min_length=5,
        max_length=8,
        temperature=1.0,
        oversample_factor=1,
        max_batches=2,
        seed=37,
    )

    assert optimization_calls
    assert len(optimization_calls) == len(decoding_calls)
    assert all(
        np.allclose(before + 0.1, decoded)
        for before, decoded in zip(optimization_calls, decoding_calls, strict=True)
    )
    assert result.latent_guidance["applied"] is True
    assert result.latent_history
    assert result.sampled_latents.shape == (len(result.sequences), 4)


def test_scored_batch_writes_two_objectives_and_quality_flags(tmp_path):
    sequences = ("ACDEFG", "HIKLMN")
    batch = EvaluationBatch(
        sequences=sequences,
        objectives=np.asarray([[-0.2, -2.2], [0.5, -1.0]], dtype=np.float64),
        constraint_violation=np.zeros(2, dtype=np.float64),
        feasible=np.ones(2, dtype=bool),
        records=tuple({"sequence": sequence} for sequence in sequences),
    )
    path = tmp_path / "scored.csv"
    metrics = _write_scored_batch(path, batch, EliteSelectionConfig())

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    objective_columns = sorted(
        name for name in rows[0] if name.startswith("F") and name[1:].isdigit()
    )
    assert objective_columns == ["F1", "F2"]
    assert metrics["proposal_count"] == 2
    assert metrics["target_quality_count"] == 1
