from __future__ import annotations

import csv
import json

import numpy as np
import pytest

import amp_iterative_gen.gen_iter as pipeline
from amp_iterative_gen.gen_iter import (
    VAEPopulationResult,
    _write_scored_batch,
    generate_directional_vae_population,
    generate_fixed_vae_samples,
    generate_vae_population,
    run_pipeline,
)
from amp_iterative_gen.nsga2.candidate_evaluator import EvaluationBatch
from amp_iterative_gen.nsga2.nsga2_search import NSGA2Result
from amp_iterative_gen.vae.seq_vae import build_sequence_vae
from amp_iterative_gen.vae.latent_hypervolume import (
    LatentHypervolumeConfig,
    LatentHypervolumeResult,
)
from amp_iterative_gen.vae.vae_update import EliteSelectionConfig, VAEUpdateResult


def test_vae_population_generation_uses_decoder(tmp_path):
    from tensorflow import keras

    latent = keras.Input(shape=(4,))
    values = keras.layers.Dense(10 * 21)(latent)
    logits = keras.layers.Reshape((10, 21))(values)
    decoder = keras.Model(latent, logits)
    path = tmp_path / "decoder.keras"
    decoder.save(path)
    sequences = generate_vae_population(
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
    assert len(sequences) >= 4
    assert all(5 <= len(sequence) <= 8 for sequence in sequences)
    assert sequences == repeated


def test_fixed_sampling_is_repeatable_and_retains_duplicates(tmp_path):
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
    decoder = keras.Model(latent, logits)
    path = tmp_path / "decoder.keras"
    decoder.save(path)

    fixed = generate_fixed_vae_samples(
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
    assert fixed == repeated
    assert len(fixed) == 8
    assert len(set(fixed)) == 1


def test_population_can_mix_elite_centred_and_global_latent_samples(tmp_path):
    _, encoder, decoder = build_sequence_vae(
        max_length=10,
        latent_dim=4,
        model_dim=8,
        num_heads=2,
        feed_forward_dim=16,
        num_encoder_blocks=1,
        num_decoder_blocks=1,
        dropout=0.0,
    )
    encoder_path = tmp_path / "encoder.keras"
    decoder_path = tmp_path / "decoder.keras"
    encoder.save(encoder_path)
    decoder.save(decoder_path)

    first = generate_vae_population(
        decoder_path,
        encoder_path=encoder_path,
        latent_center_sequences=["ACDEFG", "HIKLMN"],
        latent_dim=4,
        population_size=4,
        min_length=5,
        max_length=8,
        temperature=1.0,
        oversample_factor=2,
        local_fraction=0.75,
        local_scale=0.25,
        max_batches=2,
        seed=19,
    )
    repeated = generate_vae_population(
        decoder_path,
        encoder_path=encoder_path,
        latent_center_sequences=["ACDEFG", "HIKLMN"],
        latent_dim=4,
        population_size=4,
        min_length=5,
        max_length=8,
        temperature=1.0,
        oversample_factor=2,
        local_fraction=0.75,
        local_scale=0.25,
        max_batches=2,
        seed=19,
    )

    assert len(first) >= 4
    assert first == repeated


def test_directional_generation_uses_a_fresh_latent_for_each_decoded_sequence(
    monkeypatch,
):
    optimization_calls = []
    decoding_calls = []

    monkeypatch.setattr(pipeline, "_load_decoder", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        pipeline,
        "load_property_surrogate",
        lambda *args, **kwargs: object(),
    )

    def fake_optimize(surrogate, latents, config, *, seed):
        optimization_calls.append(np.asarray(latents).copy())
        return LatentHypervolumeResult(
            latents=latents + 0.1,
            applied=True,
            reason=None,
            initial_hypervolume=1.0,
            final_hypervolume=1.1,
            mean_rms_displacement=0.1,
            max_rms_displacement=0.1,
            effective_seed=seed,
        )

    def fake_decode(decoder, latents, lengths, *, temperature, seed):
        decoding_calls.append(np.asarray(latents).copy())
        return ["ACDEF"] * len(latents)

    monkeypatch.setattr(pipeline, "optimize_latents", fake_optimize)
    monkeypatch.setattr(pipeline, "sample_decoder", fake_decode)

    result = generate_directional_vae_population(
        "decoder.keras",
        latent_dim=4,
        population_size=4,
        min_length=5,
        max_length=8,
        temperature=1.0,
        property_surrogate_path="surrogate.keras",
        latent_hypervolume_config=LatentHypervolumeConfig(
            steps=2,
            direction_samples=8,
        ),
        oversample_factor=2,
        max_batches=3,
        seed=37,
    )

    assert len(optimization_calls) == 3
    assert len(decoding_calls) == 3
    assert all(
        np.array_equal(before + 0.1, decoded)
        for before, decoded in zip(
            optimization_calls,
            decoding_calls,
            strict=True,
        )
    )
    assert not np.array_equal(decoding_calls[0], decoding_calls[1])
    assert result.latent_optimization["decode_batches_attempted"] == 3
    assert result.latent_optimization["batches_optimized"] == 3
    assert result.sampled_latents is not None
    np.testing.assert_array_equal(result.sampled_latents[0], decoding_calls[0][0])
    assert len(result.latent_origin_ids) == len(result.sequences) == 1
    assert result.source_decoder_id is not None


def test_raw_proposal_metrics_require_feasibility_and_write_scores(tmp_path):
    batch = EvaluationBatch(
        sequences=("ACDEFG", "HIKLMN", "PQRSTV"),
        objectives=np.asarray(
            [
                [0.0, -2.0, 0.5],
                [0.0, -2.0, 0.5],
                [0.1, -1.9, 0.6],
            ],
            dtype=float,
        ),
        constraint_violation=np.asarray([0.0, 1.0, 0.0], dtype=float),
        feasible=np.asarray([True, False, True]),
        records=({}, {}, {}),
    )
    output = tmp_path / "vae_proposals_scored.csv"

    metrics = _write_scored_batch(output, batch, EliteSelectionConfig())

    assert metrics["proposal_count"] == 3
    assert metrics["feasible_count"] == 2
    assert metrics["feasible_fraction"] == pytest.approx(2 / 3)
    assert metrics["target_quality_count"] == 1
    assert metrics["target_quality_fraction"] == pytest.approx(1 / 3)
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["target_quality_candidate"] for row in rows] == [
        "True",
        "False",
        "False",
    ]


@pytest.mark.parametrize("update_accepted", [False, True])
def test_pipeline_adopts_update_after_health_checks(
    tmp_path,
    monkeypatch,
    update_accepted,
):
    old_decoder = tmp_path / "old_decoder.keras"
    candidate_decoder = tmp_path / "candidate_decoder.keras"
    candidate_encoder = tmp_path / "candidate_encoder.keras"
    config = {
        "pipeline": {
            "output_dir": "generation",
            "intermediate_dir": "intermediate",
            "prediction_cache": "intermediate/predictions.sqlite",
            "update_vae": True,
        },
        "stopping": {
            "min_cycles": 2,
            "max_cycles": 2,
            "patience": 3,
            "monitor_sample_count": 2,
            "min_final_candidates": 1,
        },
        "vae": {
            "encoder_path": "old_encoder.keras",
            "decoder_path": old_decoder.name,
            "uniref_csv": "uniref.csv",
            "latent_dim": 4,
            "replay_pool_size": 2,
        },
        "predictors": {},
        "constraints": {},
        "nsga2": {"population_size": 4, "generations": 10},
        "elite_selection": {
            "min_pareto_size": 1,
            "min_elite_size": 1,
            "min_elite_fraction": 0.0,
            "min_unique_fraction": 0.0,
            "min_median_edit_distance": 0.0,
            "min_cluster_fraction": 0.0,
            "min_hypervolume_improvement": -1.0,
            "max_low_complexity_fraction": 1.0,
        },
        "property_surrogate": {
            "min_samples": 2,
            "max_samples": 16,
            "pretrain_epochs": 1,
        },
        "latent_hypervolume": {
            "enabled": True,
            "steps": 2,
            "direction_samples": 8,
        },
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    class FakeEvaluator:
        evaluator_key = "fake-evaluator"
        cache_key_payload = {"fake": True}

        def evaluate(self, sequences):
            objective = [0.0, -2.0, 0.5]
            objectives = np.repeat([objective], len(sequences), axis=0)
            violations = np.zeros(len(sequences), dtype=float)
            records = tuple(
                {
                    "solrnn_in_domain": True,
                    "broad_mic_score": -float(objective[0]),
                    "hc50_um": 10.0 ** (-float(objective[1])),
                    "p_soluble": 1.0 - float(objective[2]),
                }
                for _ in sequences
            )
            return EvaluationBatch(
                tuple(sequences),
                objectives,
                violations,
                np.ones(len(sequences), dtype=bool),
                records,
            )

        def predict_property_records(self, sequences):
            return tuple(
                {
                    "broad_activity_score": 0.0,
                    "broad_mic_score": 0.0,
                    "hc50_um": 100.0,
                    "p_soluble": 0.5,
                }
                for _ in sequences
            )

        def close(self):
            return None

    pareto_sequence = "ACDEFGHIKLMNPQRSTVW"
    objectives = np.asarray([[0.0, -2.0, 0.5]], dtype=float)
    nsga_result = NSGA2Result(
        population=(pareto_sequence,),
        objectives=objectives,
        constraint_violation=np.zeros(1),
        records=({"solrnn_in_domain": True},),
        initial_population=(pareto_sequence,),
        initial_objectives=np.asarray([[1.0, 1.0, 1.0]], dtype=float),
        initial_constraint_violation=np.zeros(1),
        initial_records=({"solrnn_in_domain": True},),
        ranks=np.zeros(1, dtype=int),
        crowding_distance=np.zeros(1),
        pareto_sequences=(pareto_sequence,),
        pareto_objectives=objectives,
        pareto_records=({"solrnn_in_domain": True},),
        history=(),
        generations_completed=10,
        evaluation_count=1,
    )
    update_result = VAEUpdateResult(
        accepted=update_accepted,
        encoder_path=str(candidate_encoder),
        decoder_path=str(candidate_decoder),
        surrogate_path=str(tmp_path / "candidate/property_surrogate.keras"),
        surrogate_metadata_path=str(
            tmp_path / "candidate/property_surrogate_metadata.json"
        ),
        output_dir=str(tmp_path / "candidate"),
        metrics={},
        reasons=(
            ()
            if update_accepted
            else ("property_surrogate_validation_failed_before_vae_update",)
        ),
    )

    monkeypatch.setattr(pipeline, "set_global_determinism", lambda *args: None)
    monkeypatch.setattr(
        pipeline,
        "_construct_predictors",
        lambda *args: (None, None, None, None),
    )
    monkeypatch.setattr(pipeline, "CandidateEvaluator", lambda **kwargs: FakeEvaluator())
    surrogate_calls = []

    def fake_directional_generation(*args, **kwargs):
        surrogate_path = kwargs["property_surrogate_path"]
        surrogate_calls.append(surrogate_path)
        applied = surrogate_path is not None
        return VAEPopulationResult(
            sequences=(pareto_sequence,),
            latent_optimization={
                "enabled": True,
                "applied": applied,
                "skip_reason": None if applied else "no_active_validated_surrogate",
                "surrogate_path": (
                    None if surrogate_path is None else str(surrogate_path)
                ),
            },
            latent_history=(),
        )

    monkeypatch.setattr(
        pipeline,
        "generate_directional_vae_population",
        fake_directional_generation,
    )
    monkeypatch.setattr(
        pipeline,
        "generate_fixed_vae_samples",
        lambda *args, **kwargs: ["MONITOR_A", "MONITOR_B"],
    )
    monkeypatch.setattr(pipeline, "run_nsga2", lambda *args: nsga_result)
    monkeypatch.setattr(
        pipeline,
        "sample_uniref_replay",
        lambda *args, **kwargs: ["ACDEFG", "HIKLMN"],
    )
    monkeypatch.setattr(pipeline, "update_vae", lambda *args, **kwargs: update_result)

    summary = run_pipeline(config_path)

    cycle = summary["cycles"][0]
    assert cycle["vae_updated"] is update_accepted
    assert summary["cycles_completed"] == 2
    assert summary["stop_reason"] == "max_cycles_reached"
    assert summary["final_candidate_count"] == 1
    expected_decoder = candidate_decoder if update_accepted else old_decoder
    assert summary["final_decoder"] == str(expected_decoder)
    assert surrogate_calls[0] is None
    if update_accepted:
        assert surrogate_calls[1] == tmp_path / "candidate/property_surrogate.keras"
        assert summary["cycles"][1]["latent_hypervolume"]["applied"] is True
    else:
        assert surrogate_calls[1] is None
        assert summary["cycles"][1]["latent_hypervolume"]["applied"] is False
    assert (tmp_path / "generation/final_candidates.fasta").is_file()
    assert (tmp_path / "generation/final_candidates.csv").is_file()
    assert (tmp_path / "intermediate/resolved_config.json").is_file()
    assert (
        tmp_path
        / "intermediate/cycles/cycle_000/property_surrogate_training_data.npz"
    ).is_file()
    persisted = json.loads(
        (
            tmp_path
            / "intermediate/cycles/cycle_000/vae_update_result.json"
        ).read_text()
    )
    assert persisted["adopted_for_next_cycle"] is update_accepted
    assert persisted["accepted"] is update_accepted
    latent_metadata = json.loads(
        (
            tmp_path
            / "intermediate/cycles/cycle_000/latent_hypervolume.json"
        ).read_text()
    )
    assert latent_metadata["applied"] is False
    assert latent_metadata["skip_reason"] == (
        "initial_cycle_collects_surrogate_training_data"
    )
    final_cycle_update = json.loads(
        (
            tmp_path
            / "intermediate/cycles/cycle_001/vae_update_result.json"
        ).read_text()
    )
    assert final_cycle_update["skipped"] is True
    assert final_cycle_update["reasons"] == [
        "no_later_cycle_available_to_use_updated_vae"
    ]


def test_production_pipeline_rejects_non_ten_generation_config(tmp_path):
    config = {
        "pipeline": {
            "output_dir": "output",
            "prediction_cache": "output/cache.sqlite",
        },
        "vae": {},
        "nsga2": {"population_size": 4, "generations": 9},
        "constraints": {},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly 10"):
        run_pipeline(path)


def test_pipeline_rejects_obsolete_fixed_cycle_config(tmp_path):
    config = {
        "pipeline": {
            "outer_cycles": 3,
            "output_dir": "output",
            "prediction_cache": "output/cache.sqlite",
        }
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="outer_cycles is obsolete"):
        run_pipeline(path)
