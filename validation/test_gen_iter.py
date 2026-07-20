from __future__ import annotations

import csv
import json

import numpy as np
import pytest

import amp_iterative_gen.gen_iter as pipeline
from amp_iterative_gen.gen_iter import (
    _write_scored_batch,
    generate_fixed_vae_samples,
    generate_paired_vae_samples,
    generate_vae_population,
    run_pipeline,
)
from amp_iterative_gen.nsga2.candidate_evaluator import EvaluationBatch
from amp_iterative_gen.nsga2.nsga2_search import NSGA2Result
from amp_iterative_gen.vae.seq_vae import build_sequence_vae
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


def test_paired_sampling_shares_randomness_and_retains_duplicates(tmp_path):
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

    reference, candidate = generate_paired_vae_samples(
        path,
        path,
        latent_dim=4,
        sample_count=8,
        min_length=5,
        max_length=5,
        temperature=1.0,
        seed=17,
    )

    assert reference == candidate
    assert len(reference) == 8
    assert len(set(reference)) == 1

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


@pytest.mark.parametrize("candidate_improves", [False, True])
def test_pipeline_promotes_only_after_property_gate(
    tmp_path,
    monkeypatch,
    candidate_improves,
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
        "model_comparison": {"sample_count": 2},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    class FakeEvaluator:
        evaluator_key = "fake-evaluator"
        cache_key_payload = {"fake": True}

        def evaluate(self, sequences):
            if sequences[0].startswith("NEW") and candidate_improves:
                objective = [-1.0, -3.0, 0.1]
            else:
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
        accepted=True,
        encoder_path=str(candidate_encoder),
        decoder_path=str(candidate_decoder),
        surrogate_path=str(tmp_path / "candidate/property_surrogate.keras"),
        surrogate_metadata_path=str(
            tmp_path / "candidate/property_surrogate_metadata.json"
        ),
        output_dir=str(tmp_path / "candidate"),
        metrics={},
    )

    monkeypatch.setattr(pipeline, "set_global_determinism", lambda *args: None)
    monkeypatch.setattr(
        pipeline,
        "_construct_predictors",
        lambda *args: (None, None, None, None),
    )
    monkeypatch.setattr(pipeline, "CandidateEvaluator", lambda **kwargs: FakeEvaluator())
    monkeypatch.setattr(
        pipeline,
        "generate_vae_population",
        lambda *args, **kwargs: [pareto_sequence],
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
    monkeypatch.setattr(
        pipeline,
        "generate_paired_vae_samples",
        lambda *args, **kwargs: (["OLD_A", "OLD_B"], ["NEW_A", "NEW_B"]),
    )

    summary = run_pipeline(config_path)

    cycle = summary["cycles"][0]
    assert cycle["vae_promoted"] is candidate_improves
    assert summary["cycles_completed"] == 2
    assert summary["stop_reason"] == "max_cycles_reached"
    assert summary["final_candidate_count"] == 1
    expected_decoder = candidate_decoder if candidate_improves else old_decoder
    assert summary["final_decoder"] == str(expected_decoder)
    assert (tmp_path / "generation/final_candidates.fasta").is_file()
    assert (tmp_path / "generation/final_candidates.csv").is_file()
    assert (tmp_path / "intermediate/resolved_config.json").is_file()
    persisted = json.loads(
        (
            tmp_path
            / "intermediate/cycles/cycle_000/vae_update_result.json"
        ).read_text()
    )
    assert persisted["candidate_checks_passed"] is True
    assert persisted["accepted"] is candidate_improves
    final_cycle_update = json.loads(
        (
            tmp_path
            / "intermediate/cycles/cycle_001/vae_update_result.json"
        ).read_text()
    )
    assert final_cycle_update["skipped"] is True
    assert final_cycle_update["reasons"] == [
        "no_later_cycle_available_to_evaluate_updated_vae"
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
