from __future__ import annotations

import csv
from types import SimpleNamespace

import numpy as np
import pytest

import stch_amp.gen_iter as pipeline
from stch_amp.gen_iter import (
    VAEPopulationResult,
    _write_independent_audit,
    _write_scored_batch,
    generate_directional_vae_population,
    generate_fixed_vae_samples,
    generate_vae_population,
)
from stch_amp.generation.candidate_evaluator import EvaluationBatch
from stch_amp.generation.candidate_quality import CandidateQualityConfig
from stch_amp.predictors.property_model import RobustObjectiveConfig
from stch_amp.vae.decoder_utils import infer_decoder_lengths, sample_decoder
from stch_amp.vae.tchebycheff import (
    LatentGuidanceResult,
    TchebycheffConfig,
    TchebycheffStep,
)


def _save_toy_decoder(
    path,
    *,
    latent_dim: int = 4,
    max_length: int = 10,
    terminal_position: int = 6,
) -> None:
    from tensorflow import keras

    if not 0 <= terminal_position < max_length:
        raise ValueError("terminal_position must fit within max_length.")
    latent = keras.Input(shape=(latent_dim,))
    bias = np.zeros(max_length * 21, dtype=np.float32)
    bias.reshape(max_length, 21)[:, 0] = -20.0
    bias.reshape(max_length, 21)[terminal_position, 0] = 20.0
    values = keras.layers.Dense(
        max_length * 21,
        bias_initializer=keras.initializers.Constant(bias),
    )(latent)
    logits = keras.layers.Reshape((max_length, 21))(values)
    keras.Model(latent, logits).save(path)


def test_decoder_lengths_follow_first_terminal_prediction():
    logits = np.zeros((3, 5, 21), dtype=np.float32)
    logits[:, :, 0] = -1.0
    logits[0, 3, 0] = 1.0
    logits[2, 0, 0] = 1.0

    assert infer_decoder_lengths(logits).tolist() == [3, 5, 0]


def test_per_row_decoder_seeds_isolate_sampling_from_other_rows_lengths():
    logits = np.zeros((2, 5, 21), dtype=np.float32)

    class FakeDecoder:
        def predict(self, z, verbose=0):
            return logits

    latent = np.zeros((2, 4), dtype=np.float32)
    seeds = np.asarray([101, 202], dtype=np.uint32)
    first = sample_decoder(
        FakeDecoder(), latent, lengths=np.asarray([1, 4]), row_seeds=seeds,
    )
    second = sample_decoder(
        FakeDecoder(), latent, lengths=np.asarray([3, 4]), row_seeds=seeds,
    )
    assert first[1] == second[1]


def test_population_result_requires_aligned_finite_latents():
    with pytest.raises(ValueError, match="align"):
        VAEPopulationResult(
            sequences=("ACDEF",),
            latent_guidance={},
            latent_history=(),
            sampled_latents=np.zeros((2, 4), dtype=np.float32),
            latent_origin_ids=("z:0",),
            preference_indices=np.asarray([0], dtype=np.int32),
        )


@pytest.mark.parametrize("with_centres", [False, True])
def test_sampling_origins_match_actual_latent_mixture(monkeypatch, with_centres):
    class Encoder:
        input_shape = (None, 10)

        def predict(self, tokens, verbose=0):
            return np.full((len(tokens), 4), 20.0), np.zeros((len(tokens), 4)), None

    class Decoder:
        input_shape = (None, 4)
        output_shape = (None, 10, 21)

        def predict(self, latents, verbose=0):
            logits = np.zeros((len(latents), 10, 21))
            logits[:, :, 0] = -1.0
            return logits

    monkeypatch.setattr(
        pipeline, "sample_decoder",
        lambda *args, **kwargs: ("ACDEFGHIKL", "MNPQRSTVWY", "LKIGHFEDCA", "VRYTWPQNMS"),
    )
    kwargs = dict(
        property_predictor=None, guidance_config=TchebycheffConfig(enabled=False),
        loaded_encoder=Encoder(), loaded_decoder=Decoder(),
        latent_center_sequences=("ACDEFGHIKL",) if with_centres else (),
        latent_center_origin_ids=("cycle=25:candidate=0",) if with_centres else (),
        latent_dim=4, population_size=4, max_length=10, temperature=0.85,
        oversample_factor=1, local_fraction=0.5, local_scale=0.35, max_batches=1, seed=31,
    )
    first = pipeline._generate_vae_population_result("unused.keras", **kwargs)
    second = pipeline._generate_vae_population_result("unused.keras", **kwargs)
    local = np.asarray([origin.startswith("local:") for origin in first.latent_origin_ids])
    assert int(local.sum()) == (2 if with_centres else 0)
    assert first.latent_guidance["local_proposal_count"] == int(local.sum())
    assert first.latent_guidance["global_proposal_count"] == int((~local).sum())
    np.testing.assert_array_equal(first.sampled_latents, second.sampled_latents)
    assert np.all(first.sampled_latents[local] > 17.0)
    assert np.all(np.abs(first.sampled_latents[~local]) < 4.0)


def test_vae_population_generation_is_repeatable(tmp_path):
    path = tmp_path / "decoder.keras"
    _save_toy_decoder(path)

    first = generate_vae_population(
        path,
        latent_dim=4,
        population_size=4,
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
        max_length=8,
        temperature=1.0,
        oversample_factor=2,
        max_batches=2,
        seed=9,
    )

    assert len(first) >= 4
    assert all(len(sequence) == 6 for sequence in first)
    assert first == repeated


def test_fixed_sampling_retains_duplicates_and_is_repeatable(tmp_path):
    from tensorflow import keras

    latent = keras.Input(shape=(4,))
    bias = np.zeros(10 * 21, dtype=np.float32)
    bias.reshape(10, 21)[:, 1] = 100.0
    bias.reshape(10, 21)[:, 0] = -100.0
    bias.reshape(10, 21)[5:, 0] = 200.0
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
        max_length=10,
        temperature=1.0,
        seed=17,
    )
    repeated = generate_fixed_vae_samples(
        path,
        latent_dim=4,
        sample_count=8,
        max_length=10,
        temperature=1.0,
        seed=17,
    )

    assert first == repeated
    assert len(first) == 8
    assert len(set(first)) == 1


def test_generation_can_naturally_exceed_20_but_not_decoder_width(tmp_path):
    path = tmp_path / "decoder.keras"
    _save_toy_decoder(path, max_length=40, terminal_position=25)

    sequences = generate_fixed_vae_samples(
        path,
        latent_dim=4,
        sample_count=4,
        max_length=40,
        temperature=1.0,
        seed=19,
    )

    assert [len(sequence) for sequence in sequences] == [25] * 4


def test_directional_generation_optimizes_each_latent_batch(monkeypatch):
    optimization_calls: list[np.ndarray] = []
    decoding_calls: list[np.ndarray] = []
    sequence_index = 0

    class FakeDecoder:
        input_shape = (None, 4)
        output_shape = (None, 8, 21)

        def predict(self, latents, verbose=0):
            del verbose
            logits = np.zeros((len(latents), 8, 21), dtype=np.float32)
            logits[:, :, 0] = -10.0
            logits[:, 5, 0] = 10.0
            return logits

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
            steps=1, min_steps=1,
            guidance_input_mode="soft",
            show_progress=False,
        ),
        latent_dim=4,
        population_size=5,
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
    assert len(result.raw_sequences) == result.latent_guidance["decoded_count"]


def test_hard_generation_emits_retained_scored_sequences_without_resampling(monkeypatch):
    import stch_amp.gen_iter as pipeline
    from stch_amp.vae.tchebycheff import LatentGuidanceResult

    class Decoder:
        input_shape = (None, 2)
        output_shape = (None, 5, 21)

        def predict(self, latents, verbose=0):
            logits = np.zeros((len(latents), 5, 21), np.float32)
            logits[..., 0] = -10.
            logits[:, 3, 0] = 10.
            return logits

    expected = ('AAK', 'ACK', 'ADK', 'AEK')

    def optimize(decoder, predictor, latents, lengths, config, **kwargs):
        assert len(kwargs['row_seeds']) == len(latents)
        return LatentGuidanceResult(latents, True, None, (1., 1.), (.9, .9), 0., 0., (),
            initial_sequences=expected, scored_sequences=expected,
            scored_lengths=lengths.copy(), row_seeds=kwargs['row_seeds'].copy(),
            best_steps=np.ones(len(latents), np.int32))

    monkeypatch.setattr(pipeline, 'optimize_latents', optimize)
    monkeypatch.setattr(pipeline, 'sample_decoder', lambda *args, **kwargs: pytest.fail('Retained sequences must not be resampled'))
    result = pipeline._generate_vae_population_result('unused.keras', loaded_decoder=Decoder(),
        property_predictor=object(), guidance_config=TchebycheffConfig(steps=1, min_steps=1, show_progress=False),
        latent_dim=2, population_size=4, max_length=5, temperature=.85, oversample_factor=1, max_batches=1)
    assert result.sequences == expected and tuple(result.raw_sequences) == expected
    audit = result.latent_guidance['batches'][0]['sequence_audit']
    assert all(row['scored_sequence'] == row['output_sequence'] for row in audit)
    assert len({row['sample_id'] for row in audit}) == 4
    assert all(row['length'] == 3 and row['best_step'] == 1 for row in audit)


def test_scored_batch_writes_two_objectives_and_quality_flags(tmp_path):
    sequences = ("ACDEFG", "HIKLMN", "PQRSTV")
    batch = EvaluationBatch(
        sequences=sequences,
        objectives=np.asarray(
            [[-0.2, -2.2], [0.5, -1.0], [-0.1, -2.1]],
            dtype=np.float64,
        ),
        constraint_violation=np.zeros(3, dtype=np.float64),
        feasible=np.ones(3, dtype=bool),
        records=(
            {
                "sequence": sequences[0],
                "broad_log10_mic_uncertainty": 0.2,
                "robust_broad_log10_mic": -0.2,
                "robust_log10_hc50": 2.2,
                "mic_ood_penalty": 0.0,
                "hc50_ood_penalty": 0.0,
            },
            {
                "sequence": sequences[1],
                "broad_log10_mic_uncertainty": 0.2,
                "robust_broad_log10_mic": 0.5,
                "robust_log10_hc50": 1.0,
                "mic_ood_penalty": 0.0,
                "hc50_ood_penalty": 0.0,
            },
            {
                "sequence": sequences[2],
                "broad_log10_mic_uncertainty": 0.4,
                "robust_broad_log10_mic": -0.1,
                "robust_log10_hc50": 2.1,
                "mic_ood_penalty": 0.0,
                "hc50_ood_penalty": 0.0,
            },
        ),
    )
    path = tmp_path / "scored.csv"
    metrics = _write_scored_batch(
        path,
        batch,
        CandidateQualityConfig(
            max_robust_broad_log10_mic=0.0,
            max_broad_log10_mic_uncertainty=0.35,
        ),
    )

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    objective_columns = sorted(
        name for name in rows[0] if name.startswith("F") and name[1:].isdigit()
    )
    assert objective_columns == ["F1", "F2"]
    assert metrics["proposal_count"] == 3
    assert metrics["target_quality_count"] == 1
    assert rows[0]["mic_uncertainty_rule_met"] == "True"
    assert rows[0]["support_region_rule_met"] == "True"
    assert rows[2]["target_property_rule_met"] == "True"
    assert rows[2]["mic_uncertainty_rule_met"] == "False"
    assert rows[2]["target_quality_candidate"] == "False"


def test_scored_batch_marks_infeasible_unpredicted_sequence_as_low_quality(
    tmp_path,
):
    batch = EvaluationBatch(
        sequences=("AAAA",),
        objectives=np.asarray([[1000.5, 1000.5]], dtype=np.float64),
        constraint_violation=np.asarray([0.5], dtype=np.float64),
        feasible=np.asarray([False]),
        records=(
            {
                "sequence": "AAAA",
                "basic_feasible": False,
                "filter_reasons": ["net_charge_below_minimum"],
                "constraint_violation": 0.5,
                "F1": 1000.5,
                "F2": 1000.5,
            },
        ),
    )
    path = tmp_path / "infeasible.csv"

    metrics = _write_scored_batch(
        path,
        batch,
        CandidateQualityConfig(),
    )

    with path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert metrics["feasible_count"] == 0
    assert metrics["target_quality_count"] == 0
    assert row["target_property_rule_met"] == "False"
    assert row["mic_uncertainty_rule_met"] == "False"
    assert row["support_region_rule_met"] == "False"
    assert row["target_quality_candidate"] == "False"


def test_independent_audit_records_disagreement_without_changing_objectives(
    tmp_path,
):
    class FakeAuditPredictor:
        def predict(self, sequences):
            assert sequences == ("ACDEFG", "HIKLMN")
            return SimpleNamespace(
                broad_log10_mic_score=np.asarray([1.0, 1.5]),
                log10_hc50=np.asarray([2.2, 1.8]),
            )

    sequences = ("ACDEFG", "HIKLMN")
    objectives = np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype=np.float64)
    records = (
        {
            "broad_log10_mic_score": 1.0,
            "robust_broad_log10_mic": 1.1,
            "log10_hc50": 2.2,
            "robust_log10_hc50": 2.1,
        },
        {
            "broad_log10_mic_score": 1.0,
            "robust_broad_log10_mic": 1.1,
            "log10_hc50": 2.2,
            "robust_log10_hc50": 2.1,
        },
    )
    path = tmp_path / "candidate_audit.csv"

    summary = _write_independent_audit(
        path,
        sequences,
        objectives,
        records,
        FakeAuditPredictor(),
        RobustObjectiveConfig(
            mic_target_um=16.0,
            hc50_target_um=100.0,
        ),
    )

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert summary["candidate_count"] == 2
    assert summary["disagreement_count"] == 1
    assert rows[0]["F1"] == "0.1"
    assert rows[1]["audit_target_agreement"] == "False"

    compact_path = tmp_path / "all_candidates_audited.csv"
    passed_path = tmp_path / "final_candidates.csv"
    compact_summary = _write_independent_audit(
        compact_path,
        sequences,
        objectives,
        records,
        FakeAuditPredictor(),
        RobustObjectiveConfig(
            mic_target_um=16.0,
            hc50_target_um=100.0,
        ),
        final_candidates_path=passed_path,
    )

    with compact_path.open(newline="", encoding="utf-8") as handle:
        compact_rows = list(csv.DictReader(handle))
    with passed_path.open(newline="", encoding="utf-8") as handle:
        passed_rows = list(csv.DictReader(handle))
    assert compact_summary["both_models_target_pass_count"] == 1
    assert len(compact_rows[0]) == 23
    assert len(passed_rows) == 1
    assert passed_rows[0]["sequence"] == sequences[0]
    assert passed_rows[0]["both_models_targets_met"] == "True"
    assert passed_path.with_suffix(".fasta").is_file()
