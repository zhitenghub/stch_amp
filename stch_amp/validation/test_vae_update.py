from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stch_amp.generation.candidate_quality import (
    CandidateQualityConfig,
    candidate_quality_mask,
    mic_uncertainty_quality_mask,
    ood_quality_mask,
    property_quality_mask,
    summarize_proposal_quality,
)
from stch_amp.vae.seq_vae import build_sequence_vae
from stch_amp.vae.tchebycheff import TchebycheffConfig
from stch_amp.vae.vae_update import (
    VAEUpdateConfig,
    VAEUpdateTrainer,
    _build_update_step,
    _normalized_edit_distance,
    _prepare_candidate_pool,
    _shuffle_candidate_pool,
    _training_source_counts,
    sample_empirical_activity_sequences,
    sequence_set_metrics,
    update_vae,
)


def _reference_edit_distance(left: str, right: str) -> float:
    """Independent dynamic-programming reference for the optimized metric."""
    previous = list(range(len(left) + 1))
    for row, residue in enumerate(right, 1):
        current = [row]
        for column, other in enumerate(left, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (residue != other)))
        previous = current
    return previous[-1] / max(len(left), len(right), 1)


def test_empirical_activity_sampler_balances_species_and_similarity_groups():
    by_species = {
        "ec": (("AAAAAA", 0), ("CCCCCC", 1)),
        "pa": (("DDDDDD", 2), ("EEEEEE", 3)),
        "sa": (("FFFFFF", 4), ("GGGGGG", 5)),
    }
    species_by_sequence = {
        sequence: species_name
        for species_name, values in by_species.items()
        for sequence, _ in values
    }

    sampled = sample_empirical_activity_sequences(
        by_species,
        count=300,
        excluded_sequences=(),
        seed=11,
    )

    assert len(sampled) == 300
    assert len(set(sampled)) < len(sampled)
    assert {
        species_name: sum(species_by_sequence[sequence] == species_name for sequence in sampled)
        for species_name in by_species
    } == {"ec": 100, "pa": 100, "sa": 100}


def test_fast_edit_distance_matches_reference_and_diagnostic_metrics(monkeypatch):
    from stch_amp.vae import vae_update

    rng = np.random.default_rng(31)
    sequences = ["", "A", "AAAAA", "AAAAC", "ACDEFG", "ACDEFG"]
    sequences.extend("".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=length))
                     for length in range(1, 41))
    for left in sequences:
        for right in sequences:
            assert _normalized_edit_distance(left, right) == _reference_edit_distance(left, right)
    optimized = sequence_set_metrics(sequences, known_sequences=sequences[::3])
    monkeypatch.setattr(vae_update, "_normalized_edit_distance", _reference_edit_distance)
    assert sequence_set_metrics(sequences, known_sequences=sequences[::3]) == optimized


def test_broad_candidate_rule_accepts_one_strict_and_both_near():
    objectives = np.asarray(
        [
            [0.0, -2.0],
            [0.1, -2.1],
            [0.3, -2.1],
            [0.1, -1.6],
        ],
        dtype=float,
    )

    config = CandidateQualityConfig(max_robust_broad_log10_mic=0.0)
    assert property_quality_mask(objectives, config).tolist() == [
        True,
        True,
        False,
        False,
    ]


def test_mic_uncertainty_filters_candidates_without_becoming_an_objective():
    config = CandidateQualityConfig(max_broad_log10_mic_uncertainty=0.35)
    objectives = np.asarray(
        [[0.0, -2.0], [0.0, -2.0], [0.0, -2.0]],
        dtype=float,
    )
    records = (
        {
            "broad_log10_mic_uncertainty": 0.34,
            "robust_broad_log10_mic": 0.0,
            "robust_log10_hc50": 2.0,
            "mic_ood_penalty": 0.0,
            "hc50_ood_penalty": 0.0,
        },
        {
            "broad_log10_mic_uncertainty": 0.36,
            "robust_broad_log10_mic": 0.0,
            "robust_log10_hc50": 2.0,
            "mic_ood_penalty": 0.0,
            "hc50_ood_penalty": 0.0,
        },
        {
            "robust_broad_log10_mic": 0.0,
            "robust_log10_hc50": 2.0,
            "mic_ood_penalty": 0.0,
            "hc50_ood_penalty": 0.0,
        },
    )

    assert mic_uncertainty_quality_mask(records, config).tolist() == [
        True,
        False,
        False,
    ]
    assert candidate_quality_mask(objectives, records, config).tolist() == [
        True,
        False,
        False,
    ]


def test_ood_penalty_filters_extreme_candidate_predictions():
    config = CandidateQualityConfig(
        max_mic_ood_penalty=0.25,
        max_hc50_ood_penalty=0.25,
    )
    records = (
        {
            "broad_log10_mic_uncertainty": 0.1,
            "robust_broad_log10_mic": 0.0,
            "robust_log10_hc50": 2.0,
            "mic_ood_penalty": 0.20,
            "hc50_ood_penalty": 0.10,
        },
        {
            "broad_log10_mic_uncertainty": 0.1,
            "robust_broad_log10_mic": -5.0,
            "robust_log10_hc50": 5.0,
            "mic_ood_penalty": 100.0,
            "hc50_ood_penalty": 100.0,
        },
    )
    objectives = np.asarray([[0.2, 0.1], [100.0, 100.0]], dtype=float)

    assert ood_quality_mask(records, config).tolist() == [True, False]
    assert candidate_quality_mask(objectives, records, config).tolist() == [
        True,
        False,
    ]


@pytest.mark.parametrize("value", [-0.1, float("inf")])
def test_invalid_mic_uncertainty_threshold_is_rejected(value):
    with pytest.raises(ValueError, match="uncertainty"):
        CandidateQualityConfig(max_broad_log10_mic_uncertainty=value)


def test_proposal_summary_applies_feasibility_and_two_property_rule():
    objectives = np.asarray([[0.0, -2.0], [0.1, -2.1], [0.3, -2.1]])
    summary = summarize_proposal_quality(
        objectives,
        [True, False, True],
        CandidateQualityConfig(max_robust_broad_log10_mic=0.0),
    )

    assert summary == {
        "proposal_count": 3,
        "feasible_count": 2,
        "target_quality_count": 1,
        "target_quality_fraction": pytest.approx(1 / 3),
    }


def test_proposal_summary_skips_infeasible_records_without_predictions():
    objectives = np.asarray([[0.0, -2.0], [1000.5, 1000.5]])
    records = (
        {
            "broad_log10_mic_uncertainty": 0.1,
            "robust_broad_log10_mic": 0.0,
            "robust_log10_hc50": 2.0,
            "mic_ood_penalty": 0.0,
            "hc50_ood_penalty": 0.0,
        },
        {
            "basic_feasible": False,
            "constraint_violation": 0.5,
        },
    )

    summary = summarize_proposal_quality(
        objectives,
        [True, False],
        CandidateQualityConfig(),
        records=records,
    )

    assert summary["feasible_count"] == 1
    assert summary["target_quality_count"] == 1


def test_sequence_set_metrics_report_diversity_and_novelty():
    metrics = sequence_set_metrics(
        ["ACDEFG", "HIKLMN", "ACDEFG"],
        known_sequences=["ACDEFG"],
    )

    assert metrics["sequence_count"] == 3
    assert metrics["unique_count"] == 2
    assert metrics["unique_fraction"] == pytest.approx(2 / 3)
    assert 0.0 <= metrics["median_novelty_from_reference"] <= 1.0


def test_candidate_preferences_are_required_and_checked_before_int32_cast():
    with pytest.raises(ValueError, match="required"):
        _prepare_candidate_pool(
            ["ACDEFG"],
            None,
            max_length=8,
            preference_count=5,
            source_name="Current candidate",
        )
    with pytest.raises(ValueError, match="outside"):
        _prepare_candidate_pool(
            ["ACDEFG"],
            np.asarray([2**32], dtype=np.int64),
            max_length=8,
            preference_count=5,
            source_name="Current candidate",
        )


def test_candidate_pool_excludes_sequences_above_feedback_limit():
    sequences, preferences = _prepare_candidate_pool(
        ["A" * 20, "C" * 21],
        np.asarray([0, 1], dtype=np.int32),
        max_length=20,
        preference_count=5,
        source_name="Current candidate",
    )

    assert sequences == ["A" * 20]
    assert preferences.tolist() == [0]


@pytest.mark.parametrize("fraction", [-0.1, 1.0, float("inf"), float("nan")])
def test_vae_update_config_rejects_invalid_source_fractions(fraction):
    with pytest.raises(ValueError, match="historical_candidate_fraction"):
        VAEUpdateConfig(historical_candidate_fraction=fraction)


@pytest.mark.parametrize(
    "fraction",
    [0.0, -0.1, 1.1, float("inf"), float("nan")],
)
def test_vae_update_config_rejects_invalid_feedback_cluster_cap(fraction):
    with pytest.raises(ValueError, match="feedback_cluster_cap_fraction"):
        VAEUpdateConfig(feedback_cluster_cap_fraction=fraction)


@pytest.mark.parametrize("steps", [0, -1, True, 1.5, None])
def test_vae_update_rejects_invalid_gradient_accumulation(steps):
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        VAEUpdateConfig(gradient_accumulation_steps=steps)


@pytest.mark.parametrize("replica_count", [1, 4])
@pytest.mark.parametrize("optimizer_name", ["SGD", "Adam"])
@pytest.mark.parametrize("guided_mode", ["all", "mixed", "none"])
def test_accumulated_update_matches_full_batch_and_flushes_tail(
    replica_count, optimizer_name, guided_mode, four_gpu_strategy,
):
    tf = pytest.importorskip("tensorflow")
    from stch_amp.sequence.fasta_utils import encode_sequences

    if replica_count == 4 and four_gpu_strategy is None:
        pytest.skip("Requires four visible GPUs.")
    strategy = four_gpu_strategy if replica_count == 4 else tf.distribute.get_strategy()
    tf.keras.utils.set_random_seed(43)
    # Compare accumulation in FP32 without shape-dependent TF32 rounding.
    tf.config.experimental.enable_tensor_float_32_execution(False)

    class Predictor:
        def guidance_objectives(self, probabilities, lengths):
            token_scores = tf.reduce_sum(
                probabilities * tf.linspace(-1.0, 1.0, 21), axis=-1,
            )
            mask = tf.sequence_mask(lengths, tf.shape(probabilities)[1], dtype=tf.float32)
            scores = tf.reduce_sum(token_scores * mask, axis=1) / tf.cast(lengths, tf.float32)
            return tf.stack([tf.nn.softplus(scores), tf.square(scores - 0.3)], axis=1)

    with strategy.scope():
        _, encoder, decoder = build_sequence_vae(
            max_length=8, latent_dim=2, model_dim=8, num_heads=2,
            feed_forward_dim=12, num_encoder_blocks=1, num_decoder_blocks=1,
            dropout=0.0,
        )
        initial_encoder = encoder.get_weights()
        initial_decoder = decoder.get_weights()
        predictors = tuple(Predictor() for _ in range(replica_count))
        cycle_seed = tf.Variable(23, dtype=tf.int64, trainable=False)

    tokens = encode_sequences([
        "ACD", "ACEF", "KLMNP", "QRSTVW", "WYAC", "DEFGH",
        "IKLMNPQ", "RST", "VWYACD", "EFGHIKL",
    ], 8)
    guided = np.ones(10, dtype=bool)
    if guided_mode == "mixed":
        guided[[0, 3, 4, 8]] = False
    elif guided_mode == "none":
        guided[:] = False
    preferences = np.arange(10, dtype=np.int32) % 5
    preferences[~guided] = -1
    runs = []
    for accumulation_steps in (1, 4):
        with strategy.scope():
            encoder.set_weights(initial_encoder)
            decoder.set_weights(initial_decoder)
            learning_rate = 3e-5 if optimizer_name == "Adam" else 0.05
            optimizer = getattr(tf.keras.optimizers, optimizer_name)(learning_rate=learning_rate)
            optimizer.build([*encoder.trainable_weights, *decoder.trainable_weights])
            step = _build_update_step(
                encoder, decoder, optimizer, strategy, predictors,
                VAEUpdateConfig(
                    max_length=8, feedback_max_length=8, batch_size=10,
                    gradient_accumulation_steps=accumulation_steps,
                    gradient_clip_norm=0.03,
                ),
                TchebycheffConfig(augmentation_weight=0.05), cycle_seed,
            )
        metrics = []
        # Uneven microbatches, followed by a tail with empty replicas on four GPUs.
        for rows in (10, 2):
            inputs = []
            for shard in np.array_split(np.arange(rows), replica_count):
                selected = shard if len(shard) else np.asarray([0])
                inputs.append((
                    tf.constant(tokens[selected]),
                    tf.constant(guided[selected] if len(shard) else [False]),
                    tf.constant(preferences[selected]),
                    tf.constant(float(len(shard))),
                ))
            result = step(
                tuple(inputs), tf.constant(float(rows)),
                tf.constant(float(np.sum(guided[:rows]))),
            )
            metrics.append([
                strategy.reduce(tf.distribute.ReduceOp.SUM, value, axis=None).numpy()
                for value in result
            ])
        assert int(optimizer.iterations.numpy()) == 2
        assert step.experimental_get_tracing_count() == 1
        runs.append((
            metrics,
            [weight.numpy().copy() for weight in (*encoder.trainable_weights, *decoder.trainable_weights)],
            [variable.numpy().copy() for variable in optimizer.variables],
        ))
    np.testing.assert_allclose(runs[1][0], runs[0][0], atol=2e-6, rtol=2e-5)
    for expected, actual in zip(runs[0][1], runs[1][1]):
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
    # Adam moments expose gradient magnitude errors even when its normalized
    # parameter update has nearly the same sign and size.
    for expected, actual in zip(runs[0][2], runs[1][2]):
        np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=2e-4)


@pytest.mark.parametrize("gradient_accumulation_steps", [1, 4])
@pytest.mark.parametrize("replica_count", [1, 4])
def test_vae_update_uses_generated_feedback_and_reuses_training_graph(
    tmp_path, replica_count, gradient_accumulation_steps, four_gpu_strategy, monkeypatch,
):
    tf = pytest.importorskip("tensorflow")

    devices = tf.config.list_logical_devices("GPU")
    if replica_count == 4 and len(devices) < 4:
        pytest.skip("Requires four visible GPUs.")
    strategy = (
        four_gpu_strategy
        if replica_count == 4 else tf.distribute.get_strategy()
    )

    class FakePredictor:
        max_length = 8

        def guidance_objectives(self, probabilities, lengths):
            del lengths
            tf.debugging.assert_equal(probabilities, tf.round(probabilities))
            tf.debugging.assert_equal(tf.reduce_sum(probabilities, axis=-1), 1.)
            tf.debugging.assert_equal(probabilities[:, :, 0], 0.)
            residue_score = tf.reduce_mean(probabilities[:, :, 1], axis=1)
            return tf.stack([-residue_score, -residue_score], axis=1)

    _, encoder, decoder = build_sequence_vae(
        max_length=8,
        latent_dim=2,
        model_dim=8,
        num_heads=2,
        feed_forward_dim=12,
        num_encoder_blocks=1,
        num_decoder_blocks=1,
        dropout=0.1,
    )
    encoder_path = tmp_path / "encoder.keras"
    decoder_path = tmp_path / "decoder.keras"
    encoder.save(encoder_path)
    decoder.save(decoder_path)
    output_dir = tmp_path / "candidate"
    predictors = [FakePredictor() for _ in range(replica_count)]
    trainer = VAEUpdateTrainer()

    def run_update(trainer, name, seed=23):
        return update_vae(
            encoder_path,
            decoder_path,
            ["RRKLLA", "KWLFAA"],
            predictors[0],
            output_dir / name,
            strategy=strategy,
            property_predictors=predictors,
            trainer=trainer,
            current_preference_indices=np.asarray([0, 4]),
            historical_sequences=["ILKAFR", "TIKLAR"],
            historical_preference_indices=np.asarray([1, 2]),
            generated_validation_sequences=["ACDEFG"],
            config=VAEUpdateConfig(
                seed=seed,
                max_length=8,
                feedback_max_length=8,
                epochs=1,
                batch_size=4,
                gradient_accumulation_steps=gradient_accumulation_steps,
                fixed_feedback_count=4,
                validation_fraction=0.20,
                diagnostic_samples=4,
                min_kl_per_dimension=0.0,
                show_progress=False,
            ),
            guidance_config=TchebycheffConfig(
                steps=1, min_steps=1,
                show_progress=False,
            ),
        )

    result = run_update(trainer, "first")
    compiled_step = trainer.step
    first_weights = [value.numpy().copy() for value in trainer.encoder.trainable_weights]

    def forbid_global_seed_reset(*args, **kwargs):
        raise AssertionError("Reused trainer must not clear TensorFlow's execution cache.")

    with monkeypatch.context() as patch:
        patch.setattr(tf.random, "set_seed", forbid_global_seed_reset)
        second = run_update(trainer, "reused", seed=24)
    assert int(trainer.cycle_seed.numpy()) == 24
    assert any(not np.array_equal(before, after.numpy()) for before, after in zip(
        first_weights, trainer.encoder.trainable_weights,
    ))
    assert trainer.step is compiled_step
    assert second.metrics["training_graph_reused"] is True
    assert second.metrics["training_function_trace_count"] == 1
    reused_weights = [value.numpy().copy() for value in (
        *trainer.encoder.trainable_weights, *trainer.decoder.trainable_weights,
    )]
    assert int(trainer.optimizer.iterations.numpy()) == second.metrics["training_step_count"]
    fresh_trainer = VAEUpdateTrainer()
    fresh = run_update(fresh_trainer, "fresh", seed=24)
    for actual, expected in zip(reused_weights, (
        *fresh_trainer.encoder.trainable_weights, *fresh_trainer.decoder.trainable_weights,
    )):
        np.testing.assert_allclose(actual, expected.numpy(), atol=2e-6, rtol=2e-5)
    assert fresh.metrics["training_graph_reused"] is False
    assert result.metrics["training_function_trace_count"] == 1

    assert result.metrics["training_replicas"] == replica_count
    assert result.metrics["gradient_accumulation_steps"] == gradient_accumulation_steps
    timings = result.metrics["timing_seconds"]
    assert all(np.isfinite(value) and value >= 0 for value in timings.values())
    assert result.metrics["training_step_count"] > 0
    assert result.metrics["training_function_trace_count"] >= 1
    assert timings["first_training_step"] <= timings["training_total"]
    assert timings["remaining_training_steps_total"] <= timings["training_total"]
    assert result.accepted
    assert Path(result.encoder_path).is_file()
    assert Path(result.decoder_path).is_file()
    assert result.metrics["epochs_completed"] == 1
    assert result.metrics["training_history"][0]["property"] > 0.0
    import json
    metadata = json.loads((Path(result.output_dir) / "update_metadata.json").read_text())
    assert metadata["property_input_mode"] == "hard_straight_through"
    assert result.metrics["current_candidate_training_examples"] == 2
    assert result.metrics["historical_candidate_training_examples"] == 2
    assert result.metrics["historical_candidate_target_examples"] == 2
    assert (
        result.metrics[
            "historical_candidate_shortfall_reassigned_to_current"
        ]
        == 0
    )
    assert result.metrics["short_peptide_replay_training_examples"] == 0
    assert result.metrics["unique_current_candidates_used"] == 2
    assert result.metrics["unique_historical_candidates_used"] == 2
    assert result.metrics["current_candidate_training_fraction"] == pytest.approx(0.5)
    assert result.metrics["historical_candidate_training_fraction"] == pytest.approx(
        0.5
    )
    assert result.metrics["short_peptide_replay_training_fraction"] == pytest.approx(
        0.0
    )
    assert result.metrics["guided_training_fraction"] == pytest.approx(1.0)
    current_by_preference = result.metrics[
        "current_candidate_training_examples_by_preference"
    ]
    historical_by_preference = result.metrics[
        "historical_candidate_training_examples_by_preference"
    ]
    assert sum(current_by_preference) == 2
    assert current_by_preference[1:4] == [0, 0, 0]
    assert current_by_preference[0] == current_by_preference[4] == 1
    assert sum(historical_by_preference) == 2
    assert historical_by_preference[0] == 0
    assert historical_by_preference[4] == 0
    assert result.metrics["history_fallback_applied"] is False


def test_vae_update_defaults_disable_feedback_length_quotas():
    assert not hasattr(VAEUpdateConfig(), "feedback_length_bands")
    assert VAEUpdateConfig.from_config({"feedback_length_bands": [], "feedback_rank_by_stch": True}) == VAEUpdateConfig()
    for retired in ({"feedback_length_bands": [[1, 8, 1.0]]}, {"feedback_rank_by_stch": False}):
        with pytest.raises(ValueError, match="Only STCH feedback"):
            VAEUpdateConfig.from_config(retired)


def test_generated_feedback_snapshots_keep_their_effective_settings():
    from stch_amp.config_io import validate_feedback_config
    # Cover historical generated-feedback fields without requiring local artifacts.
    import json
    config = json.loads((Path(__file__).parents[1] / "configs/iterative_generation.json").read_text())
    old = {**config["vae_update"], "generated_feedback_only": True,
           "current_candidate_fraction": 0.5, "no_history_current_candidate_fraction": 0.5,
           "min_training_size": 2000, "empirical_replay_fraction": 0.0}
    assert VAEUpdateConfig.from_config(old) == VAEUpdateConfig(**config["vae_update"])
    validate_feedback_config(config["generation"], old)
    for retired in ({"generated_feedback_only": False}, {"empirical_replay_fraction": 0.1}):
        with pytest.raises(ValueError, match="Only generated-feedback"):
            VAEUpdateConfig.from_config({**old, **retired})
    with pytest.raises(TypeError):
        VAEUpdateConfig.from_config({**old, "unknown_option": 1})


@pytest.mark.parametrize("mode", ["generated_history", "generated_bootstrap"])
def test_fixed_feedback_uses_exact_training_sources(tmp_path, mode):
    tf = pytest.importorskip("tensorflow")

    class FakePredictor:
        max_length = 8

        def guidance_objectives(self, probabilities, lengths):
            del lengths
            residue_score = tf.reduce_mean(probabilities[:, :, 1], axis=1)
            return tf.stack([-residue_score, -residue_score], axis=1)

    _, encoder, decoder = build_sequence_vae(
        max_length=8,
        latent_dim=2,
        model_dim=8,
        num_heads=2,
        feed_forward_dim=12,
        num_encoder_blocks=1,
        num_decoder_blocks=1,
        dropout=0.0,
    )
    encoder_path = tmp_path / "encoder.keras"
    decoder_path = tmp_path / "decoder.keras"
    encoder.save(encoder_path)
    decoder.save(decoder_path)
    output_dir = tmp_path / "candidate"
    current = ["RRKLLA", "KWLFAA"]
    history = ["ILKAFR", "TIKLAR"]
    if mode == "generated_bootstrap":
        current.extend(history)
        history = []
    result = update_vae(
        encoder_path,
        decoder_path,
        current,
        FakePredictor(),
        output_dir,
        current_preference_indices=np.arange(len(current), dtype=np.int32),
        historical_sequences=history,
        historical_preference_indices=np.arange(len(history), dtype=np.int32),
        generated_validation_sequences=["ACDEFG"],
        config=VAEUpdateConfig(
            fixed_feedback_count=4,
            historical_candidate_fraction=0.5,
            max_length=8,
            feedback_max_length=8,
            epochs=1,
            batch_size=4,
            validation_fraction=0.20,
            diagnostic_samples=4,
            min_kl_per_dimension=0.0,
            show_progress=False,
        ),
        guidance_config=TchebycheffConfig(
            steps=1, min_steps=1,
            show_progress=False,
        ),
    )

    assert result.metrics["training_examples"] == 4
    assert result.metrics["current_candidate_training_examples"] == len(current)
    assert result.metrics["unique_current_candidates_used"] == len(current)
    assert result.metrics["historical_candidate_training_examples"] == len(history)
    assert result.metrics["short_peptide_replay_training_examples"] == 0
    assert result.metrics["unique_replay_sequences_used"] == 0
    assert result.metrics["validation_examples"] == 1
    assert set(result.metrics["training_sequences"]) == set(current + history)
    assert result.metrics["validation_sequences"] == ["ACDEFG"]
    assert result.metrics["guided_training_fraction"] == 1.0


@pytest.mark.parametrize("current,history", [(2000, 0), (1750, 250), (1000, 1000)])
def test_generated_only_training_counts_keep_2000_and_zero_uniref(current, history):
    config = VAEUpdateConfig(
        fixed_feedback_count=2000, historical_candidate_fraction=0.5,
    )
    counts = _training_source_counts(current, history, config)
    assert (counts.total, counts.current, counts.historical, counts.replay) == (2000, current, history, 0)
    assert counts.historical_target == 1000
    with pytest.raises(ValueError, match="exactly 2000"):
        _training_source_counts(current - 1, history, config)


@pytest.mark.parametrize("validation", [["RRKLLA"], [], ["AX"]])
def test_generated_only_rejects_invalid_or_overlapping_validation(tmp_path, validation):
    with pytest.raises(ValueError, match="Generated"):
        update_vae(
            tmp_path / "absent_encoder.keras", tmp_path / "absent_decoder.keras",
            ["RRKLLA"], object(), tmp_path / "output",
            current_preference_indices=[0], historical_sequences=["ILKAFR"],
            historical_preference_indices=[1], generated_validation_sequences=validation,
            config=VAEUpdateConfig(fixed_feedback_count=2,
                                   historical_candidate_fraction=0.5),
        )


def test_feedback_shuffle_keeps_every_sequence_and_preference_once():
    sequences = ["ACDEFG", "HIKLMN", "PQRSTV", "WYACDE"]
    preferences = np.asarray([0, 1, 2, 3], dtype=np.int32)
    first = _shuffle_candidate_pool(sequences, preferences, np.random.default_rng(23))
    second = _shuffle_candidate_pool(sequences, preferences, np.random.default_rng(23))
    assert first[0] == second[0]
    np.testing.assert_array_equal(first[1], second[1])
    assert set(zip(*first)) == set(zip(sequences, preferences))
    empty, labels = _shuffle_candidate_pool([], np.asarray([], dtype=np.int32), np.random.default_rng(23))
    assert empty == [] and labels.shape == (0,)


def test_accumulated_vae_update_bounds_prott5_bridge_batches():
    tf = pytest.importorskip("tensorflow")
    from stch_amp.predictors.prott5 import tensorflow_embeddings
    from stch_amp.sequence.fasta_utils import encode_sequences

    class Client:
        def __init__(self):
            self.forward_sizes = []
            self.backward_sizes = []

        def embeddings(self, probabilities, lengths):
            del lengths
            values = np.asarray(probabilities, np.float32)
            self.forward_sizes.append(len(values))
            return np.repeat(values[..., 1:2], 1024, axis=-1)

        def vjp(self, probabilities, lengths, upstream):
            del lengths
            values = np.asarray(probabilities, np.float32)
            result = np.zeros_like(values)
            result[..., 1] = np.asarray(upstream, np.float32).sum(axis=-1)
            assert np.isfinite(result).all() and np.any(result != 0)
            self.backward_sizes.append(len(values))
            return result

    client = Client()

    class Predictor:
        def guidance_objectives(self, probabilities, lengths):
            embeddings = tensorflow_embeddings(client, probabilities, lengths)
            score = tf.reduce_mean(embeddings, axis=(1, 2))
            return tf.stack([score, -score], axis=1)

    _, encoder, decoder = build_sequence_vae(
        max_length=40, latent_dim=2, model_dim=8, num_heads=2,
        feed_forward_dim=12, num_encoder_blocks=1, num_decoder_blocks=1,
        dropout=0.0,
    )
    optimizer = tf.keras.optimizers.Adam(3e-5)
    optimizer.build([*encoder.trainable_weights, *decoder.trainable_weights])
    step = _build_update_step(
        encoder, decoder, optimizer, tf.distribute.get_strategy(), (Predictor(),),
        VAEUpdateConfig(batch_size=8, gradient_accumulation_steps=4),
        TchebycheffConfig(), tf.Variable(23, dtype=tf.int64, trainable=False),
    )
    result = step(((
        tf.constant(encode_sequences(["ACDEFGHIK"] * 8, 40)),
        tf.ones(8, tf.bool), tf.range(8) % 5, tf.constant(8.0),
    ),), tf.constant(8.0), tf.constant(8.0))
    assert all(np.isfinite(value.numpy()) for value in result)
    assert int(optimizer.iterations.numpy()) == 1
    assert client.forward_sizes == [2] * 4
    assert client.backward_sizes == [2] * 4
