from __future__ import annotations

import csv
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
    EmpiricalActivityReplay,
    VAEUpdateConfig,
    VAEUpdateTrainer,
    _normalized_edit_distance,
    _prepare_candidate_pool,
    _sample_candidate_pool,
    _training_source_counts,
    load_empirical_activity_replay,
    sample_empirical_activity_sequences,
    sample_replay_sequences,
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


def test_empirical_activity_replay_uses_training_rows_and_isolates_similarity_groups(tmp_path):
    manifest = tmp_path / "mic_split_manifest.csv"
    sequences = ("ACDEFG", "HIKLMN", "PQRSTV", "WYACDE", "FGHIKL", "MNPQRS")
    species = (
        "Escherichia coli",
        "Pseudomonas aeruginosa",
        "Staphylococcus aureus",
    )
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("Sequence", "Species", "MIC_uM", "Split"),
        )
        writer.writeheader()
        for species_name in species:
            for sequence in sequences:
                writer.writerow({
                    "Sequence": sequence,
                    "Species": species_name,
                    "MIC_uM": 5,
                    "Split": "train",
                })
        writer.writerow({
            "Sequence": sequences[0],
            "Species": species[0],
            "MIC_uM": 5,
            "Split": "test",
        })
        writer.writerow({
            "Sequence": "TVWYAC",
            "Species": species[0],
            "MIC_uM": 11,
            "Split": "train",
        })

    pool = load_empirical_activity_replay(
        manifest,
        species=species,
        mic_max_um=10,
        max_length=40,
        validation_fraction=0.2,
        kmer_size=3,
        jaccard_threshold=1.0,
        seed=31,
    )

    assert sequences[0] not in {
        sequence
        for values in pool.training_by_species.values()
        for sequence, _ in values
    }
    assert all(
        sequence not in pool.validation_sequences
        for values in pool.training_by_species.values()
        for sequence, _ in values
    )
    assert all(
        pool.metrics["species"][species_name]["training_unique_sequences"] > 0
        for species_name in species
    )
    assert pool.metrics["excluded_active_sequences_overlapping_nontraining_splits"] == 1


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


def test_replay_sampling_is_repeatable(tmp_path):
    path = tmp_path / "short_peptides.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sequence"])
        writer.writeheader()
        for sequence in ("ACDEFG", "HIKLMN", "PQRSTV", "WYACDE"):
            writer.writerow({"sequence": sequence})

    first = sample_replay_sequences(path, 3, max_length=8, seed=7)
    repeated = sample_replay_sequences(path, 3, max_length=8, seed=7)

    assert first == repeated
    assert len(first) == 3


def test_training_source_counts_use_history_and_replay():
    config = VAEUpdateConfig(min_training_size=10)

    with_history = _training_source_counts(2, 10, config)
    without_history = _training_source_counts(2, 0, config)

    assert (with_history.current, with_history.historical, with_history.replay) == (
        2,
        2,
        6,
    )
    assert with_history.history_fallback_applied is False
    assert (
        without_history.current,
        without_history.historical,
        without_history.replay,
    ) == (5, 0, 5)
    assert without_history.history_fallback_applied is True


def test_source_counts_keep_at_least_one_history_example():
    config = VAEUpdateConfig(min_training_size=1)

    counts = _training_source_counts(1, 1, config)

    assert counts.historical >= 1
    assert counts.replay >= 1
    assert counts.history_fallback_applied is False


def test_history_shortfall_is_reassigned_to_current_candidates():
    counts = _training_source_counts(
        2,
        1,
        VAEUpdateConfig(min_training_size=10),
    )

    assert (
        counts.current,
        counts.historical_target,
        counts.historical,
        counts.replay,
    ) == (3, 2, 1, 6)


@pytest.mark.parametrize(
    ("minimum_size", "expected"),
    [
        (7, (1, 1, 5)),
        (11, (2, 2, 7)),
        (1024, (256, 256, 512)),
    ],
)
def test_source_count_rounding_preserves_total(minimum_size, expected):
    counts = _training_source_counts(
        1,
        10_000,
        VAEUpdateConfig(min_training_size=minimum_size),
    )

    assert (counts.current, counts.historical, counts.replay) == expected
    assert sum(expected) == counts.total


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


def test_current_sampling_keeps_every_unique_candidate():
    sequences = [f"sequence_{index}" for index in range(100)]
    preferences = np.asarray([0] * 99 + [1], dtype=np.int32)

    sampled, sampled_preferences = _sample_candidate_pool(
        sequences,
        preferences,
        100,
        np.random.default_rng(7),
        include_all=True,
    )

    assert len(set(sampled)) == 100
    assert np.bincount(sampled_preferences, minlength=2).tolist() == [99, 1]


def test_historical_sampling_does_not_repeat_candidates():
    sequences = [f"sequence_{index}" for index in range(100)]
    preferences = np.asarray([0] * 99 + [1], dtype=np.int32)

    sampled, sampled_preferences = _sample_candidate_pool(
        sequences,
        preferences,
        50,
        np.random.default_rng(7),
    )

    assert len(sampled) == len(set(sampled)) == 50
    assert np.bincount(sampled_preferences, minlength=2).tolist() == [49, 1]


def test_historical_sampling_keeps_diverse_prefix_per_preference():
    sequences = [
        "p0_diverse_0",
        "p0_diverse_1",
        "p0_later_2",
        "p1_diverse_0",
        "p1_diverse_1",
        "p1_later_2",
    ]
    preferences = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int32)

    sampled, sampled_preferences = _sample_candidate_pool(
        sequences,
        preferences,
        4,
        np.random.default_rng(7),
    )

    assert set(sampled) == {
        "p0_diverse_0",
        "p0_diverse_1",
        "p1_diverse_0",
        "p1_diverse_1",
    }
    assert np.bincount(sampled_preferences, minlength=2).tolist() == [2, 2]


@pytest.mark.parametrize(
    "overrides",
    [
        {"current_candidate_fraction": 0.0},
        {"historical_candidate_fraction": -0.1},
        {
            "current_candidate_fraction": 0.8,
            "historical_candidate_fraction": 0.2,
        },
        {"no_history_current_candidate_fraction": 1.0},
    ],
)
def test_vae_update_config_rejects_invalid_source_fractions(overrides):
    with pytest.raises(ValueError):
        VAEUpdateConfig(**overrides)


@pytest.mark.parametrize(
    "fraction",
    [0.0, -0.1, 1.1, float("inf"), float("nan")],
)
def test_vae_update_config_rejects_invalid_feedback_cluster_cap(fraction):
    with pytest.raises(ValueError, match="feedback_cluster_cap_fraction"):
        VAEUpdateConfig(feedback_cluster_cap_fraction=fraction)


@pytest.mark.parametrize(
    "length_bands",
    [
        ((11, 20, 0.7), (21, 40, 0.2)),
        ((11, 20, 0.5), (20, 40, 0.5)),
        ((11, 41, 1.0),),
    ],
)
def test_vae_update_config_rejects_invalid_feedback_length_bands(length_bands):
    with pytest.raises((TypeError, ValueError)):
        VAEUpdateConfig(feedback_length_bands=length_bands)


@pytest.mark.parametrize("replica_count", [1, 4])
def test_vae_update_uses_current_history_and_replay(
    tmp_path, replica_count, four_gpu_strategy, monkeypatch,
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
    replay = [
        "ACDEFG",
        "HIKLMN",
        "PQRSTV",
        "WYACDE",
        "FGHIKL",
        "MNPQRS",
        "TVWYAC",
        "DEFGHI",
    ]
    output_dir = tmp_path / "candidate"
    predictors = [FakePredictor() for _ in range(replica_count)]
    trainer = VAEUpdateTrainer()

    def run_update(trainer, name, seed=23):
        return update_vae(
            encoder_path,
            decoder_path,
            ["RRKLLA", "KWLFAA"],
            replay,
            predictors[0],
            output_dir / name,
            strategy=strategy,
            property_predictors=predictors,
            trainer=trainer,
            current_preference_indices=np.asarray([0, 4]),
            historical_sequences=["ILKAFR", "TIKLAR", "WRLKKI"],
            historical_preference_indices=np.asarray([1, 2, 3]),
            config=VAEUpdateConfig(
                seed=seed,
                max_length=8,
                feedback_max_length=8,
                feedback_length_bands=((1, 8, 1.0),),
                epochs=1,
                batch_size=4,
                min_training_size=10,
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
    assert result.metrics["current_candidate_training_examples"] == 2
    assert result.metrics["historical_candidate_training_examples"] == 2
    assert result.metrics["historical_candidate_target_examples"] == 2
    assert (
        result.metrics[
            "historical_candidate_shortfall_reassigned_to_current"
        ]
        == 0
    )
    assert result.metrics["short_peptide_replay_training_examples"] == 6
    assert result.metrics["unique_current_candidates_used"] == 2
    assert result.metrics["unique_historical_candidates_used"] == 2
    assert result.metrics["current_candidate_training_fraction"] == pytest.approx(0.2)
    assert result.metrics["historical_candidate_training_fraction"] == pytest.approx(
        0.2
    )
    assert result.metrics["short_peptide_replay_training_fraction"] == pytest.approx(
        0.6
    )
    assert result.metrics["guided_training_fraction"] == pytest.approx(0.4)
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
    assert VAEUpdateConfig().feedback_length_bands == ()


@pytest.mark.parametrize("mode", ["legacy", "generated_history", "generated_bootstrap"])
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
    replay = [
        "ACDEFG",
        "HIKLMN",
        "PQRSTV",
        "WYACDE",
        "FGHIKL",
        "MNPQRS",
        "TVWYAC",
        "DEFGHI",
    ]
    output_dir = tmp_path / "candidate"
    generated = mode != "legacy"
    current = ["RRKLLA", "KWLFAA"]
    history = ["ILKAFR", "TIKLAR"]
    if mode == "generated_bootstrap":
        current.extend(history)
        history = []
    result = update_vae(
        encoder_path,
        decoder_path,
        current,
        [] if generated else replay,
        FakePredictor(),
        output_dir,
        current_preference_indices=np.arange(len(current), dtype=np.int32),
        historical_sequences=history,
        historical_preference_indices=np.arange(len(history), dtype=np.int32),
        generated_validation_sequences=["ACDEFG"] if generated else (),
        config=VAEUpdateConfig(
            fixed_feedback_count=4 if generated else 2,
            generated_feedback_only=generated,
            historical_candidate_fraction=0.5 if generated else 0.25,
            max_length=8,
            feedback_max_length=8,
            feedback_length_bands=((1, 8, 1.0),),
            epochs=1,
            batch_size=4,
            min_training_size=10,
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
    assert result.metrics["historical_candidate_training_examples"] == (len(history) if generated else 0)
    assert result.metrics["short_peptide_replay_training_examples"] == (0 if generated else 2)
    assert result.metrics["unique_replay_sequences_used"] == (0 if generated else 2)
    assert result.metrics["validation_examples"] == 1
    if generated:
        assert set(result.metrics["training_sequences"]) == set(current + history)
        assert result.metrics["validation_sequences"] == ["ACDEFG"]
        assert result.metrics["guided_training_fraction"] == 1.0


@pytest.mark.parametrize("history", [0, 1000])
def test_fixed_feedback_counts_are_exact(history):
    config = VAEUpdateConfig(fixed_feedback_count=1000)
    counts = _training_source_counts(1000, history, config)
    assert (counts.total, counts.current, counts.historical, counts.replay) == (
        2000, 1000, 0, 1000,
    )
    with pytest.raises(ValueError, match="exactly 1000"):
        _training_source_counts(999, history, config)


@pytest.mark.parametrize("current,history", [(2000, 0), (1750, 250), (1000, 1000)])
def test_generated_only_training_counts_keep_2000_and_zero_uniref(current, history):
    config = VAEUpdateConfig(
        fixed_feedback_count=2000, generated_feedback_only=True,
        current_candidate_fraction=0.5, historical_candidate_fraction=0.5,
    )
    counts = _training_source_counts(current, history, config)
    assert (counts.total, counts.current, counts.historical, counts.replay) == (2000, current, history, 0)
    assert counts.historical_target == 1000
    with pytest.raises(ValueError, match="exactly 2000"):
        _training_source_counts(current - 1, history, config)


@pytest.mark.parametrize("validation,replay", [(["RRKLLA"], []), ([], []), (["ACDEFG"], ["MNPQRS"])])
def test_generated_only_rejects_validation_overlap_or_uniref(tmp_path, validation, replay):
    with pytest.raises(ValueError, match="Generated"):
        update_vae(
            tmp_path / "absent_encoder.keras", tmp_path / "absent_decoder.keras",
            ["RRKLLA"], replay, object(), tmp_path / "output",
            current_preference_indices=[0], historical_sequences=["ILKAFR"],
            historical_preference_indices=[1], generated_validation_sequences=validation,
            config=VAEUpdateConfig(fixed_feedback_count=2, generated_feedback_only=True,
                                   historical_candidate_fraction=0.5),
        )
