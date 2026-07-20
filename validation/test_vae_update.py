from __future__ import annotations

import json

import numpy as np
import pytest

from amp_iterative_gen.vae.property_surrogate import (
    PropertyDataset,
    PropertySurrogateConfig,
    property_dataset_from_records,
)
from amp_iterative_gen.vae.seq_vae import build_sequence_vae
from amp_iterative_gen.vae.vae_update import (
    EliteSelectionConfig,
    ModelComparisonConfig,
    VAEUpdateConfig,
    compare_vae_models,
    elite_quality_mask,
    select_elite_sequences,
    summarize_proposal_quality,
    update_vae,
)


def test_elite_selection_default_fraction_is_thirty_percent():
    assert EliteSelectionConfig().min_elite_fraction == pytest.approx(0.30)


def test_one_broad_elite_rule_accepts_all_strict_or_two_strict_and_one_near():
    objectives = np.asarray(
        [
            [0.0, -2.0, 0.5],   # All three strict thresholds pass.
            [0.1, -2.0, 0.5],   # MIC misses by 0.1, the other two pass.
            [0.4, -2.0, 0.5],   # MIC is outside the configured near margin.
            [0.1, -1.8, 0.5],   # Two properties miss, so this is not elite.
        ],
        dtype=float,
    )

    assert elite_quality_mask(objectives).tolist() == [True, True, False, False]


def test_proposal_summary_uses_feasibility_and_the_same_elite_definition():
    objectives = np.asarray(
        [
            [0.0, -2.0, 0.5],
            [0.1, -2.0, 0.5],
            [0.4, -2.0, 0.5],
        ],
        dtype=float,
    )
    summary = summarize_proposal_quality(objectives, [True, False, True])

    assert summary == {
        "proposal_count": 3,
        "feasible_count": 2,
        "target_quality_count": 1,
        "target_quality_fraction": pytest.approx(1 / 3),
    }


def test_property_dataset_uses_only_complete_frozen_predictor_outputs():
    dataset = property_dataset_from_records(
        ["ACDEFG", "HIKLMN", "ACDEFG"],
        [
            {"broad_mic_score": 0.5, "hc50_um": 100.0, "p_soluble": 0.7},
            {"broad_mic_score": 0.1, "hc50_um": None, "p_soluble": 0.6},
            {"broad_mic_score": 9.0, "hc50_um": 10.0, "p_soluble": 0.1},
        ],
    )

    assert dataset.sequences == ("ACDEFG",)
    np.testing.assert_allclose(dataset.values, [[0.5, 2.0, 0.7]])


def test_model_comparison_accepts_property_gain_without_diversity_loss():
    old = np.asarray([[1.0, 1.0, 1.0], [1.2, 1.1, 1.0]], dtype=float)
    new = np.asarray([[0.0, -2.0, 0.5], [0.1, -2.1, 0.4]], dtype=float)
    sequences = ["ACDEFGHIKLMNPQRSTVW", "RRWKIFKKIEKMGRNIRNG"]

    decision = compare_vae_models(
        old,
        [True, True],
        new,
        [True, True],
        old_sequences=sequences,
        new_sequences=sequences,
    )

    assert decision.accepted
    assert decision.metrics["new_target_quality_fraction"] > decision.metrics[
        "old_target_quality_fraction"
    ]


def test_model_comparison_rejects_unchanged_property_quality():
    values = np.asarray([[0.0, -2.0, 0.5], [1.0, 1.0, 1.0]], dtype=float)
    decision = compare_vae_models(values, [True, True], values, [True, True])

    assert not decision.accepted
    assert decision.reasons == ("no_required_property_quality_gain",)


def test_model_comparison_rejects_negative_drop_limits():
    with pytest.raises(ValueError, match="non-negative"):
        ModelComparisonConfig(max_target_quality_fraction_drop=-0.01)


def test_elite_selection_uses_only_pareto_members_that_are_in_domain():
    initial = np.asarray([[1.0, 1.0, 1.0], [0.8, 1.2, 1.1]], dtype=float)
    final = np.asarray([[0.0, -2.0, 0.5], [0.1, -2.0, 0.5]], dtype=float)
    sequences = ["ACDEFGHIKLMNPQRSTVW", "RRWKIFKKIEKMGRNIRNG"]
    decision = select_elite_sequences(
        initial,
        final,
        sequences,
        in_domain=[True, False],
        config=EliteSelectionConfig(
            min_pareto_size=2,
            min_elite_size=1,
            min_elite_fraction=0.5,
            min_unique_fraction=0.0,
            min_median_edit_distance=0.0,
            min_cluster_fraction=0.0,
            min_hypervolume_improvement=-1.0,
            max_low_complexity_fraction=1.0,
            max_out_of_domain_fraction=1.0,
        ),
    )

    assert decision.accepted
    assert decision.elite_indices == (0,)


def test_small_property_aware_vae_update_writes_paired_models(tmp_path):
    _, encoder, decoder = build_sequence_vae(
        max_length=10,
        latent_dim=4,
        model_dim=8,
        num_heads=2,
        feed_forward_dim=16,
        num_encoder_blocks=1,
        num_decoder_blocks=1,
        beta=0.01,
        dropout=0.0,
    )
    source = tmp_path / "source"
    source.mkdir()
    encoder_path = source / "encoder.keras"
    decoder_path = source / "decoder.keras"
    encoder.save(encoder_path)
    decoder.save(decoder_path)

    sequences = (
        "ACDEFG",
        "HIKLMN",
        "PQRSTV",
        "WYACDE",
        "FGHIKL",
        "MNPQRS",
        "TVWYAC",
        "DEFGHI",
    )
    properties = np.asarray(
        [[index / 10, 1.0 + index / 20, 0.2 + index / 20] for index in range(8)],
        dtype=np.float32,
    )
    output = tmp_path / "candidate"
    result = update_vae(
        encoder_path,
        decoder_path,
        ["ACDEFG", "HIKLMN"],
        ["PQRSTV", "WYACDE", "FGHIKL", "MNPQRS", "TVWYAC", "DEFGHI"],
        PropertyDataset(sequences, properties),
        output,
        config=VAEUpdateConfig(
            max_length=10,
            learning_rate=1e-5,
            epochs=1,
            batch_size=4,
            min_training_size=16,
            diagnostic_samples=8,
            max_reconstruction_degradation=10.0,
            max_unique_fraction_degradation=1.0,
            max_low_complexity_increase=1.0,
            max_median_edit_distance_degradation=1.0,
            max_cluster_fraction_degradation=1.0,
            min_kl_per_dimension=0.0,
            max_relative_kl_drop=1.0,
        ),
        surrogate_config=PropertySurrogateConfig(
            hidden_dim=8,
            bottleneck_dim=4,
            dropout=0.0,
            learning_rate=1e-3,
            pretrain_epochs=1,
            batch_size=4,
            validation_fraction=0.25,
            early_stopping_patience=1,
            min_samples=8,
            max_samples=8,
            similarity_kmer_size=2,
            similarity_jaccard_threshold=0.9,
            min_mean_spearman=-1.0,
            max_mean_normalized_rmse=100.0,
        ),
    )

    assert (output / "encoder.keras").is_file()
    assert (output / "decoder.keras").is_file()
    assert (output / "property_surrogate.keras").is_file()
    assert (output / "property_surrogate_metadata.json").is_file()
    metadata = json.loads((output / "update_metadata.json").read_text())
    assert metadata["metrics"]["elite_training_fraction"] == pytest.approx(
        0.4,
        abs=0.05,
    )
    assert metadata["metrics"]["property_training_examples"] > 0
    assert result.encoder_path != str(encoder_path)
