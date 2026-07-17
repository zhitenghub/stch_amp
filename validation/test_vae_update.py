from __future__ import annotations

import json

import numpy as np
import pytest

from amp_iterative_gen.vae.seq_vae import build_sequence_vae
from amp_iterative_gen.vae.vae_update import (
    VAEPromotionGateConfig,
    VAEUpdateConfig,
    VAEUpdateGateConfig,
    absolute_quality_mask,
    assess_vae_promotion,
    assess_vae_update,
    summarize_proposal_quality,
    update_vae,
)


def test_update_gate_default_qualified_fraction_is_thirty_percent():
    assert VAEUpdateGateConfig().min_qualified_fraction == pytest.approx(0.30)


def test_absolute_quality_mask_applies_all_three_property_thresholds():
    objectives = np.asarray(
        [
            [0.0, -2.0, 0.5],
            [0.1, -2.0, 0.5],
            [0.0, -1.9, 0.5],
            [0.0, -2.0, 0.6],
        ],
        dtype=float,
    )

    assert absolute_quality_mask(objectives).tolist() == [True, False, False, False]


def test_proposal_summary_uses_all_inputs_as_qualified_fraction_denominator():
    objectives = np.asarray(
        [
            [0.0, -2.0, 0.5],
            [0.0, -2.0, 0.5],
            [0.1, -1.9, 0.6],
            [0.0, -2.0, 0.5],
        ],
        dtype=float,
    )
    summary = summarize_proposal_quality(
        objectives,
        [True, False, True, True],
    )

    assert summary == {
        "proposal_count": 4,
        "feasible_count": 3,
        "qualified_count": 2,
        "qualified_fraction": 0.5,
    }


def test_proposal_summary_rejects_mismatched_feasibility_mask():
    with pytest.raises(ValueError, match="matching its objectives"):
        summarize_proposal_quality(np.zeros((2, 3)), [True])


def test_promotion_accepts_hypervolume_gain_when_qualified_fraction_is_unchanged():
    old = np.asarray([[1.0, 1.0, 1.0]], dtype=float)
    new = np.asarray([[0.5, 0.5, 0.8]], dtype=float)

    decision = assess_vae_promotion(old, [True], new, [True])

    assert decision.accepted
    assert decision.metrics["qualified_fraction_gain"] == pytest.approx(0.0)
    assert decision.metrics["relative_hypervolume_gain"] > 0.01


def test_promotion_treats_positive_hypervolume_after_zero_as_full_improvement():
    objectives = np.asarray([[1.0, 1.0, 1.0]], dtype=float)

    decision = assess_vae_promotion(
        objectives,
        [False],
        objectives,
        [True],
    )

    assert decision.accepted
    assert decision.metrics["old_hypervolume"] == pytest.approx(0.0)
    assert decision.metrics["new_hypervolume"] > 0.0
    assert decision.metrics["relative_hypervolume_gain"] == pytest.approx(1.0)


def test_promotion_rejects_qualified_fraction_drop_despite_hypervolume_gain():
    old = np.asarray([[0.0, -2.0, 0.5]], dtype=float)
    new = np.asarray(
        [
            [-1.0, -3.0, 0.1],
            [2.0, 2.0, 1.0],
        ],
        dtype=float,
    )

    decision = assess_vae_promotion(old, [True], new, [True, False])

    assert not decision.accepted
    assert "qualified_fraction_drop_exceeds_limit" in decision.reasons
    assert decision.metrics["relative_hypervolume_gain_reached"]


def test_promotion_rejects_hypervolume_drop_despite_qualified_fraction_gain():
    old = np.asarray(
        [
            [-2.0, -4.0, 0.0],
            [2.0, 2.0, 1.0],
            [2.0, 2.0, 1.0],
            [2.0, 2.0, 1.0],
        ],
        dtype=float,
    )
    new = np.asarray(
        [
            [0.0, -2.0, 0.5],
            [0.0, -2.0, 0.5],
            [2.0, 2.0, 1.0],
            [2.0, 2.0, 1.0],
        ],
        dtype=float,
    )

    decision = assess_vae_promotion(old, [True] * 4, new, [True] * 4)

    assert not decision.accepted
    assert "relative_hypervolume_drop_exceeds_limit" in decision.reasons
    assert decision.metrics["qualified_fraction_gain_reached"]


def test_promotion_rejects_unchanged_proposal_quality():
    objectives = np.asarray([[0.0, -2.0, 0.5], [1.0, 1.0, 1.0]], dtype=float)

    decision = assess_vae_promotion(
        objectives,
        [True, True],
        objectives.copy(),
        [True, True],
    )

    assert not decision.accepted
    assert decision.reasons == ("no_required_property_quality_gain",)
    assert decision.metrics["qualified_fraction_gain"] == pytest.approx(0.0)
    assert decision.metrics["relative_hypervolume_gain"] == pytest.approx(0.0)


def test_promotion_config_allows_negative_gain_thresholds_but_not_negative_drops():
    config = VAEPromotionGateConfig(
        min_qualified_fraction_gain=-1.0,
        min_relative_hypervolume_gain=-1.0,
    )
    assert config.min_qualified_fraction_gain == -1.0
    with pytest.raises(ValueError, match="non-negative"):
        VAEPromotionGateConfig(max_qualified_fraction_drop=-0.01)


def test_update_gate_accepts_diverse_improved_pareto_set():
    initial = np.asarray([[1.0, 1.0, 1.0], [0.8, 1.2, 1.1]], dtype=float)
    final = np.asarray([[0.2, 0.3, 0.4], [0.4, 0.2, 0.3]], dtype=float)
    sequences = ["ACDEFGHIKLMNPQRSTVW", "RRWKIFKKIEKMGRNIRNG"]
    decision = assess_vae_update(
        initial,
        final,
        sequences,
        in_domain=[True, True],
        config=VAEUpdateGateConfig(
            min_pareto_size=2,
            min_qualified_size=2,
            min_qualified_fraction=1.0,
            min_broad_mic_score=-10.0,
            min_hc50_um=0.01,
            min_p_soluble=0.0,
            min_unique_fraction=1.0,
            min_median_edit_distance=0.1,
            min_cluster_fraction=0.5,
            min_hypervolume_improvement=0.0,
            max_low_complexity_fraction=1.0,
        ),
    )
    assert decision.accepted
    assert decision.metrics["relative_hypervolume_improvement"] >= 0.0


def test_update_gate_rejects_collapsed_sequences():
    initial = np.asarray([[1.0, 1.0, 1.0], [0.9, 0.9, 0.9]], dtype=float)
    objectives = np.repeat(initial[:1], 4, axis=0)
    decision = assess_vae_update(
        initial,
        objectives,
        ["KKKKKKKKKKKKKKKKKKK"] * 4,
        in_domain=[True] * 4,
        config=VAEUpdateGateConfig(min_pareto_size=2),
    )
    assert not decision.accepted
    assert "unique_fraction_below_threshold" in decision.reasons
    assert "low_complexity_fraction_above_threshold" in decision.reasons


def test_update_gate_requires_absolute_quality_and_selects_only_qualified_elites():
    initial = np.asarray([[0.0, -1.5, 0.4], [0.2, -1.2, 0.5]], dtype=float)
    pareto = np.asarray(
        [
            [-1.0, -2.2, 0.2],  # broad=1, HC50>100, Psoluble=.8
            [0.4, -2.2, 0.2],   # broad=-.4: below the absolute MIC floor
        ],
        dtype=float,
    )
    decision = assess_vae_update(
        initial,
        pareto,
        ["ACDEFGHIKLMNPQRSTVW", "RRWKIFKKIEKMGRNIRNG"],
        in_domain=[True, True],
        config=VAEUpdateGateConfig(
            min_pareto_size=2,
            min_qualified_size=2,
            min_qualified_fraction=0.75,
            min_broad_mic_score=0.0,
            min_hc50_um=100.0,
            min_p_soluble=0.5,
            min_unique_fraction=0.0,
            min_median_edit_distance=0.0,
            min_cluster_fraction=0.0,
            min_hypervolume_improvement=-1.0,
            max_low_complexity_fraction=1.0,
        ),
    )

    assert not decision.accepted
    assert decision.qualified_indices == (0,)
    assert "absolute_quality_set_too_small" in decision.reasons
    assert "absolute_quality_fraction_below_threshold" in decision.reasons


def test_small_vae_update_writes_versioned_candidate(tmp_path):
    _, encoder, decoder = build_sequence_vae(
        max_length=10,
        latent_dim=4,
        embedding_dim=4,
        encoder_units=4,
        decoder_units=6,
        beta=0.01,
        dropout=0.0,
    )
    source = tmp_path / "source"
    source.mkdir()
    encoder_path = source / "encoder.keras"
    decoder_path = source / "decoder.keras"
    encoder.save(encoder_path)
    decoder.save(decoder_path)

    output = tmp_path / "candidate"
    result = update_vae(
        encoder_path,
        decoder_path,
        ["ACDEFG", "HIKLMN"],
        ["PQRSTV", "WYACDE", "FGHIKL", "MNPQRS"],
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
        ),
    )
    assert (output / "encoder.keras").is_file()
    assert (output / "decoder.keras").is_file()
    metadata = json.loads((output / "update_metadata.json").read_text())
    assert metadata["metrics"]["training_examples"] > 0
    assert metadata["metrics"]["validation_training_sequence_overlap"] == 0
    assert metadata["metrics"]["unique_validation_sequences"] == metadata["metrics"][
        "validation_examples"
    ]
    assert result.encoder_path != str(encoder_path)
