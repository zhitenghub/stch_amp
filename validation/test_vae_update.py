from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from amp_iterative_gen.vae.seq_vae import build_sequence_vae
from amp_iterative_gen.vae.tchebycheff import TchebycheffConfig
from amp_iterative_gen.vae.vae_update import (
    EliteSelectionConfig,
    VAEUpdateConfig,
    elite_candidate_mask,
    elite_quality_mask,
    mic_uncertainty_quality_mask,
    ood_quality_mask,
    sample_uniref_replay,
    select_elite_sequences,
    sequence_set_metrics,
    summarize_proposal_quality,
    update_vae,
)


def test_elite_selection_default_fraction_is_thirty_percent():
    assert EliteSelectionConfig().min_elite_fraction == pytest.approx(0.30)


def test_broad_elite_rule_accepts_one_strict_and_both_near():
    objectives = np.asarray(
        [
            [0.0, -2.0],
            [0.1, -2.1],
            [0.3, -2.1],
            [0.1, -1.6],
        ],
        dtype=float,
    )

    config = EliteSelectionConfig(max_robust_broad_log10_mic=0.0)
    assert elite_quality_mask(objectives, config).tolist() == [
        True,
        True,
        False,
        False,
    ]


def test_mic_uncertainty_filters_elites_without_becoming_an_objective():
    config = EliteSelectionConfig(max_broad_log10_mic_uncertainty=0.35)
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
    assert elite_candidate_mask(objectives, records, config).tolist() == [
        True,
        False,
        False,
    ]


def test_ood_penalty_filters_extreme_predictions_from_elites():
    config = EliteSelectionConfig(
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
    assert elite_candidate_mask(objectives, records, config).tolist() == [
        True,
        False,
    ]


@pytest.mark.parametrize("value", [-0.1, float("inf")])
def test_invalid_mic_uncertainty_threshold_is_rejected(value):
    with pytest.raises(ValueError, match="uncertainty"):
        EliteSelectionConfig(max_broad_log10_mic_uncertainty=value)


def test_proposal_summary_applies_feasibility_and_two_property_rule():
    objectives = np.asarray([[0.0, -2.0], [0.1, -2.1], [0.3, -2.1]])
    summary = summarize_proposal_quality(
        objectives,
        [True, False, True],
        EliteSelectionConfig(max_robust_broad_log10_mic=0.0),
    )

    assert summary == {
        "proposal_count": 3,
        "feasible_count": 2,
        "target_quality_count": 1,
        "target_quality_fraction": pytest.approx(1 / 3),
    }


def test_select_elites_returns_indices_and_quality_metrics():
    sequences = ("ACDEFG", "HIKLMN", "PQRSTV")
    decision = select_elite_sequences(
        np.asarray([[1.0, 1.0], [0.8, 1.2]]),
        np.asarray([[0.0, -2.0], [0.1, -2.1], [0.3, -2.1]]),
        sequences,
        pareto_records=(
            {
                "broad_log10_mic_uncertainty": 0.1,
                "robust_broad_log10_mic": 0.0,
                "robust_log10_hc50": 2.0,
                "mic_ood_penalty": 0.0,
                "hc50_ood_penalty": 0.0,
            },
            {
                "broad_log10_mic_uncertainty": 0.2,
                "robust_broad_log10_mic": 0.1,
                "robust_log10_hc50": 2.1,
                "mic_ood_penalty": 0.0,
                "hc50_ood_penalty": 0.0,
            },
            {
                "broad_log10_mic_uncertainty": 0.4,
                "robust_broad_log10_mic": 0.3,
                "robust_log10_hc50": 2.1,
                "mic_ood_penalty": 0.0,
                "hc50_ood_penalty": 0.0,
            },
        ),
        config=EliteSelectionConfig(
            min_pareto_size=3,
            min_elite_size=2,
            min_elite_fraction=0.5,
            min_unique_fraction=0.0,
            min_median_edit_distance=0.0,
            min_cluster_fraction=0.0,
            min_hypervolume_improvement=-1.0,
            max_low_complexity_fraction=1.0,
            max_robust_broad_log10_mic=0.0,
            max_broad_log10_mic_uncertainty=0.35,
        ),
    )

    assert decision.accepted
    assert decision.elite_indices == (0, 1)
    assert decision.metrics["elite_size"] == 2
    assert decision.metrics["mic_uncertainty_qualified_count"] == 2


def test_sequence_set_metrics_report_diversity_and_novelty():
    metrics = sequence_set_metrics(
        ["ACDEFG", "HIKLMN", "ACDEFG"],
        known_sequences=["ACDEFG"],
    )

    assert metrics["sequence_count"] == 3
    assert metrics["unique_count"] == 2
    assert metrics["unique_fraction"] == pytest.approx(2 / 3)
    assert 0.0 <= metrics["median_novelty_from_elites"] <= 1.0


def test_uniref_replay_sampling_is_repeatable(tmp_path):
    path = tmp_path / "uniref.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sequence"])
        writer.writeheader()
        for sequence in ("ACDEFG", "HIKLMN", "PQRSTV", "WYACDE"):
            writer.writerow({"sequence": sequence})

    first = sample_uniref_replay(path, 3, max_length=8, seed=7)
    repeated = sample_uniref_replay(path, 3, max_length=8, seed=7)

    assert first == repeated
    assert len(first) == 3


def test_vae_update_uses_property_loss_and_saves_candidate(tmp_path):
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
    result = update_vae(
        encoder_path,
        decoder_path,
        ["RRKLLA", "KWLFAA"],
        replay,
        FakePredictor(),
        output_dir,
        config=VAEUpdateConfig(
            max_length=8,
            epochs=1,
            batch_size=4,
            elite_fraction=0.4,
            min_training_size=8,
            validation_fraction=0.25,
            diagnostic_samples=4,
            min_kl_per_dimension=0.0,
            show_progress=False,
        ),
        guidance_config=TchebycheffConfig(
            steps=1,
            show_progress=False,
        ),
    )

    assert result.accepted
    assert Path(result.encoder_path).is_file()
    assert Path(result.decoder_path).is_file()
    assert result.metrics["epochs_completed"] == 1
    assert result.metrics["training_history"][0]["property"] > 0.0
