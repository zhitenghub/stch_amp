from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from amp_iterative_gen.predictors.property_model import (
    DifferentiablePropertyPredictor,
    build_hc50_model,
    build_mic_model,
    load_mic_rows,
    pairwise_ranking_loss,
    regression_metrics,
)
from amp_iterative_gen.train_properties import train_regressor


def _model_parameters() -> dict[str, int | float]:
    return {
        "model_dim": 8,
        "num_heads": 2,
        "feed_forward_dim": 12,
        "transformer_blocks": 1,
        "dense_units": 8,
        "dropout": 0.0,
    }


def test_mic_loader_converts_activity_to_explicit_mic(tmp_path):
    for species in ("EC", "PA"):
        pd.DataFrame(
            {
                "Sequence": ["ACDE", "FGHI"],
                "Activity": [-1.0, -2.0],
                "Database_ID": ["DBAASP:1", "DBAASP:2"],
            }
        ).to_csv(tmp_path / f"{species}.csv", index=False)

    rows = load_mic_rows(tmp_path, species=("EC", "PA"), max_length=6)

    assert rows["Log10MIC_uM"].tolist() == [1.0, 1.0, 2.0, 2.0]
    assert rows["MIC_uM"].tolist() == [10.0, 10.0, 100.0, 100.0]


def test_ranking_loss_can_compare_only_matching_species():
    tf = pytest.importorskip("tensorflow")
    targets = tf.constant([0.0, 1.0, 0.0], dtype=tf.float32)
    predictions = tf.constant([1.0, 0.0, 0.0], dtype=tf.float32)
    groups = tf.constant([0, 0, 1], dtype=tf.int32)

    grouped = pairwise_ranking_loss(
        targets,
        predictions,
        minimum_target_difference=0.1,
        group_ids=groups,
    )
    ungrouped = pairwise_ranking_loss(
        targets,
        predictions,
        minimum_target_difference=0.1,
    )

    assert float(grouped.numpy()) > 0.0
    assert float(ungrouped.numpy()) > 0.0


def test_both_soft_input_models_pass_gradient_and_reload(tmp_path):
    tf = pytest.importorskip("tensorflow")
    mic = build_mic_model(
        max_length=6,
        species_count=2,
        species_embedding_dim=4,
        **_model_parameters(),
    )
    hc50 = build_hc50_model(max_length=6, **_model_parameters())
    logits = tf.Variable(tf.zeros((2, 6, 21), dtype=tf.float32))
    lengths = tf.constant([4, 6], dtype=tf.int32)
    with tf.GradientTape() as tape:
        probabilities = tf.nn.softmax(logits)
        values = mic(
            [probabilities, lengths, tf.constant([0, 1], dtype=tf.int32)]
        )
        values += hc50([probabilities, lengths])
        loss = tf.reduce_sum(values)
    gradient = tape.gradient(loss, logits)

    assert gradient is not None
    assert bool(tf.reduce_all(tf.math.is_finite(gradient)))

    mic_path = tmp_path / "mic.keras"
    hc50_path = tmp_path / "hc50.keras"
    mic_metadata_path = tmp_path / "mic.json"
    hc50_metadata_path = tmp_path / "hc50.json"
    mic.save(mic_path)
    hc50.save(hc50_path)
    mic_metadata_path.write_text(
        json.dumps(
            {
                "species_order": ["EC", "PA"],
                "max_length": 6,
                "normalization": {
                    "mean_by_species": [1.0, 1.5],
                    "std_by_species": [0.5, 0.5],
                },
                "broad_spectrum_aggregation": {
                    "mean_weight": 0.7,
                    "weakest_weight": 0.3,
                },
            }
        ),
        encoding="utf-8",
    )
    hc50_metadata_path.write_text(
        json.dumps(
            {
                "max_length": 6,
                "normalization": {"mean": 2.0, "std": 0.5},
            }
        ),
        encoding="utf-8",
    )
    predictor = DifferentiablePropertyPredictor(
        mic_model_paths=[mic_path],
        mic_metadata_path=mic_metadata_path,
        hc50_model_path=hc50_path,
        hc50_metadata_path=hc50_metadata_path,
    )
    result = predictor.predict(["ACDE"])

    assert result.objectives.shape == (1, 2)
    assert result.mic_um_by_species.shape == (1, 2)
    assert result.log10_mic_uncertainty_by_species.shape == (1, 2)
    assert np.isfinite(result.hc50_um[0])


def test_regression_metrics_include_rank_correlation():
    result = regression_metrics(
        np.asarray([1.0, 2.0, 3.0]),
        np.asarray([1.1, 1.9, 3.2]),
    )

    assert result["n"] == 3
    assert result["spearman_r"] == pytest.approx(1.0)


def test_scalar_regressor_training_runs():
    model = build_hc50_model(max_length=6, **_model_parameters())
    train = pd.DataFrame(
        {
            "Sequence": ["ACDE", "FGHI", "KLMN", "PQRS", "TVWY", "RRKK"],
            "StandardizedTarget": [-1.0, -0.5, 0.0, 0.5, 1.0, 0.0],
        }
    )
    validation = pd.DataFrame(
        {
            "Sequence": ["ACDF", "GHIK"],
            "StandardizedTarget": [0.0, 0.5],
        }
    )
    history = train_regressor(
        model,
        train,
        validation,
        max_length=6,
        species_to_index=None,
        epochs=2,
        batch_size=3,
        learning_rate=1e-3,
        huber_delta=1.0,
        ranking_weight=0.05,
        ranking_minimum_difference=0.1,
        patience=2,
        min_delta=0.0,
        gradient_clip_norm=1.0,
        seed=5,
        verbose=0,
    )

    assert len(history) == 2
    assert all(np.isfinite(row["val_loss"]) for row in history)
