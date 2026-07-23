from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from amp_iterative_gen.predictors.property_model import (
    DifferentiablePropertyPredictor,
    build_property_model,
    masked_task_huber,
    property_matrix,
    regression_metrics,
    standardization_statistics,
    standardize_targets,
)
from amp_iterative_gen.train_properties import train_model


def test_sparse_property_matrix_and_train_only_standardization():
    rows = pd.DataFrame(
        {
            "Sequence": ["AAAA", "AAAA", "CCCC"],
            "Task": ["EC", "HC50", "EC"],
            "Value": [1.0, 2.0, 3.0],
        }
    )
    sequences, targets = property_matrix(rows, ("EC", "HC50"))
    means, scales = standardization_statistics(targets)
    standardized, mask = standardize_targets(targets, means, scales)

    assert sequences == ["AAAA", "CCCC"]
    assert targets.shape == (2, 2)
    assert mask.tolist() == [[1.0, 1.0], [1.0, 0.0]]
    assert np.all(np.isfinite(standardized))
    assert means.tolist() == [2.0, 2.0]


def test_masked_huber_balances_observed_tasks():
    tf = pytest.importorskip("tensorflow")
    targets = tf.zeros((2, 2), dtype=tf.float32)
    predictions = tf.constant([[1.0, 2.0], [1.0, 99.0]], dtype=tf.float32)
    mask = tf.constant([[1.0, 1.0], [1.0, 0.0]], dtype=tf.float32)
    value = masked_task_huber(targets, predictions, mask, delta=1.0)

    assert float(value.numpy()) == pytest.approx((0.5 + 1.5) / 2.0)


def test_soft_input_model_passes_gradient_and_reloads(tmp_path):
    tf = pytest.importorskip("tensorflow")
    model = build_property_model(
        max_length=6,
        task_count=3,
        model_dim=8,
        num_heads=2,
        feed_forward_dim=12,
        transformer_blocks=1,
        dense_units=8,
        dropout=0.0,
    )
    logits = tf.Variable(tf.zeros((2, 6, 21), dtype=tf.float32))
    lengths = tf.constant([4, 6], dtype=tf.int32)
    with tf.GradientTape() as tape:
        predictions = model([tf.nn.softmax(logits), lengths], training=False)
        loss = tf.reduce_sum(predictions)
    gradient = tape.gradient(loss, logits)

    assert model.output_shape == (None, 3)
    assert gradient is not None
    assert bool(tf.reduce_all(tf.math.is_finite(gradient)))

    model_path = tmp_path / "property_model.keras"
    metadata_path = tmp_path / "metadata.json"
    model.save(model_path)
    metadata_path.write_text(
        json.dumps(
            {
                "species_order": ["EC", "PA"],
                "task_order": ["EC", "PA", "HC50"],
                "max_length": 6,
                "normalization": {"mean": [0.0, 0.0, 2.0], "std": [1.0, 1.0, 0.5]},
                "broad_spectrum_aggregation": {"mean_weight": 0.7, "weakest_weight": 0.3},
            }
        ),
        encoding="utf-8",
    )
    predictor = DifferentiablePropertyPredictor(model_path, metadata_path)
    result = predictor.predict(["ACDE"])

    assert result.objectives.shape == (1, 2)
    assert np.isfinite(result.hc50_um[0])


def test_regression_metrics_include_rank_correlation():
    result = regression_metrics(np.asarray([1.0, 2.0, 3.0]), np.asarray([1.1, 1.9, 3.2]))

    assert result["n"] == 3
    assert result["spearman_r"] == pytest.approx(1.0)


def test_property_training_runs_with_sparse_two_task_labels():
    model = build_property_model(
        max_length=6,
        task_count=2,
        model_dim=8,
        num_heads=2,
        feed_forward_dim=12,
        transformer_blocks=1,
        dense_units=8,
        dropout=0.0,
    )
    train_sequences = ["ACDE", "FGHI", "KLMN", "PQRS", "TVWY", "RRKK"]
    validation_sequences = ["ACDF", "GHIK"]
    train_targets = np.asarray(
        [
            [-1.0, 0.0],
            [-0.5, 0.0],
            [0.0, 0.5],
            [0.5, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    train_mask = np.asarray(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    validation_targets = np.asarray([[0.0, 0.0], [0.0, 0.5]], dtype=np.float32)
    validation_mask = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    history = train_model(
        model,
        train_sequences,
        train_targets,
        train_mask,
        validation_sequences,
        validation_targets,
        validation_mask,
        max_length=6,
        epochs=2,
        batch_size=3,
        learning_rate=1e-3,
        huber_delta=1.0,
        patience=2,
        min_delta=0.0,
        gradient_clip_norm=1.0,
        seed=5,
        verbose=0,
    )

    assert len(history) == 2
    assert all(np.isfinite(row["val_loss"]) for row in history)
