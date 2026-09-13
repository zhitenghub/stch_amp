"""Tests for the generative LSTM baseline reproduction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from versions.baseline.analysis.compare.methods.lstm.generator.pipeline import (
    PAD_TOKEN,
    START_TOKEN,
    VOCABULARY,
    encode_training_sequences,
    load_training_sequences,
    prepare_native_cohort,
)


def test_load_training_sequences_preserves_released_duplicate_weighting(
    tmp_path: Path,
) -> None:
    training_path = tmp_path / "training.csv"
    training_path.write_text("ACDE\nWVVV\nACDE\n", encoding="utf-8")

    sequences = load_training_sequences(training_path, expected_count=3)

    assert sequences == ["ACDE", "WVVV", "ACDE"]


def test_encode_training_sequences_adds_start_and_right_padding() -> None:
    inputs, targets, maximum_length = encode_training_sequences(["AC", "W"])

    assert maximum_length == 2
    assert inputs.shape == (2, 2, len(VOCABULARY))
    assert targets.shape == inputs.shape
    assert inputs[0, 0, VOCABULARY.index(START_TOKEN)] == 1.0
    assert targets[0, 0, VOCABULARY.index("A")] == 1.0
    assert targets[1, 1, VOCABULARY.index(PAD_TOKEN)] == 1.0
    assert np.allclose(inputs.sum(axis=2), 1.0)
    assert np.allclose(targets.sum(axis=2), 1.0)


def test_prepare_native_cohort_filters_invalid_and_duplicate_sequences() -> None:
    rows, selected = prepare_native_cohort(
        ["ACDE", "ACDX", "ACDE", "WVVV", "AA"],
        final_count=2,
        minimum_length=4,
        maximum_length=6,
    )

    assert selected == ["ACDE", "WVVV"]
    assert rows[1]["canonical"] is False
    assert rows[2]["duplicate"] is True
    assert rows[4]["length_in_range"] is False


def test_prepare_native_cohort_rejects_an_undersized_final_set() -> None:
    with pytest.raises(RuntimeError, match="only 1 unique valid"):
        prepare_native_cohort(
            ["ACDE", "ACDE", "AXXX"],
            final_count=2,
            minimum_length=4,
            maximum_length=6,
        )
