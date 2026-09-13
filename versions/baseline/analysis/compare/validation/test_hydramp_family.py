"""Unit tests for the legacy HydrAMP-family generation adapter."""

from __future__ import annotations

import numpy as np

from versions.baseline.analysis.compare.methods.hydramp_family import select_best_candidates, translate_peptide


def test_translate_peptide_removes_zero_padding() -> None:
    assert translate_peptide([1, 2, 0, 20, 0]) == "ACY"


def test_select_best_candidates_masks_low_amp_then_maximizes_mic() -> None:
    sequences = ["A0", "B0", "A1", "B1", "A2", "B2"]
    amp_scores = np.array([0.90, 0.70, 0.79, 0.95, 0.85, 0.90])
    mic_scores = np.array([0.10, 0.99, 0.95, 0.20, 0.80, 0.60])

    selected, selected_amp, selected_mic = select_best_candidates(
        sequences,
        amp_scores,
        mic_scores,
        attempts=3,
    )

    assert selected.tolist() == ["A2", "B2"]
    assert selected_amp.tolist() == [0.85, 0.90]
    assert selected_mic.tolist() == [0.80, 0.60]


def test_select_best_candidates_preserves_one_result_per_latent() -> None:
    selected, _, _ = select_best_candidates(
        ["A", "B", "C", "D"],
        [0.9, 0.9, 0.9, 0.9],
        [0.1, 0.2, 0.3, 0.4],
        attempts=2,
    )

    assert selected.tolist() == ["C", "D"]
