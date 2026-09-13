from __future__ import annotations

import numpy as np
import pytest

from ..evaluation.aggregate import summarize_method


def test_summary_uses_final_set_and_common_predictions() -> None:
    rows = [
        {
            "sequence": "ACDEFGHIKLM",
            "evaluable": True,
            "robust_broad_mic_um": 8.0,
            "robust_hc50_um": 120.0,
            "F1": 0.0,
            "F2": 0.0,
            "common_mic_target_met": True,
            "common_hc50_target_met": True,
            "common_both_targets_met": True,
        },
        {
            "sequence": "KKKKKAAAAAA",
            "evaluable": True,
            "robust_broad_mic_um": 32.0,
            "robust_hc50_um": 80.0,
            "F1": 0.3,
            "F2": 0.2,
            "common_mic_target_met": False,
            "common_hc50_target_met": False,
            "common_both_targets_met": False,
        },
    ]

    summary, objectives = summarize_method(
        "Example",
        rows,
        {"ACDEFGHIKLM"},
        [1.0, 1.0],
    )

    assert summary["final_count"] == 2
    assert summary["valid_count"] == 2
    assert summary["novelty_fraction"] == pytest.approx(0.5)
    assert summary["both_pass_fraction"] == pytest.approx(0.5)
    assert objectives.shape == (2, 2)
    assert objectives[0] == pytest.approx(
        np.asarray([np.log10(8.0 / 16.0), np.log10(100.0 / 120.0)])
    )
