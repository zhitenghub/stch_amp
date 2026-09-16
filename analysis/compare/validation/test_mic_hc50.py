"""Unit tests for the frozen MIC/HC50 scoring workflow."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from versions.baseline.analysis.compare.results.mic_hc50.analysis.figures import METHOD_ORDER, create_figures
from versions.baseline.analysis.compare.results.mic_hc50.analysis.run import (
    _read_candidates,
    load_comparison_cohorts,
)
from versions.baseline.analysis.compare.results.mic_hc50.analysis.summary import summarize_predictions


def _write_csv(path: Path, fieldnames, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_our_method_is_ranked_before_fixed_size_selection(tmp_path: Path) -> None:
    path = tmp_path / "candidates.csv"
    _write_csv(
        path,
        ("sequence", "score"),
        [
            {"sequence": "AAAA", "score": 0.3},
            {"sequence": "CCCC", "score": 0.1},
            {"sequence": "DDDD", "score": 0.2},
        ],
    )

    rows = _read_candidates(
        path,
        method="OurMethod",
        count=2,
        ranking_column="score",
    )

    assert [row["sequence"] for row in rows] == ["CCCC", "DDDD"]


def test_length_and_invalid_residues_are_excluded_internally(
    tmp_path: Path,
) -> None:
    own_path = tmp_path / "own.csv"
    baseline_path = tmp_path / "baseline.csv"
    rows = [
        {"sequence": "ACDEFG", "score": 0.1},
        {"sequence": "A" * 41, "score": 0.2},
        {"sequence": "ABCD", "score": 0.3},
    ]
    _write_csv(own_path, ("sequence", "score"), rows)
    _write_csv(
        baseline_path,
        ("sequence",),
        [{"sequence": row["sequence"]} for row in rows],
    )
    config = {
        "comparison_count": 3,
        "maximum_length": 40,
        "our_method": {
            "method": "OurMethod",
            "path_template": str(own_path),
            "ranking_column": "score",
        },
        "baselines": [
            {"method": "Baseline", "path": str(baseline_path)},
        ],
    }

    eligible, report = load_comparison_cohorts(
        config,
        root=tmp_path,
        experiment="experiment_test",
    )

    assert [row["sequence"] for row in eligible] == ["ACDEFG", "ACDEFG"]
    for method_report in report:
        assert method_report["selected"] == 3
        assert method_report["scored"] == 1
        assert method_report["excluded_over_40aa"] == 1
        assert method_report["excluded_invalid"] == 1


def test_mic_and_hc50_are_summarized_separately() -> None:
    rows = [
        {
            "method": "Example",
            "sequence": "AAAA",
            "mic_sa_um": "1",
            "mic_ec_um": "2",
            "mic_pa_um": "3",
            "hc50_um": "100",
        },
        {
            "method": "Example",
            "sequence": "CCCC",
            "mic_sa_um": "3",
            "mic_ec_um": "4",
            "mic_pa_um": "5",
            "hc50_um": "200",
        },
    ]

    mic_rows, hc50_rows = summarize_predictions(rows)

    assert len(mic_rows) == 3
    assert mic_rows[0]["median_mic_um"] == pytest.approx(2.0)
    assert mic_rows[0]["iqr_mic_um"] == pytest.approx(1.0)
    assert hc50_rows == [
        {
            "method": "Example",
            "n_scored": 2,
            "median_hc50_um": 150.0,
            "iqr_hc50_um": 50.0,
        }
    ]


def test_nature_style_figures_are_written_without_silent_overwrite(
    tmp_path: Path,
) -> None:
    predictions_path = tmp_path / "predictions.csv"
    rows = []
    for method_index, method in enumerate(METHOD_ORDER, start=1):
        for sequence_index in range(2):
            value = float(method_index + sequence_index)
            rows.append(
                {
                    "method": method,
                    "sequence": "ACDEFG",
                    "mic_sa_um": value,
                    "mic_ec_um": value + 1.0,
                    "mic_pa_um": value + 2.0,
                    "hc50_um": value * 10.0,
                }
            )
    _write_csv(
        predictions_path,
        (
            "method",
            "sequence",
            "mic_sa_um",
            "mic_ec_um",
            "mic_pa_um",
            "hc50_um",
        ),
        rows,
    )

    output_paths = create_figures(
        predictions_path,
        tmp_path / "figures",
    )

    assert len(output_paths) == 6
    assert all(path.stat().st_size > 0 for path in output_paths)
    with pytest.raises(FileExistsError, match="--overwrite"):
        create_figures(
            predictions_path,
            tmp_path / "figures",
        )
