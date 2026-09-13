"""Create compact method-level MIC and HC50 summaries."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np


MIC_COLUMNS = {
    "S. aureus ATCC 25923": "mic_sa_um",
    "E. coli ATCC 25922": "mic_ec_um",
    "P. aeruginosa ATCC 27853": "mic_pa_um",
}


def _median_iqr(values: Sequence[float]) -> Tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("Cannot summarize an empty collection.")
    first_quartile, third_quartile = np.quantile(array, [0.25, 0.75])
    return float(np.median(array)), float(third_quartile - first_quartile)


def summarize_predictions(
    rows: Sequence[Mapping[str, str]],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Return separate MIC-by-strain and HC50 summaries in input method order."""

    by_method: Dict[str, List[Mapping[str, str]]] = {}
    for row in rows:
        method = str(row["method"])
        by_method.setdefault(method, []).append(row)

    mic_rows: List[Dict[str, object]] = []
    hc50_rows: List[Dict[str, object]] = []
    for method, method_rows in by_method.items():
        for strain, column in MIC_COLUMNS.items():
            median, iqr = _median_iqr([float(row[column]) for row in method_rows])
            mic_rows.append(
                {
                    "method": method,
                    "strain": strain,
                    "n_scored": len(method_rows),
                    "median_mic_um": median,
                    "iqr_mic_um": iqr,
                }
            )
        hc50_median, hc50_iqr = _median_iqr(
            [float(row["hc50_um"]) for row in method_rows]
        )
        hc50_rows.append(
            {
                "method": method,
                "n_scored": len(method_rows),
                "median_hc50_um": hc50_median,
                "iqr_hc50_um": hc50_iqr,
            }
        )
    return mic_rows, hc50_rows


def write_summary(
    rows: Sequence[Mapping[str, str]],
    *,
    mic_path: Path,
    hc50_path: Path,
) -> None:
    """Write the two publication-oriented summary CSV files."""

    mic_rows, hc50_rows = summarize_predictions(rows)
    mic_path.parent.mkdir(parents=True, exist_ok=True)
    with mic_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "method",
                "strain",
                "n_scored",
                "median_mic_um",
                "iqr_mic_um",
            ),
        )
        writer.writeheader()
        writer.writerows(mic_rows)
    with hc50_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "method",
                "n_scored",
                "median_hc50_um",
                "iqr_hc50_um",
            ),
        )
        writer.writeheader()
        writer.writerows(hc50_rows)


__all__ = ["summarize_predictions", "write_summary"]
