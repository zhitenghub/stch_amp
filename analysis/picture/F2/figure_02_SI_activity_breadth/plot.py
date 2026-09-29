"""Plot the evolution of predicted safe candidates by antimicrobial breadth."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SELECTED_CYCLES = (0, 6, 12, 18, 23, 28)
MIC_COLUMNS = (
    "robust_log10_MIC_Escherichia coli",
    "robust_log10_MIC_Pseudomonas aeruginosa",
    "robust_log10_MIC_Staphylococcus aureus",
)
HC50_COLUMN = "robust_log10_hc50"
COLORS = ("#9ECAE1", "#4292C6", "#08519C")


def parse_args(root: Path) -> argparse.Namespace:
    """Parse experiment and output directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=root / "outputs" / "experiment_00",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
    )
    return parser.parse_args()


def load_breadth_counts(experiment_dir: Path) -> np.ndarray:
    """Return safe candidate counts active against exactly one, two, or three species."""
    counts: list[list[int]] = []
    required_columns = [*MIC_COLUMNS, HC50_COLUMN]
    for cycle in SELECTED_CYCLES:
        source = (
            experiment_dir
            / "intermediate"
            / "cycles"
            / f"cycle_{cycle:03d}"
            / "basic_candidates.csv"
        )
        if not source.is_file():
            raise FileNotFoundError(f"Cycle {cycle} candidates were not found: {source}")
        candidates = pd.read_csv(source, usecols=required_columns)
        if candidates.empty:
            raise ValueError(f"Cycle {cycle} candidates are empty: {source}")
        mic_values = candidates.loc[:, MIC_COLUMNS].apply(
            pd.to_numeric,
            errors="raise",
        )
        hc50_values = pd.to_numeric(candidates[HC50_COLUMN], errors="raise")
        species_passed = mic_values.le(1.0).sum(axis="columns")
        safe = hc50_values.ge(2.0)
        counts.append(
            [
                int(((species_passed == breadth) & safe).sum())
                for breadth in (1, 2, 3)
            ]
        )
    return np.asarray(counts, dtype=int)


def main() -> None:
    """Create the predicted activity-breadth evolution figure."""
    root = Path(__file__).resolve().parents[4]
    args = parse_args(root)
    font_path = root / "Arial.ttf"
    if not font_path.is_file():
        raise FileNotFoundError(f"Required Arial font was not found: {font_path}")
    font_manager.fontManager.addfont(str(font_path))
    font_family = font_manager.FontProperties(fname=str(font_path)).get_name()
    if font_family != "Arial":
        raise ValueError(f"Expected Arial in {font_path}; found {font_family!r}.")
    matplotlib.rcParams.update(
        {"font.family": font_family, "pdf.fonttype": 42, "ps.fonttype": 42}
    )

    counts = load_breadth_counts(args.experiment_dir)
    totals = counts.sum(axis=1)
    positions = np.arange(len(SELECTED_CYCLES))
    figure, axis = plt.subplots(figsize=(7.6, 5.0))
    bottoms = np.zeros(len(SELECTED_CYCLES), dtype=int)
    labels = (
        "Active against 1 species",
        "Active against 2 species",
        "Active against all 3 species",
    )
    for index, (label, color) in enumerate(zip(labels, COLORS, strict=True)):
        values = counts[:, index]
        bars = axis.bar(
            positions,
            values,
            bottom=bottoms,
            width=0.68,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            label=label,
        )
        axis.bar_label(
            bars,
            labels=[str(value) if value >= 20 else "" for value in values],
            label_type="center",
            color="white" if index == 2 else "black",
            fontsize=12,
        )
        bottoms += values
    for position, total in zip(positions, totals, strict=True):
        axis.text(
            position,
            total + 10,
            str(total),
            ha="center",
            va="bottom",
            fontsize=12,
        )
    axis.set(
        xticks=positions,
        xticklabels=[str(cycle) for cycle in SELECTED_CYCLES],
        ylim=(0, max(totals) * 1.16),
        xlabel="Iteration",
        ylabel="Predicted safe and active candidates",
    )
    axis.xaxis.label.set_fontsize(18)
    axis.yaxis.label.set_fontsize(18)
    axis.legend(frameon=False, fontsize=14, loc="upper left")
    axis.tick_params(
        axis="both",
        direction="in",
        labelsize=14,
        length=6,
        width=1.4,
    )
    for spine in axis.spines.values():
        spine.set_linewidth(1.4)
    axis.text(
        0.98,
        0.04,
        "MIC ≤ 10 μM; HC50 ≥ 100 μM",
        transform=axis.transAxes,
        ha="right",
        fontsize=12,
    )
    figure.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "tiff"):
        figure.savefig(
            args.output_dir / f"activity_breadth_evolution.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)


if __name__ == "__main__":
    main()
