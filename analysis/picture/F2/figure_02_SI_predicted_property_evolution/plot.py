"""Plot predicted MIC--HC50 objective evolution at six representative cycles."""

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
REQUIRED_COLUMNS = ("robust_broad_log10_mic", "robust_log10_hc50")


def parse_args(root: Path) -> argparse.Namespace:
    """Parse the experiment source and figure output locations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir", type=Path, default=root / "outputs" / "experiment_00",
        help="Experiment directory containing intermediate cycle outputs.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "output",
        help="Directory for the PDF and TIFF figure files.",
    )
    return parser.parse_args()


def load_cycle_values(experiment_dir: Path, cycle: int) -> tuple[np.ndarray, np.ndarray]:
    """Load target-centered, lower-is-better predicted objective values for one cycle."""
    source = experiment_dir / "intermediate" / "cycles" / f"cycle_{cycle:03d}" / "basic_candidates.csv"
    if not source.is_file():
        raise FileNotFoundError(f"Cycle {cycle} candidate file was not found: {source}")
    values = pd.read_csv(source, usecols=REQUIRED_COLUMNS)
    if values.empty:
        raise ValueError(f"Cycle {cycle} candidate file is empty: {source}")
    missing = set(REQUIRED_COLUMNS).difference(values.columns)
    if missing:
        raise ValueError(f"Cycle {cycle} candidate file is missing: {sorted(missing)}")
    mic_loss = values["robust_broad_log10_mic"].to_numpy(dtype=float) - 1.0
    hc50_loss = 2.0 - values["robust_log10_hc50"].to_numpy(dtype=float)
    return mic_loss, hc50_loss


def style_axis(axis: plt.Axes) -> None:
    """Apply the shared publication style to one small-multiple axis."""
    axis.tick_params(axis="both", direction="in", labelsize=13, length=5, width=1.2)
    for spine in axis.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.2)


def main() -> None:
    root = Path(__file__).resolve().parents[4]
    args = parse_args(root)
    font_path = root / "Arial.ttf"
    if not font_path.is_file():
        raise FileNotFoundError(f"Required Arial font was not found: {font_path}")
    font_family = font_manager.FontProperties(fname=str(font_path)).get_name()
    if font_family != "Arial":
        raise ValueError(f"Expected Arial in {font_path}; found {font_family!r}.")
    font_manager.fontManager.addfont(str(font_path))
    matplotlib.rcParams.update({"font.family": font_family, "pdf.fonttype": 42, "ps.fonttype": 42})

    cycle_values = {cycle: load_cycle_values(args.experiment_dir, cycle) for cycle in SELECTED_CYCLES}
    figure, axes = plt.subplots(2, 3, figsize=(10.2, 6.5), sharex=True, sharey=True)
    for axis, cycle in zip(axes.flat, SELECTED_CYCLES, strict=True):
        mic_loss, hc50_loss = cycle_values[cycle]
        axis.axvspan(-0.8, 0.0, ymin=0.0, ymax=0.39, color="#009E73", alpha=0.10)
        axis.hexbin(mic_loss, hc50_loss, gridsize=38, mincnt=1, cmap="Blues", linewidths=0)
        axis.axvline(0.0, color="#D55E00", linewidth=1.4, linestyle="--")
        axis.axhline(0.0, color="#D55E00", linewidth=1.4, linestyle="--")
        axis.set(xlim=(-0.8, 2.7), ylim=(-0.7, 1.1))
        axis.set_title(f"Iteration {cycle}", fontsize=16)
        style_axis(axis)

    figure.supxlabel(
        "Predicted log$_{10}$(MIC / 10 μM)",
        fontsize=16,
        y=0.04,
    )
    figure.supylabel(
        "Predicted log$_{10}$(100 μM / HC50)",
        fontsize=16,
        x=0.045,
    )
    figure.tight_layout(rect=(0.055, 0.055, 1.0, 0.96))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "tiff"):
        figure.savefig(args.output_dir / f"predicted_property_evolution.{extension}", dpi=500, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
