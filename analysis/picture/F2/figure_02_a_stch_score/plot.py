"""Plot the fixed-sample smooth Tchebycheff trajectory for experiment_16."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator


EXPERIMENT = "experiment_16"


def parse_args(root: Path) -> argparse.Namespace:
    """Parse input and output locations for a trajectory figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=root / "versions/baseline/outputs" / EXPERIMENT,
        help="Experiment directory containing generation/run_summary.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
        help="Directory for the PDF and TIFF figure files.",
    )
    return parser.parse_args()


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
    matplotlib.rcParams.update(
        {
            "font.family": font_family,
            "font.sans-serif": [font_family],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    source = args.experiment_dir / "generation" / "run_summary.json"
    if not source.is_file():
        raise FileNotFoundError(f"Experiment summary was not found: {source}")
    with source.open(encoding="utf-8") as handle:
        summary = json.load(handle)

    cycles = np.asarray([item["cycle"] for item in summary["cycles"]], dtype=int)
    losses = np.asarray(
        [
            item["stopping"]["metrics"]["current_tchebycheff_loss"]
            for item in summary["cycles"]
        ],
        dtype=float,
    )
    if len(cycles) < 2 or np.any(np.diff(cycles) <= 0):
        raise ValueError("At least two strictly increasing cycles are required.")

    smooth_cycles = np.linspace(cycles[0], cycles[-1], 500)
    smooth_losses = PchipInterpolator(cycles, losses)(smooth_cycles)

    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    axis.plot(smooth_cycles, smooth_losses, color="#5B2A86", linewidth=2.0)
    axis.scatter(
        cycles,
        losses,
        color="#5B2A86",
        edgecolor="white",
        linewidth=1.0,
        s=45,
        zorder=3,
    )
    axis.set(xlim=(-0.2, cycles[-1] + 0.2))
    axis.set_xlabel("Iteration", fontsize=18)
    axis.set_ylabel("STCH score", fontsize=18)
    axis.set_xticks(cycles[::2])
    axis.set_xticks(cycles, minor=True)
    axis.tick_params(
        axis="both",
        direction="in",
        labelsize=14,
        length=6,
        width=1.5,
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.5)
    figure.tight_layout()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "tiff"):
        figure.savefig(
            output_dir / f"tchebycheff_trajectory.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)


if __name__ == "__main__":
    main()
