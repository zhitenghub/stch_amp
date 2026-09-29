"""Plot the length distribution of the experiment_16 final candidate set."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


EXPERIMENT = "experiment_16"


def main() -> None:
    root = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=root / "outputs/experiment_00")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "output")
    args = parser.parse_args()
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

    source = args.experiment_dir / "generation/final_harvest/final_harvest_candidates.csv"
    candidates = pd.read_csv(source)
    lengths = pd.to_numeric(candidates["length"], errors="raise")
    if lengths.empty:
        raise ValueError("Final candidate table is empty.")

    bins = range(int(lengths.min()), int(lengths.max()) + 2)
    weights = [100.0 / len(lengths)] * len(lengths)
    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    axis.hist(
        lengths,
        bins=bins,
        weights=weights,
        align="left",
        rwidth=0.84,
        color="#A56B45",
        edgecolor="white",
        linewidth=1.0,
    )
    axis.set(xlim=(int(lengths.min()) - 0.5, int(lengths.max()) + 0.5))
    axis.set_xlabel("Length (aa)", fontsize=16)
    axis.set_ylabel("Frequency (%)", fontsize=16)
    axis.tick_params(
        axis="both",
        direction="in",
        labelsize=12,
        length=6,
        width=1.5,
    )
    # axis.spines[["top", "right"]].set_visible(False)
    # axis.spines[["left", "bottom"]].set_linewidth(1.5)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.5)
    figure.tight_layout()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "tiff"):
        figure.savefig(
            output_dir / f"final_length_distribution.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)


if __name__ == "__main__":
    main()
