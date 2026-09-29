"""Plot species-resolved robust MIC pass rates across generation cycles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator


SPECIES_COLUMNS = {
    "E. coli": "robust_log10_MIC_Escherichia coli",
    "P. aeruginosa": "robust_log10_MIC_Pseudomonas aeruginosa",
    "S. aureus": "robust_log10_MIC_Staphylococcus aureus",
}
COLORS = ("#0072B2", "#D55E00", "#009E73")


def parse_args(root: Path) -> argparse.Namespace:
    """Parse experiment and output directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=root / "outputs" / "experiment_00")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "output")
    return parser.parse_args()


def load_rates(experiment_dir: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return per-cycle robust MIC pass rates for each bacterial species."""
    summary_path = experiment_dir / "generation" / "run_summary.json"
    with summary_path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    cycles: list[int] = []
    rates = {species: [] for species in SPECIES_COLUMNS}
    for item in summary["cycles"]:
        cycle = int(item["cycle"])
        source = experiment_dir / "intermediate" / "cycles" / f"cycle_{cycle:03d}" / "basic_candidates.csv"
        candidates = pd.read_csv(source, usecols=list(SPECIES_COLUMNS.values()))
        if candidates.empty:
            raise ValueError(f"Cycle {cycle} candidates are empty: {source}")
        cycles.append(cycle)
        for species, column in SPECIES_COLUMNS.items():
            values = pd.to_numeric(candidates[column], errors="raise")
            rates[species].append(float(values.le(1.0).mean() * 100.0))
    return np.asarray(cycles, dtype=int), {name: np.asarray(values) for name, values in rates.items()}


def main() -> None:
    """Create the species-resolved pass-rate figure."""
    root = Path(__file__).resolve().parents[4]
    args = parse_args(root)
    font_path = root / "Arial.ttf"
    font_manager.fontManager.addfont(str(font_path))
    font_family = font_manager.FontProperties(fname=str(font_path)).get_name()
    matplotlib.rcParams.update({"font.family": font_family, "pdf.fonttype": 42, "ps.fonttype": 42})
    cycles, rates = load_rates(args.experiment_dir)
    figure, axis = plt.subplots(figsize=(7.2, 4.5))
    smooth_cycles = np.linspace(cycles[0], cycles[-1], 500)
    for (species, values), color in zip(rates.items(), COLORS, strict=True):
        axis.plot(smooth_cycles, PchipInterpolator(cycles, values)(smooth_cycles), color=color, linewidth=2.0, label=species)
        axis.scatter(cycles, values, color=color, edgecolor="white", linewidth=0.8, s=35, zorder=3)
    axis.set(xlim=(-0.2, cycles[-1] + 0.2), ylim=(0, 25), xlabel="Iteration", ylabel="Predicted MIC pass rate (%)")
    axis.set_xticks(cycles[::2])
    axis.set_xticks(cycles, minor=True)
    axis.xaxis.label.set_fontsize(18)
    axis.yaxis.label.set_fontsize(18)
    axis.legend(frameon=False, fontsize=14, loc="upper left")
    axis.tick_params(axis="both", direction="in", labelsize=14, length=6, width=1.4)
    for spine in axis.spines.values():
        spine.set_linewidth(1.4)
    figure.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "tiff"):
        figure.savefig(args.output_dir / f"species_resolved_mic_pass_rates.{extension}", dpi=500, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
