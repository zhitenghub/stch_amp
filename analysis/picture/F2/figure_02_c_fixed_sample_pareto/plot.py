"""Plot fixed-input Pareto fronts and hypervolume across generation cycles."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
from matplotlib import font_manager
from matplotlib.patches import Rectangle

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SELECTED_CYCLES = (0, 6, 12, 18, 23, 28)
REQUIRED_COLUMNS = ("robust_broad_log10_mic", "robust_log10_hc50")
REFERENCE_POINT = (3.0, 1.5)
X_LIMITS = (-0.8, 2.8)
Y_LIMITS = (-0.8, 1.2)


def parse_args(root: Path) -> argparse.Namespace:
    """Parse experiment and output directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=root / "outputs" / "experiment_00")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "output")
    return parser.parse_args()


def load_fixed_scores(experiment_dir: Path, cycle: int) -> pd.DataFrame:
    """Load robust fixed-input predictions for one generation cycle."""
    source = experiment_dir / "intermediate" / "cycles" / f"cycle_{cycle:03d}" / "vae_fixed_scores.csv"
    if not source.is_file():
        raise FileNotFoundError(f"Cycle {cycle} fixed scores were not found: {source}")
    available = set(pd.read_csv(source, nrows=0).columns)
    missing = set(REQUIRED_COLUMNS).difference(available)
    if missing:
        raise ValueError(f"Cycle {cycle} fixed scores are missing: {sorted(missing)}")
    scores = pd.read_csv(source, usecols=list(REQUIRED_COLUMNS))
    if scores.empty:
        raise ValueError(f"Cycle {cycle} fixed scores are empty: {source}")
    return scores


def target_coordinates(scores: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return lower-is-better robust MIC and HC50 coordinates at strict targets."""
    mic = pd.to_numeric(scores["robust_broad_log10_mic"], errors="raise").to_numpy(dtype=float)
    hc50 = pd.to_numeric(scores["robust_log10_hc50"], errors="raise").to_numpy(dtype=float)
    return mic - 1.0, 2.0 - hc50


def pareto_front(x_values: np.ndarray, y_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a non-dominated front for two minimization objectives."""
    best_y = np.inf
    indices: list[int] = []
    for index in np.argsort(x_values):
        if y_values[index] < best_y:
            indices.append(int(index))
            best_y = y_values[index]
    front_indices = np.asarray(indices, dtype=int)
    return x_values[front_indices], y_values[front_indices]


def hypervolume_2d(x_values: np.ndarray, y_values: np.ndarray) -> float:
    """Compute dominated two-dimensional area using the shared reference point."""
    reference_x, reference_y = REFERENCE_POINT
    eligible = (x_values < reference_x) & (y_values < reference_y)
    front_x, front_y = pareto_front(x_values[eligible], y_values[eligible])
    previous_y = reference_y
    volume = 0.0
    for x_value, y_value in zip(front_x, front_y, strict=True):
        volume += (reference_x - x_value) * (previous_y - y_value)
        previous_y = y_value
    return volume


def style_axis(axis: plt.Axes) -> None:
    """Apply the shared publication style."""
    axis.tick_params(axis="both", direction="in", labelsize=14, length=6, width=1.4)
    for spine in axis.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.4)


def main() -> None:
    """Create one Pareto-front figure with HV values in its legend."""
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

    score_by_cycle = {
        cycle: load_fixed_scores(args.experiment_dir, cycle)
        for cycle in SELECTED_CYCLES
    }
    figure, axis = plt.subplots(figsize=(8.0, 5.8))
    colors = plt.cm.viridis(np.linspace(0.12, 0.92, len(SELECTED_CYCLES)))
    for cycle, color in zip(SELECTED_CYCLES, colors, strict=True):
        x_values, y_values = target_coordinates(score_by_cycle[cycle])
        front_x, front_y = pareto_front(x_values, y_values)
        volume = hypervolume_2d(x_values, y_values)
        axis.plot(front_x, front_y, color=color, linewidth=3.0, label=f"Iteration {cycle} (HV={volume:.2f})")
    axis.add_patch(Rectangle((-0.8, -0.8), 0.8, 0.8, facecolor="#009E73", alpha=0.12, edgecolor="none"))
    axis.axvline(0.0, color="#D55E00", linewidth=1.2, linestyle="--")
    axis.axhline(0.0, color="#D55E00", linewidth=1.2, linestyle="--")
    axis.set(
        xlim=X_LIMITS,
        ylim=Y_LIMITS,
        xlabel=r"$D_{\mathrm{MIC}}$",
        ylabel=r"$D_{\mathrm{HC50}}$",
    )
    axis.xaxis.label.set_fontsize(18)
    axis.yaxis.label.set_fontsize(18)
    axis.legend(frameon=False, fontsize=14, loc="upper right")
    style_axis(axis)
    figure.tight_layout()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "tiff"):
        figure.savefig(args.output_dir / f"fixed_sample_pareto_hypervolume.{extension}", dpi=500, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
