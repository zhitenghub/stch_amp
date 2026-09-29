"""Plot predicted pass rates when at least one bacterial species meets the MIC target."""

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


ANY_SPECIES_MIC_COLUMNS = (
    "robust_log10_MIC_Escherichia coli",
    "robust_log10_MIC_Pseudomonas aeruginosa",
    "robust_log10_MIC_Staphylococcus aureus",
)
HC50_COLUMN = "robust_log10_hc50"


def parse_args(root: Path) -> argparse.Namespace:
    """Parse the experiment source and figure output locations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=root / "outputs" / "experiment_00",
        help="Experiment directory containing intermediate and generation outputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
        help="Directory for the PDF and TIFF figure files.",
    )
    return parser.parse_args()


def load_thresholds(experiment_dir: Path) -> tuple[float, float]:
    """Return configured MIC and HC50 targets in micromolar."""
    source = experiment_dir / "intermediate" / "resolved_config.json"
    if not source.is_file():
        raise FileNotFoundError(f"Resolved experiment configuration was not found: {source}")
    with source.open(encoding="utf-8") as handle:
        config = json.load(handle)
    objectives = config["predictor"]["robust_objectives"]
    return float(objectives["mic_target_um"]), float(objectives["hc50_target_um"])


def load_any_species_predicted_rates(
    experiment_dir: Path,
    mic_target_um: float,
    hc50_target_um: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return rates when any of three robust MIC predictions meets the target."""
    summary_path = experiment_dir / "generation" / "run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Experiment summary was not found: {summary_path}")
    with summary_path.open(encoding="utf-8") as handle:
        summary = json.load(handle)

    cycles: list[int] = []
    mic_rates: list[float] = []
    hc50_rates: list[float] = []
    dual_rates: list[float] = []
    mic_threshold = np.log10(mic_target_um)
    hc50_threshold = np.log10(hc50_target_um)
    for item in summary["cycles"]:
        cycle = int(item["cycle"])
        candidates_path = (
            experiment_dir
            / "intermediate"
            / "cycles"
            / f"cycle_{cycle:03d}"
            / "basic_candidates.csv"
        )
        if not candidates_path.is_file():
            raise FileNotFoundError(f"Cycle {cycle} candidates were not found: {candidates_path}")
        columns = set(pd.read_csv(candidates_path, nrows=0).columns)
        required_columns = set(ANY_SPECIES_MIC_COLUMNS) | {HC50_COLUMN}
        missing_columns = required_columns.difference(columns)
        if missing_columns:
            raise ValueError(
                f"Cycle {cycle} candidates are missing: {sorted(missing_columns)}."
            )
        candidates = pd.read_csv(candidates_path, usecols=list(required_columns))
        if candidates.empty:
            raise ValueError(f"Cycle {cycle} candidates are empty: {candidates_path}")
        mic_values = candidates.loc[:, ANY_SPECIES_MIC_COLUMNS].apply(
            pd.to_numeric,
            errors="raise",
        )
        hc50_values = pd.to_numeric(candidates[HC50_COLUMN], errors="raise")
        mic_pass = mic_values.le(mic_threshold).any(axis="columns")
        hc50_pass = hc50_values >= hc50_threshold
        cycles.append(cycle)
        mic_rates.append(float(mic_pass.mean() * 100.0))
        hc50_rates.append(float(hc50_pass.mean() * 100.0))
        dual_rates.append(float((mic_pass & hc50_pass).mean() * 100.0))

    cycle_values = np.asarray(cycles, dtype=int)
    if len(cycle_values) < 2 or np.any(np.diff(cycle_values) <= 0):
        raise ValueError("At least two strictly increasing iterations are required.")
    return (
        cycle_values,
        np.asarray(mic_rates, dtype=float),
        np.asarray(hc50_rates, dtype=float),
        np.asarray(dual_rates, dtype=float),
    )


def plot_series(
    axis: plt.Axes,
    iterations: np.ndarray,
    rates: np.ndarray,
    color: str,
    label: str,
) -> None:
    """Draw a PCHIP-smoothed rate series and its observed cycle values."""
    smooth_iterations = np.linspace(iterations[0], iterations[-1], 500)
    smooth_rates = PchipInterpolator(iterations, rates)(smooth_iterations)
    axis.plot(smooth_iterations, smooth_rates, color=color, label=label, linewidth=2.0)
    axis.scatter(
        iterations,
        rates,
        color=color,
        edgecolor="white",
        linewidth=1.0,
        s=45,
        zorder=3,
    )


def style_axis(axis: plt.Axes) -> None:
    """Apply the shared publication style to a trajectory axis."""
    axis.tick_params(
        axis="both", direction="in", labelsize=14, length=6, width=1.5,
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.5)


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

    mic_target, hc50_target = load_thresholds(args.experiment_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (
        iterations,
        mic_rates,
        hc50_rates,
        dual_rates,
    ) = load_any_species_predicted_rates(
        args.experiment_dir,
        mic_target,
        hc50_target,
    )
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    plot_series(
        axis,
        iterations,
        mic_rates,
        "#0072B2",
        "MIC (≤10 μM)",
    )
    plot_series(
        axis,
        iterations,
        hc50_rates,
        "#009E73",
        "HC50 (≥100 μM)",
    )
    plot_series(
        axis,
        iterations,
        dual_rates,
        "#D55E00",
        "MIC + HC50",
    )
    axis.set(
        xlim=(-0.2, iterations[-1] + 0.2),
        ylim=(0, 50),
        xlabel="Iteration",
        ylabel="Pass rate (%)",
    )
    axis.set_xticks(iterations[::2])
    axis.set_xticks(iterations, minor=True)
    axis.xaxis.label.set_fontsize(18)
    axis.yaxis.label.set_fontsize(18)
    axis.legend(frameon=False, loc="upper left", fontsize=14)
    style_axis(axis)
    figure.tight_layout()
    for extension in ("pdf", "tiff"):
        figure.savefig(
            args.output_dir / f"any_species_predicted_pass_rates.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)


if __name__ == "__main__":
    main()
