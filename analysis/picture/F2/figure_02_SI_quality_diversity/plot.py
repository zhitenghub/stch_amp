"""Plot predicted quality against sampled sequence diversity over iterations."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MIC_COLUMNS = (
    "robust_log10_MIC_Escherichia coli",
    "robust_log10_MIC_Pseudomonas aeruginosa",
    "robust_log10_MIC_Staphylococcus aureus",
)
HC50_COLUMN = "robust_log10_hc50"
SELECTED_CYCLES = frozenset((0, 6, 12, 18, 23, 28))
PAIR_COUNT = 2_000
BOOTSTRAP_REPLICATES = 1_000
RANDOM_SEED = 2029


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


def normalized_edit_distance(first: str, second: str) -> float:
    """Return Levenshtein distance divided by the longer sequence length."""
    if not first or not second:
        raise ValueError("Sequences must be non-empty.")
    if len(first) < len(second):
        first, second = second, first
    previous = list(range(len(second) + 1))
    for first_index, first_residue in enumerate(first, start=1):
        current = [first_index]
        for second_index, second_residue in enumerate(second, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[second_index] + 1,
                    previous[second_index - 1]
                    + (first_residue != second_residue),
                )
            )
        previous = current
    return previous[-1] / max(len(first), len(second))


def sample_distances(sequences: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample distinct sequence pairs and return normalized edit distances."""
    if len(sequences) < 2:
        raise ValueError("At least two sequences are required for diversity estimation.")
    pairs: list[tuple[int, int]] = []
    while len(pairs) < PAIR_COUNT:
        proposed = rng.integers(0, len(sequences), size=(PAIR_COUNT, 2))
        pairs.extend(
            (int(first), int(second))
            for first, second in proposed
            if first != second
        )
    return np.asarray(
        [
            normalized_edit_distance(sequences[first], sequences[second])
            for first, second in pairs[:PAIR_COUNT]
        ],
        dtype=float,
    )


def bootstrap_interval(
    values: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Return a percentile bootstrap interval for the sampled-pair mean."""
    means = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for index in range(BOOTSTRAP_REPLICATES):
        sample_indices = rng.integers(0, len(values), size=len(values))
        means[index] = values[sample_indices].mean()
    lower, upper = np.quantile(means, (0.025, 0.975))
    return float(lower), float(upper)


def load_cycle_metrics(
    experiment_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cycles, predicted pass rates, diversity means, and intervals."""
    cycle_root = experiment_dir / "intermediate" / "cycles"
    cycle_dirs = sorted(cycle_root.glob("cycle_[0-9][0-9][0-9]"))
    if not cycle_dirs:
        raise FileNotFoundError(f"No completed cycle directories were found: {cycle_root}")

    cycles: list[int] = []
    pass_rates: list[float] = []
    diversity_means: list[float] = []
    diversity_intervals: list[tuple[float, float]] = []
    required_columns = ["sequence", *MIC_COLUMNS, HC50_COLUMN]
    rng = np.random.default_rng(RANDOM_SEED)
    for cycle_dir in cycle_dirs:
        source = cycle_dir / "basic_candidates.csv"
        if not source.is_file():
            continue
        candidates = pd.read_csv(source, usecols=required_columns)
        if candidates.empty:
            raise ValueError(f"Candidate table is empty: {source}")
        sequences = candidates["sequence"].dropna().astype(str).to_numpy()
        distances = sample_distances(sequences, rng)
        interval = bootstrap_interval(distances, rng)

        mic_values = candidates.loc[:, MIC_COLUMNS].apply(
            pd.to_numeric,
            errors="raise",
        )
        hc50_values = pd.to_numeric(candidates[HC50_COLUMN], errors="raise")
        predicted_pass = mic_values.le(1.0).any(axis="columns") & hc50_values.ge(2.0)

        cycles.append(int(cycle_dir.name.removeprefix("cycle_")))
        pass_rates.append(float(predicted_pass.mean() * 100.0))
        diversity_means.append(float(distances.mean()))
        diversity_intervals.append(interval)

    intervals = np.asarray(diversity_intervals, dtype=float)
    return (
        np.asarray(cycles, dtype=int),
        np.asarray(pass_rates, dtype=float),
        np.asarray(diversity_means, dtype=float),
        intervals,
    )


def main() -> None:
    """Create the quality-diversity trajectory figure."""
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

    cycles, pass_rates, diversity, intervals = load_cycle_metrics(
        args.experiment_dir
    )
    lower_errors = diversity - intervals[:, 0]
    upper_errors = intervals[:, 1] - diversity

    figure, axis = plt.subplots(figsize=(7.2, 5.2))
    axis.plot(diversity, pass_rates, color="#A7A7A7", linewidth=1.4, zorder=1)
    axis.errorbar(
        diversity,
        pass_rates,
        xerr=np.vstack((lower_errors, upper_errors)),
        fmt="none",
        ecolor="#BDBDBD",
        elinewidth=1.0,
        capsize=2.5,
        zorder=1,
    )
    points = axis.scatter(
        diversity,
        pass_rates,
        c=cycles,
        cmap="viridis",
        s=58,
        edgecolor="white",
        linewidth=0.7,
        zorder=2,
    )
    offsets = {
        0: (7, 5),
        6: (7, 5),
        12: (7, 5),
        18: (7, -15),
        23: (7, 6),
        28: (-48, -15),
    }
    for cycle, x_value, y_value in zip(cycles, diversity, pass_rates, strict=True):
        if cycle not in SELECTED_CYCLES:
            continue
        axis.annotate(
            str(cycle),
            (x_value, y_value),
            xytext=offsets[int(cycle)],
            textcoords="offset points",
            fontsize=12,
        )

    axis.set_xlabel("Mean normalized edit distance", fontsize=18)
    axis.set_ylabel("Predicted pass rate (%)", fontsize=18)
    axis.tick_params(
        axis="both",
        direction="in",
        labelsize=14,
        length=6,
        width=1.4,
    )
    for spine in axis.spines.values():
        spine.set_linewidth(1.4)
    colorbar = figure.colorbar(points, ax=axis, pad=0.025)
    colorbar.set_label("Iteration", fontsize=18)
    colorbar.ax.tick_params(labelsize=14, direction="in")
    axis.text(
        0.98,
        0.05,
        "MIC ≤ 10 μM for any species; HC50 ≥ 100 μM",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=12,
    )
    figure.tight_layout()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "tiff"):
        figure.savefig(
            args.output_dir / f"quality_diversity_trajectory.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)


if __name__ == "__main__":
    main()
