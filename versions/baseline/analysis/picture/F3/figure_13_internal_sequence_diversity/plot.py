"""Plot within-cohort nearest-neighbor distance across experiment_16."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[6]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from versions.baseline.analysis.picture.diversity_trajectory_common import (  # noqa: E402
    AXIS_LABEL_SIZE,
    FRAME_LINE_WIDTH,
    LEGEND_SIZE,
    RAW_COLOR,
    RESAMPLING_REPEATS,
    SAMPLE_SIZE,
    SELECTED_COLOR,
    TICK_LABEL_SIZE,
    configure_font,
    estimate_resampled_diversity,
    project_root,
    style_axis,
)


def _summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize resampling medians with 95% empirical intervals."""

    grouped = results.groupby(["iteration", "stage"], sort=True)[
        "median_nearest_neighbor_distance"
    ]
    summary = grouped.agg(
        estimate="median",
        lower=lambda values: np.quantile(values, 0.025),
        upper=lambda values: np.quantile(values, 0.975),
    )
    return summary.reset_index()


def _summarize_raw_cluster_ratio(
    results: pd.DataFrame,
    *,
    cluster_column: str,
) -> pd.DataFrame:
    """Summarize one cluster-ratio threshold for raw Decoder outputs."""

    if cluster_column not in {"cluster_ratio_40", "cluster_ratio_50"}:
        raise ValueError(f"Unsupported cluster-ratio column: {cluster_column}")
    raw_results = results.loc[results["stage"] == "Raw outputs"]
    grouped = raw_results.groupby("iteration", sort=True)[cluster_column]
    summary = grouped.agg(
        estimate="median",
        lower=lambda values: np.quantile(values, 0.025),
        upper=lambda values: np.quantile(values, 0.975),
    )
    return summary.reset_index()


def _plot_raw_dual_axis(
    distance_summary: pd.DataFrame,
    cluster_summary: pd.DataFrame,
    output_dir: Path,
    *,
    output_stem: str,
    output_extensions: tuple[str, ...],
) -> None:
    """Plot raw-output distance and cluster retention on paired y-axes."""

    raw_distance = distance_summary.loc[
        distance_summary["stage"] == "Raw outputs"
    ]
    x = raw_distance["iteration"].to_numpy(dtype=float)
    distance = raw_distance["estimate"].to_numpy(dtype=float)
    distance_lower = raw_distance["lower"].to_numpy(dtype=float)
    distance_upper = raw_distance["upper"].to_numpy(dtype=float)
    cluster = cluster_summary["estimate"].to_numpy(dtype=float)
    cluster_lower = cluster_summary["lower"].to_numpy(dtype=float)
    cluster_upper = cluster_summary["upper"].to_numpy(dtype=float)

    figure, left_axis = plt.subplots(figsize=(7.2, 4.6))
    right_axis = left_axis.twinx()
    left_axis.fill_between(
        x,
        distance_lower,
        distance_upper,
        color=RAW_COLOR,
        alpha=0.16,
        linewidth=0,
    )
    distance_line = left_axis.plot(
        x,
        distance,
        color=RAW_COLOR,
        marker="o",
        markersize=5,
        linewidth=2.0,
        label="Nearest-neighbor NED",
    )[0]
    right_axis.fill_between(
        x,
        cluster_lower,
        cluster_upper,
        color=SELECTED_COLOR,
        alpha=0.16,
        linewidth=0,
    )
    cluster_line = right_axis.plot(
        x,
        cluster,
        color=SELECTED_COLOR,
        marker="s",
        markersize=5,
        linewidth=2.0,
        label="Cluster ratio",
    )[0]

    left_axis.set_xlabel("Iteration", fontsize=AXIS_LABEL_SIZE)
    left_axis.set_ylabel(
        "Nearest-neighbor NED",
        color=RAW_COLOR,
        fontsize=AXIS_LABEL_SIZE,
    )
    right_axis.set_ylabel(
        "Cluster ratio",
        color=SELECTED_COLOR,
        fontsize=AXIS_LABEL_SIZE,
    )
    left_axis.set_xticks(range(20))
    left_axis.set_xlim(-0.2, 19.2)
    y_ticks = np.arange(0.0, 1.01, 0.2)
    for axis in (left_axis, right_axis):
        axis.set_yticks(y_ticks)
        axis.set_ylim(0.0, 1.04)
    style_axis(left_axis)
    left_axis.tick_params(axis="y", colors=RAW_COLOR)
    right_axis.tick_params(
        axis="y",
        colors=SELECTED_COLOR,
        direction="in",
        labelsize=TICK_LABEL_SIZE,
        length=6,
        width=FRAME_LINE_WIDTH,
    )
    for spine in left_axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(FRAME_LINE_WIDTH)
    for name, spine in right_axis.spines.items():
        spine.set_visible(name == "right")
        if name == "right":
            spine.set_color("black")
            spine.set_linewidth(FRAME_LINE_WIDTH)
    left_axis.legend(
        handles=[distance_line, cluster_line],
        frameon=False,
        fontsize=LEGEND_SIZE,
        loc="lower left",
    )
    figure.tight_layout()
    for extension in output_extensions:
        figure.savefig(
            output_dir / f"{output_stem}.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)


def main() -> None:
    root = project_root()
    configure_font(root)
    estimates = estimate_resampled_diversity(root)
    results = pd.DataFrame.from_records(asdict(item) for item in estimates)
    summary = _summarize(results)

    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    series = (
        ("Raw outputs", "Pre-selection", RAW_COLOR, "o"),
        ("Selected", "Post-selection", SELECTED_COLOR, "s"),
    )
    for stage, label, color, marker in series:
        stage_summary = summary.loc[summary["stage"] == stage]
        x = stage_summary["iteration"].to_numpy(dtype=float)
        estimate = stage_summary["estimate"].to_numpy(dtype=float)
        lower = stage_summary["lower"].to_numpy(dtype=float)
        upper = stage_summary["upper"].to_numpy(dtype=float)
        axis.fill_between(x, lower, upper, color=color, alpha=0.16, linewidth=0)
        axis.plot(
            x,
            estimate,
            color=color,
            marker=marker,
            markersize=5,
            linewidth=2.0,
            label=label,
        )
    axis.set_xlabel("Iteration", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Nearest-neighbor NED", fontsize=AXIS_LABEL_SIZE)
    axis.set_xticks(range(20))
    axis.set_xlim(-0.2, 19.2)
    axis.set_ylim(0.0, 1.0)
    style_axis(axis)
    axis.legend(frameon=False, fontsize=LEGEND_SIZE, loc="lower left")
    figure.tight_layout()
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.5)
    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(exist_ok=True)
    results.to_csv(output_dir / "internal_sequence_diversity_resamples.csv", index=False)
    summary.assign(
        sample_size=SAMPLE_SIZE,
        repeats=RESAMPLING_REPEATS,
    ).to_csv(output_dir / "internal_sequence_diversity_summary.csv", index=False)
    for extension in ("pdf", "tiff"):
        figure.savefig(
            output_dir / f"internal_sequence_diversity.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)
    cluster_summary_50 = _summarize_raw_cluster_ratio(
        results,
        cluster_column="cluster_ratio_50",
    )
    _plot_raw_dual_axis(
        summary,
        cluster_summary_50,
        output_dir,
        output_stem="raw_sequence_diversity_trajectory",
        output_extensions=("pdf", "tiff"),
    )
    cluster_summary_40 = _summarize_raw_cluster_ratio(
        results,
        cluster_column="cluster_ratio_40",
    )
    _plot_raw_dual_axis(
        summary,
        cluster_summary_40,
        output_dir,
        output_stem="raw_sequence_diversity_trajectory_40",
        output_extensions=("pdf", "png", "tiff"),
    )


if __name__ == "__main__":
    main()
