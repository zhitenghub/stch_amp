"""Plot sequence-cluster retention across experiment_16 iterations."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[6]
DISPLAYED_IDENTITY_THRESHOLDS = (0.50, 0.40)
PROFILE_IDENTITY_THRESHOLDS = tuple(np.arange(0.30, 0.91, 0.05))
PROFILE_RANDOM_SEED = 20260903
EXPECTED_REAL_AMP_COUNT = 14_670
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
    configure_font,
    estimate_resampled_diversity,
    greedy_cluster_ratio,
    iter_cycle_cohorts,
    pairwise_distance_matrix,
    project_root,
    style_axis,
)


REAL_AMP_COLOR = "#999999"


def _summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Convert the two identity columns to summarized long-form records."""

    long_results = results.melt(
        id_vars=["iteration", "stage", "repeat"],
        value_vars=["cluster_ratio_40", "cluster_ratio_50"],
        var_name="identity_column",
        value_name="cluster_ratio",
    )
    long_results["identity_threshold"] = long_results["identity_column"].map(
        {"cluster_ratio_40": 0.40, "cluster_ratio_50": 0.50}
    )
    grouped = long_results.groupby(
        ["iteration", "stage", "identity_threshold"], sort=True
    )["cluster_ratio"]
    summary = grouped.agg(
        estimate="median",
        lower=lambda values: np.quantile(values, 0.025),
        upper=lambda values: np.quantile(values, 0.975),
    )
    return summary.reset_index()


def _load_or_estimate(root: Path) -> pd.DataFrame:
    """Reuse the identical Figure 13 resamples when available."""

    shared_results = (
        root
        / "versions/baseline/analysis/picture"
        / "figure_13_internal_sequence_diversity"
        / "output"
        / "internal_sequence_diversity_resamples.csv"
    )
    if shared_results.is_file():
        results = pd.read_csv(shared_results)
        expected_columns = {
            "iteration",
            "stage",
            "repeat",
            "cluster_ratio_40",
            "cluster_ratio_50",
        }
        missing_columns = expected_columns.difference(results.columns)
        if missing_columns:
            raise ValueError(
                f"Shared resampling table is missing: {sorted(missing_columns)}"
            )
        return results
    estimates = estimate_resampled_diversity(root)
    return pd.DataFrame.from_records(asdict(item) for item in estimates)


def _style_cluster_axis(axis: matplotlib.axes.Axes) -> None:
    """Apply the Figure 14 axis style with a complete black frame."""

    style_axis(axis)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(FRAME_LINE_WIDTH)


def _load_real_amp_sequences(root: Path) -> tuple[str, ...]:
    """Load the filtered and deduplicated real-AMP reference cohort."""

    source = (
        root
        / "versions/baseline/analysis/compare"
        / "results"
        / "physicochemical"
        / "output"
        / "experiment_16"
        / "real_amp_values.csv"
    )
    values = pd.read_csv(source, usecols=["source", "sequence", "length"])
    reference = values.loc[values["source"] == "real-AMP"].copy()
    if len(reference) != EXPECTED_REAL_AMP_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_REAL_AMP_COUNT:,} real-AMP sequences; "
            f"found {len(reference):,}."
        )
    reference["sequence"] = reference["sequence"].astype(str)
    reference["length"] = pd.to_numeric(
        reference["length"], errors="raise"
    ).astype(int)
    if reference["sequence"].duplicated().any():
        raise ValueError("real-AMP contains duplicate sequences.")
    if reference["sequence"].str.len().ne(reference["length"]).any():
        raise ValueError("real-AMP contains inconsistent sequence lengths.")
    return tuple(reference["sequence"])


def _sample_length_matched_reference(
    raw_sample: list[str],
    reference_by_length: dict[int, tuple[str, ...]],
    generator: np.random.Generator,
) -> list[str]:
    """Sample real-AMP sequences with the same length counts as raw outputs."""

    reference_sample: list[str] = []
    for length, target_count in sorted(Counter(map(len, raw_sample)).items()):
        reference_group = reference_by_length.get(length, ())
        if len(reference_group) < target_count:
            raise ValueError(
                f"Length {length} requires {target_count} reference sequences; "
                f"only {len(reference_group)} are available."
            )
        indices = generator.choice(
            len(reference_group), size=target_count, replace=False
        )
        reference_sample.extend(reference_group[index] for index in indices)
    generator.shuffle(reference_sample)
    return reference_sample


def _estimate_raw_profile(root: Path) -> pd.DataFrame:
    """Estimate final-iteration cluster retention across identity thresholds."""

    final_cohort = list(iter_cycle_cohorts(root))[-1]
    if final_cohort.iteration != 19:
        raise ValueError(
            f"Expected final iteration 19; found {final_cohort.iteration}."
        )
    reference_sequences = _load_real_amp_sequences(root)
    reference_by_length: dict[int, list[str]] = {}
    for sequence in reference_sequences:
        reference_by_length.setdefault(len(sequence), []).append(sequence)
    immutable_reference = {
        length: tuple(sequences)
        for length, sequences in reference_by_length.items()
    }

    records: list[dict[str, object]] = []
    for repeat in range(RESAMPLING_REPEATS):
        generator = np.random.default_rng(PROFILE_RANDOM_SEED + repeat)
        raw_indices = generator.choice(
            len(final_cohort.raw_sequences), size=SAMPLE_SIZE, replace=False
        )
        raw_sample = [final_cohort.raw_sequences[index] for index in raw_indices]
        reference_sample = _sample_length_matched_reference(
            raw_sample,
            immutable_reference,
            generator,
        )
        for cohort, sequences in (
            ("SCTH-AMP", raw_sample),
            ("real-AMP", reference_sample),
        ):
            distances = pairwise_distance_matrix(sequences)
            for identity_threshold in PROFILE_IDENTITY_THRESHOLDS:
                records.append(
                    {
                        "cohort": cohort,
                        "repeat": repeat,
                        "identity_threshold": identity_threshold,
                        "cluster_ratio": greedy_cluster_ratio(
                            distances,
                            identity_threshold=identity_threshold,
                        ),
                    }
                )
    return pd.DataFrame.from_records(records)


def _summarize_raw_profile(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize multi-threshold profile estimates and empirical intervals."""

    grouped = results.groupby(
        ["cohort", "identity_threshold"], sort=True
    )["cluster_ratio"]
    summary = grouped.agg(
        estimate="median",
        lower=lambda values: np.quantile(values, 0.025),
        upper=lambda values: np.quantile(values, 0.975),
    )
    return summary.reset_index()


def _plot_raw_profile(summary: pd.DataFrame, output_dir: Path) -> None:
    """Plot final-iteration raw-output and real-AMP cluster profiles."""

    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    for cohort, color, marker in (
        ("SCTH-AMP", RAW_COLOR, "o"),
        ("real-AMP", REAL_AMP_COLOR, "s"),
    ):
        cohort_summary = summary.loc[summary["cohort"] == cohort]
        x = cohort_summary["identity_threshold"].to_numpy(dtype=float) * 100.0
        estimate = cohort_summary["estimate"].to_numpy(dtype=float)
        lower = cohort_summary["lower"].to_numpy(dtype=float)
        upper = cohort_summary["upper"].to_numpy(dtype=float)
        axis.fill_between(x, lower, upper, color=color, alpha=0.16, linewidth=0)
        axis.plot(
            x,
            estimate,
            color=color,
            marker=marker,
            markersize=5,
            linewidth=2.0,
            label=cohort,
        )
    axis.set_xlabel("Similarity threshold (%)", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Cluster ratio", fontsize=AXIS_LABEL_SIZE)
    axis.set_xticks(np.arange(30, 91, 10))
    axis.set_xlim(28.5, 91.5)
    axis.set_yticks(np.arange(0.0, 1.01, 0.2))
    axis.set_ylim(0.0, 1.04)
    _style_cluster_axis(axis)
    axis.legend(frameon=False, fontsize=LEGEND_SIZE, loc="lower right")
    figure.tight_layout()
    for extension in ("pdf", "tiff"):
        figure.savefig(
            output_dir / f"raw_cluster_retention_profile.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)


def _plot_threshold(summary: pd.DataFrame, identity_threshold: float) -> None:
    """Plot the cluster ratio for one sequence-similarity threshold."""

    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    for stage, label, color, marker in (
        ("Raw outputs", "Pre-selection", RAW_COLOR, "o"),
        ("Selected", "Post-selection", SELECTED_COLOR, "s"),
    ):
        stage_summary = summary.loc[
            (summary["stage"] == stage)
            & (summary["identity_threshold"] == identity_threshold)
        ]
        x = stage_summary["iteration"].to_numpy(dtype=float)
        estimate = stage_summary["estimate"].to_numpy(dtype=float)
        lower = stage_summary["lower"].to_numpy(dtype=float)
        upper = stage_summary["upper"].to_numpy(dtype=float)
        axis.fill_between(
            x,
            lower,
            upper,
            color=color,
            alpha=0.16,
            linewidth=0,
        )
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
    axis.set_ylabel("Cluster ratio", fontsize=AXIS_LABEL_SIZE)
    axis.set_xticks(range(20))
    axis.set_xlim(-0.2, 19.2)
    axis.set_yticks(np.arange(0.0, 1.01, 0.2))
    axis.set_ylim(0.0, 1.04)
    _style_cluster_axis(axis)
    axis.legend(frameon=False, fontsize=LEGEND_SIZE, loc="lower left")
    figure.tight_layout()

    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(exist_ok=True)
    threshold_percent = round(identity_threshold * 100)
    for extension in ("pdf", "tiff"):
        figure.savefig(
            output_dir / f"cluster_retention_{threshold_percent}.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)


def _plot_combined(summary: pd.DataFrame) -> None:
    """Overlay both sequence-similarity thresholds on one axis."""

    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    stages = (
        ("Raw outputs", "Pre-selection", RAW_COLOR, "o"),
        ("Selected", "Post-selection", SELECTED_COLOR, "s"),
    )
    thresholds = (
        (0.50, "50%", "-"),
        (0.40, "40%", "--"),
    )
    for identity_threshold, threshold_label, line_style in thresholds:
        for stage, stage_label, color, marker in stages:
            stage_summary = summary.loc[
                (summary["stage"] == stage)
                & (summary["identity_threshold"] == identity_threshold)
            ]
            x = stage_summary["iteration"].to_numpy(dtype=float)
            estimate = stage_summary["estimate"].to_numpy(dtype=float)
            lower = stage_summary["lower"].to_numpy(dtype=float)
            upper = stage_summary["upper"].to_numpy(dtype=float)
            axis.fill_between(
                x,
                lower,
                upper,
                color=color,
                alpha=0.09,
                linewidth=0,
            )
            axis.plot(
                x,
                estimate,
                color=color,
                linestyle=line_style,
                marker=marker,
                markersize=5,
                linewidth=2.0,
                label=f"{stage_label} ({threshold_label})",
            )
    axis.set_xlabel("Iteration", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Cluster ratio", fontsize=AXIS_LABEL_SIZE)
    axis.set_xticks(range(20))
    axis.set_xlim(-0.2, 19.2)
    axis.set_yticks(np.arange(0.0, 1.01, 0.2))
    axis.set_ylim(0.0, 1.04)
    _style_cluster_axis(axis)
    axis.legend(
        frameon=False,
        fontsize=LEGEND_SIZE,
        loc="lower left",
        ncol=2,
        columnspacing=1.3,
    )
    figure.tight_layout()

    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(exist_ok=True)
    for extension in ("pdf", "tiff"):
        figure.savefig(
            output_dir / f"cluster_retention_combined.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)


def main() -> None:
    root = project_root()
    configure_font(root)
    results = _load_or_estimate(root)
    summary = _summarize(results)

    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(exist_ok=True)
    results.to_csv(output_dir / "cluster_retention_resamples.csv", index=False)
    summary.assign(
        sample_size=SAMPLE_SIZE,
        repeats=RESAMPLING_REPEATS,
    ).to_csv(output_dir / "cluster_retention_summary.csv", index=False)
    for identity_threshold in DISPLAYED_IDENTITY_THRESHOLDS:
        _plot_threshold(summary, identity_threshold)
    _plot_combined(summary)

    profile_results = _estimate_raw_profile(root)
    profile_summary = _summarize_raw_profile(profile_results)
    profile_results.to_csv(
        output_dir / "raw_cluster_retention_profile_resamples.csv", index=False
    )
    profile_summary.assign(
        sample_size=SAMPLE_SIZE,
        repeats=RESAMPLING_REPEATS,
        iteration=19,
    ).to_csv(output_dir / "raw_cluster_retention_profile_summary.csv", index=False)
    _plot_raw_profile(profile_summary, output_dir)


if __name__ == "__main__":
    main()
