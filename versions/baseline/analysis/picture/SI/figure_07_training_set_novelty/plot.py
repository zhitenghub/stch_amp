"""Plot SCTH-AMP novelty relative to the experiment_16 real-AMP reference."""

from __future__ import annotations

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
    RAW_COLOR,
    RESAMPLING_REPEATS,
    SAMPLE_SIZE,
    configure_font,
    iter_cycle_cohorts,
    project_root,
    style_axis,
)


EXPERIMENT = "experiment_16"
EXPECTED_REAL_AMP_COUNT = 14_670
NOVELTY_RANDOM_SEED = 20260903


def _load_real_amp_sequences(root: Path) -> tuple[str, ...]:
    """Load the filtered and deduplicated real-AMP reference cohort."""

    source = (
        root
        / "versions/baseline/analysis/compare"
        / "results"
        / "physicochemical"
        / "output"
        / EXPERIMENT
        / "real_amp_values.csv"
    )
    values = pd.read_csv(source, usecols=["source", "sequence"])
    reference = values.loc[values["source"] == "real-AMP", "sequence"].astype(str)
    if len(reference) != EXPECTED_REAL_AMP_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_REAL_AMP_COUNT:,} real-AMP sequences; "
            f"found {len(reference):,}."
        )
    if reference.duplicated().any():
        raise ValueError("real-AMP contains duplicate sequences.")
    return tuple(reference)


def _estimate_raw_novelty(root: Path) -> pd.DataFrame:
    """Estimate raw-output novelty against all real-AMP references per iteration."""

    try:
        from rapidfuzz import process
        from rapidfuzz.distance import Levenshtein
    except ImportError as error:
        raise RuntimeError(
            "Raw novelty calculation requires the project's mic_hc50 environment."
        ) from error

    reference_sequences = _load_real_amp_sequences(root)
    records: list[dict[str, object]] = []
    for cohort in iter_cycle_cohorts(root):
        if len(cohort.raw_sequences) < SAMPLE_SIZE:
            raise ValueError(
                f"Iteration {cohort.iteration} has only "
                f"{len(cohort.raw_sequences)} raw sequences."
            )
        for repeat in range(RESAMPLING_REPEATS):
            generator = np.random.default_rng(
                NOVELTY_RANDOM_SEED + cohort.iteration * 10_000 + repeat
            )
            indices = generator.choice(
                len(cohort.raw_sequences), size=SAMPLE_SIZE, replace=False
            )
            sample = [cohort.raw_sequences[index] for index in indices]
            distance_matrix = process.cdist(
                sample,
                reference_sequences,
                scorer=Levenshtein.normalized_distance,
                workers=-1,
                dtype=np.float32,
            )
            if distance_matrix.shape != (SAMPLE_SIZE, len(reference_sequences)):
                raise ValueError(
                    "Unexpected raw-to-reference distance matrix shape: "
                    f"{distance_matrix.shape}."
                )
            nearest_distances = distance_matrix.min(axis=1)
            if not np.isfinite(nearest_distances).all():
                raise ValueError("Nearest-reference distances contain non-finite values.")
            records.append(
                {
                    "iteration": cohort.iteration,
                    "repeat": repeat,
                    "median_nearest_reference_distance": float(
                        np.median(nearest_distances)
                    ),
                    "exact_match_rate": float(np.mean(nearest_distances == 0.0)),
                }
            )
    return pd.DataFrame.from_records(records)


def _summarize_raw_novelty(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize resampled novelty medians with empirical intervals."""

    grouped = results.groupby("iteration", sort=True)[
        "median_nearest_reference_distance"
    ]
    summary = grouped.agg(
        estimate="median",
        lower=lambda values: np.quantile(values, 0.025),
        upper=lambda values: np.quantile(values, 0.975),
    )
    return summary.reset_index()


def _plot_raw_novelty(summary: pd.DataFrame, output_dir: Path) -> None:
    """Plot raw-output nearest-reference distance across iterations."""

    x = summary["iteration"].to_numpy(dtype=float)
    estimate = summary["estimate"].to_numpy(dtype=float)
    lower = summary["lower"].to_numpy(dtype=float)
    upper = summary["upper"].to_numpy(dtype=float)
    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    axis.fill_between(x, lower, upper, color=RAW_COLOR, alpha=0.16, linewidth=0)
    axis.plot(
        x,
        estimate,
        color=RAW_COLOR,
        marker="o",
        markersize=5,
        linewidth=2.0,
    )
    axis.set_xlabel("Iteration", fontsize=AXIS_LABEL_SIZE)
    axis.set_ylabel("Nearest-reference NED", fontsize=AXIS_LABEL_SIZE)
    axis.set_xticks(range(20))
    axis.set_xlim(-0.2, 19.2)
    axis.set_yticks(np.arange(0.0, 1.01, 0.2))
    axis.set_ylim(0.0, 1.04)
    style_axis(axis)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(FRAME_LINE_WIDTH)
    figure.tight_layout()
    for extension in ("pdf", "png", "tiff"):
        figure.savefig(
            output_dir / f"raw_novelty_trajectory.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)


def main() -> None:
    root = project_root()
    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(exist_ok=True)
    configure_font(root)
    raw_novelty = _estimate_raw_novelty(root)
    raw_summary = _summarize_raw_novelty(raw_novelty)
    raw_novelty.to_csv(output_dir / "raw_novelty_resamples.csv", index=False)
    raw_summary.assign(
        sample_size=SAMPLE_SIZE,
        repeats=RESAMPLING_REPEATS,
        reference_count=EXPECTED_REAL_AMP_COUNT,
    ).to_csv(output_dir / "raw_novelty_trajectory.csv", index=False)
    _plot_raw_novelty(raw_summary, output_dir)


if __name__ == "__main__":
    main()
