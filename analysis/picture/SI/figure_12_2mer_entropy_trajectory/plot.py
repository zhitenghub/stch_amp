"""Plot normalized 2-mer entropy of raw outputs across iterations."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import sys
from typing import Sequence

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
    RANDOM_SEED,
    RAW_COLOR,
    RESAMPLING_REPEATS,
    SAMPLE_SIZE,
    configure_font,
    iter_cycle_cohorts,
    project_root,
    style_axis,
)


MAXIMUM_TWO_MER_ENTROPY = math.log2(20**2)


def _two_mer_entropy(sequences: Sequence[str]) -> tuple[float, float, int]:
    """Return base-2 entropy, effective 2-mer count, and observed 2-mer count."""

    counts: Counter[str] = Counter()
    for sequence in sequences:
        counts.update(
            sequence[index : index + 2] for index in range(len(sequence) - 1)
        )
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("A cohort must contain at least one 2-mer.")
    entropy = -sum(
        (count / total) * math.log2(count / total) for count in counts.values()
    )
    return entropy, 2.0**entropy, len(counts)


def main() -> None:
    root = project_root()
    configure_font(root)
    records: list[dict[str, float | int | str]] = []
    for cohort in iter_cycle_cohorts(root):
        sequences = cohort.raw_sequences
        if len(sequences) < SAMPLE_SIZE:
            raise ValueError(
                f"Iteration {cohort.iteration} has {len(sequences)} raw sequences; "
                f"at least {SAMPLE_SIZE} are required."
            )
        for repeat in range(RESAMPLING_REPEATS):
            seed = RANDOM_SEED + cohort.iteration * 10_000 + repeat
            generator = np.random.default_rng(seed)
            indices = generator.choice(
                len(sequences), size=SAMPLE_SIZE, replace=False
            )
            sample = [sequences[index] for index in indices]
            entropy, effective_count, observed_count = _two_mer_entropy(sample)
            records.append(
                {
                    "iteration": cohort.iteration,
                    "repeat": repeat,
                    "two_mer_entropy_bits": entropy,
                    "normalized_two_mer_entropy": (
                        entropy / MAXIMUM_TWO_MER_ENTROPY
                    ),
                    "effective_two_mer_count": effective_count,
                    "observed_two_mer_count": observed_count,
                }
            )
    results = pd.DataFrame.from_records(records)
    grouped = results.groupby("iteration", sort=True)[
        "normalized_two_mer_entropy"
    ]
    summary = grouped.agg(
        estimate="median",
        lower=lambda values: np.quantile(values, 0.025),
        upper=lambda values: np.quantile(values, 0.975),
    ).reset_index()

    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    x = summary["iteration"].to_numpy(dtype=float)
    estimate = summary["estimate"].to_numpy(dtype=float)
    lower = summary["lower"].to_numpy(dtype=float)
    upper = summary["upper"].to_numpy(dtype=float)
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
    axis.set_ylabel("Normalized 2-mer entropy", fontsize=AXIS_LABEL_SIZE)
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

    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(exist_ok=True)
    results.to_csv(output_dir / "two_mer_entropy_resamples.csv", index=False)
    summary.assign(
        sample_size=SAMPLE_SIZE,
        repeats=RESAMPLING_REPEATS,
        normalization_denominator_bits=MAXIMUM_TWO_MER_ENTROPY,
    ).to_csv(output_dir / "two_mer_entropy_trajectory.csv", index=False)
    for extension in ("pdf", "png", "tiff"):
        figure.savefig(
            output_dir / f"two_mer_entropy_trajectory.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)


if __name__ == "__main__":
    main()
