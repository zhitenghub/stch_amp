"""Plot the mean exported candidate STCH score for each experiment cycle.

Usage: python analysis/plot_stch_score.py --experiment 01
Scores are internal predictions; lower mean scores indicate better performance.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EXPECTED_CANDIDATE_COUNT = 10_000
SCORE_COLUMN = "tchebycheff_score"
CURVE_COLOR = "#5B2A86"


def parse_args() -> argparse.Namespace:
    """Read a non-negative experiment number, accepting both 1 and 01."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        type=int,
        required=True,
        help="Experiment number; 01 or 1 selects outputs/experiment_01.",
    )
    args = parser.parse_args()
    if args.experiment < 0:
        parser.error("--experiment must be a non-negative integer.")
    return args


def read_mean_score(source: Path) -> float:
    """Validate exactly 10,000 finite exported scores and return their mean."""
    scores: list[float] = []
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        score_column = "mean_stch_score" if reader.fieldnames and "mean_stch_score" in reader.fieldnames else SCORE_COLUMN
        if reader.fieldnames is None or score_column not in reader.fieldnames:
            raise ValueError(f"Missing {SCORE_COLUMN!r} column: {source}")
        for row in reader:
            raw_score = row[score_column]
            try:
                score = float(raw_score)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid {SCORE_COLUMN} at line {reader.line_num} "
                    f"in {source}: {raw_score!r}"
                ) from error
            if not math.isfinite(score):
                raise ValueError(
                    f"Non-finite {SCORE_COLUMN} at line "
                    f"{reader.line_num} in {source}: {raw_score!r}"
                )
            scores.append(score)

    if len(scores) != EXPECTED_CANDIDATE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_CANDIDATE_COUNT} candidates in {source}; "
            f"found {len(scores)}."
        )
    mean_score = math.fsum(scores) / len(scores)
    if not math.isfinite(mean_score):
        raise ValueError(f"Mean {SCORE_COLUMN} is not finite: {source}")
    return mean_score


def main() -> None:
    """Read cycle CSVs and save the mean trajectory and its source statistics."""
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    experiment_dir = root / "outputs" / f"experiment_{args.experiment:02d}"
    cycles_dir = experiment_dir / "intermediate" / "cycles"
    if not cycles_dir.is_dir():
        raise FileNotFoundError(f"Experiment cycles directory not found: {cycles_dir}")

    sources = list(cycles_dir.glob("cycle_*/candidates_10000.csv"))
    if not sources:
        raise FileNotFoundError(f"No candidates_10000.csv files found in {cycles_dir}")
    cycle_sources: list[tuple[int, Path]] = []
    for source in sources:
        cycle_number = source.parent.name.removeprefix("cycle_")
        if not cycle_number.isascii() or not cycle_number.isdecimal():
            raise ValueError(f"Invalid cycle directory name: {source.parent}")
        cycle_sources.append((int(cycle_number), source))
    cycle_sources.sort(key=lambda item: item[0])
    cycles = [cycle for cycle, _ in cycle_sources]
    if len(set(cycles)) != len(cycles):
        raise ValueError(f"Duplicate cycle numbers found in {cycles_dir}")
    score_modes = set()
    for _, source in cycle_sources:
        with source.open(encoding="utf-8-sig", newline="") as handle:
            fields = next(csv.reader(handle), [])
        score_modes.add("mean_stch_score" if "mean_stch_score" in fields else SCORE_COLUMN)
    if len(score_modes) != 1:
        raise ValueError("Cannot mix legacy preference scores and mean-over-preferences scores in one trajectory.")

    output_dir = experiment_dir / "analysis"
    output_paths = [
        output_dir / "stch_score_10000.pdf",
        output_dir / "stch_score_10000.png",
        output_dir / "stch_score_10000.csv",
    ]
    for output_path in output_paths:
        if output_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    means = [read_mean_score(source) for _, source in cycle_sources]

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

    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    try:
        axis.plot(cycles, means, color=CURVE_COLOR, linewidth=2.0)
        axis.scatter(
            cycles,
            means,
            color=CURVE_COLOR,
            edgecolor="white",
            linewidth=1.0,
            s=45,
            zorder=3,
        )
        axis.set_xlim(cycles[0] - 0.2, cycles[-1] + 0.2)
        axis.set_xlabel("Iteration", fontsize=18)
        axis.set_ylabel("Mean STCH score", fontsize=18)
        axis.set_xticks(cycles[::2])
        axis.set_xticks(cycles, minor=True)
        axis.tick_params(
            axis="both", direction="in", labelsize=14, length=6, width=1.5
        )
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(1.5)
        figure.tight_layout()

        output_dir.mkdir(parents=True, exist_ok=True)
        for output_path in output_paths[:2]:
            with output_path.open("xb") as handle:
                figure.savefig(
                    handle,
                    format=output_path.suffix.lstrip("."),
                    dpi=500,
                    bbox_inches="tight",
                )
        with output_paths[2].open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("cycle", "candidate_count", "mean_stch_score"))
            writer.writerows(
                (cycle, EXPECTED_CANDIDATE_COUNT, mean)
                for cycle, mean in zip(cycles, means)
            )
    finally:
        plt.close(figure)

    print(f"Analyzed {len(cycles)} cycles from {experiment_dir.name}.")
    for output_path in output_paths:
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
