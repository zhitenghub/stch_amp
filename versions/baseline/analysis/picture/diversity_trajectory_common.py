"""Shared sequence loading and diversity metrics for experiment_16 figures."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import matplotlib
from matplotlib import font_manager
import numpy as np


EXPERIMENT = "experiment_16"
EXPECTED_ITERATIONS = tuple(range(20))
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
SAMPLE_SIZE = 120
RESAMPLING_REPEATS = 20
IDENTITY_THRESHOLDS = (0.40, 0.50)
RANDOM_SEED = 20260902
RAW_COLOR = "#0072B2"
SELECTED_COLOR = "#D55E00"
AXIS_LABEL_SIZE = 16
TICK_LABEL_SIZE = 12
LEGEND_SIZE = 12
FRAME_LINE_WIDTH = 1.5


@dataclass(frozen=True)
class CycleCohorts:
    """Raw Decoder proposals and selected candidates from one outer iteration."""

    iteration: int
    raw_sequences: tuple[str, ...]
    selected_sequences: tuple[str, ...]


@dataclass(frozen=True)
class ResampledDiversity:
    """One fixed-size resampling estimate of within-cohort diversity."""

    iteration: int
    stage: str
    repeat: int
    median_nearest_neighbor_distance: float
    cluster_ratio_40: float
    cluster_ratio_50: float


def project_root() -> Path:
    """Return the project root containing the picture directory."""

    return Path(__file__).resolve().parents[4]


def configure_font(root: Path) -> None:
    """Configure the project-provided Arial font for vector output."""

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


def _read_sequence_column(path: Path) -> list[str]:
    """Read and validate the sequence column from one CSV file."""

    sequences: list[str] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "sequence" not in reader.fieldnames:
            raise ValueError(f"CSV file lacks a sequence column: {path}")
        for row_number, row in enumerate(reader, start=2):
            sequence = row["sequence"].strip()
            if not sequence:
                raise ValueError(f"Empty sequence at {path}:{row_number}")
            invalid_residues = set(sequence).difference(AMINO_ACIDS)
            if invalid_residues:
                raise ValueError(
                    f"Invalid residues {sorted(invalid_residues)} at "
                    f"{path}:{row_number}"
                )
            sequences.append(sequence)
    if not sequences:
        raise ValueError(f"No sequences were read from {path}")
    return sequences


def iter_cycle_cohorts(root: Path) -> Iterator[CycleCohorts]:
    """Yield all outer-iteration cohorts after validating cycle continuity."""

    cycle_root = root / "versions/baseline/outputs" / EXPERIMENT / "intermediate" / "cycles"
    cycle_paths = sorted(cycle_root.glob("cycle_[0-9][0-9][0-9]"))
    iterations = tuple(int(path.name.split("_", maxsplit=1)[1]) for path in cycle_paths)
    if iterations != EXPECTED_ITERATIONS:
        raise ValueError(
            f"Expected iterations {EXPECTED_ITERATIONS}; found {iterations}."
        )

    for iteration, cycle_path in zip(iterations, cycle_paths):
        batch_paths = sorted((cycle_path / "proposal_batches").glob("*.csv"))
        if not batch_paths:
            raise FileNotFoundError(f"No proposal batches found under {cycle_path}")
        raw_sequences: list[str] = []
        for batch_path in batch_paths:
            raw_sequences.extend(_read_sequence_column(batch_path))
        selected_sequences = _read_sequence_column(
            cycle_path / "selected_candidates.csv"
        )
        if len(raw_sequences) != len(set(raw_sequences)):
            raise ValueError(f"Iteration {iteration} raw proposals contain duplicates.")
        if len(selected_sequences) != len(set(selected_sequences)):
            raise ValueError(f"Iteration {iteration} selected candidates contain duplicates.")
        yield CycleCohorts(
            iteration=iteration,
            raw_sequences=tuple(raw_sequences),
            selected_sequences=tuple(selected_sequences),
        )


def levenshtein_distance(first: str, second: str) -> int:
    """Calculate exact Levenshtein distance using a bit-parallel algorithm."""

    if len(first) > len(second):
        first, second = second, first
    pattern_length = len(first)
    if pattern_length == 0:
        return len(second)

    character_masks: dict[str, int] = {}
    for index, residue in enumerate(first):
        character_masks[residue] = character_masks.get(residue, 0) | (1 << index)

    active_mask = (1 << pattern_length) - 1
    highest_bit = 1 << (pattern_length - 1)
    positive_vertical = active_mask
    negative_vertical = 0
    distance = pattern_length
    for residue in second:
        equality = character_masks.get(residue, 0)
        horizontal_input = equality | negative_vertical
        horizontal = (
            (((equality & positive_vertical) + positive_vertical) ^ positive_vertical)
            | equality
        )
        positive_horizontal = negative_vertical | ~(
            horizontal | positive_vertical
        )
        negative_horizontal = positive_vertical & horizontal
        if positive_horizontal & highest_bit:
            distance += 1
        elif negative_horizontal & highest_bit:
            distance -= 1
        positive_horizontal = ((positive_horizontal << 1) | 1) & active_mask
        negative_horizontal = (negative_horizontal << 1) & active_mask
        positive_vertical = (
            negative_horizontal | ~(horizontal_input | positive_horizontal)
        ) & active_mask
        negative_vertical = positive_horizontal & horizontal_input
    return distance


def normalized_distance(first: str, second: str) -> float:
    """Return Levenshtein distance divided by the longer sequence length."""

    maximum_length = max(len(first), len(second))
    if maximum_length == 0:
        return 0.0
    return levenshtein_distance(first, second) / maximum_length


def pairwise_distance_matrix(sequences: Sequence[str]) -> np.ndarray:
    """Return a symmetric matrix of normalized pairwise edit distances."""

    sequence_count = len(sequences)
    if sequence_count < 2:
        raise ValueError("At least two sequences are required for pairwise distances.")
    matrix = np.empty((sequence_count, sequence_count), dtype=np.float32)
    np.fill_diagonal(matrix, np.inf)
    for first_index in range(sequence_count - 1):
        first = sequences[first_index]
        for second_index in range(first_index + 1, sequence_count):
            distance = normalized_distance(first, sequences[second_index])
            matrix[first_index, second_index] = distance
            matrix[second_index, first_index] = distance
    return matrix


def greedy_cluster_ratio(
    distance_matrix: np.ndarray,
    *,
    identity_threshold: float,
) -> float:
    """Cluster samples against greedy representatives at one identity threshold."""

    if not 0.0 < identity_threshold <= 1.0:
        raise ValueError("Identity threshold must be in (0, 1].")
    maximum_distance = 1.0 - identity_threshold
    representatives: list[int] = []
    for sequence_index in range(distance_matrix.shape[0]):
        if not representatives or np.all(
            distance_matrix[sequence_index, representatives] > maximum_distance
        ):
            representatives.append(sequence_index)
    return len(representatives) / distance_matrix.shape[0]


def estimate_resampled_diversity(root: Path) -> list[ResampledDiversity]:
    """Estimate fixed-size within-cohort diversity over repeated resampling."""

    estimates: list[ResampledDiversity] = []
    for cohort in iter_cycle_cohorts(root):
        stages = (
            ("Raw outputs", cohort.raw_sequences, 0),
            ("Selected", cohort.selected_sequences, 1),
        )
        for stage, sequences, stage_offset in stages:
            if len(sequences) < SAMPLE_SIZE:
                raise ValueError(
                    f"Iteration {cohort.iteration} {stage} has {len(sequences)} "
                    f"sequences; at least {SAMPLE_SIZE} are required."
                )
            for repeat in range(RESAMPLING_REPEATS):
                seed = (
                    RANDOM_SEED
                    + cohort.iteration * 10_000
                    + stage_offset * 1_000
                    + repeat
                )
                generator = np.random.default_rng(seed)
                indices = generator.choice(
                    len(sequences), size=SAMPLE_SIZE, replace=False
                )
                sample = [sequences[index] for index in indices]
                distances = pairwise_distance_matrix(sample)
                nearest_neighbor_distances = distances.min(axis=1)
                estimates.append(
                    ResampledDiversity(
                        iteration=cohort.iteration,
                        stage=stage,
                        repeat=repeat,
                        median_nearest_neighbor_distance=float(
                            np.median(nearest_neighbor_distances)
                        ),
                        cluster_ratio_40=greedy_cluster_ratio(
                            distances, identity_threshold=IDENTITY_THRESHOLDS[0]
                        ),
                        cluster_ratio_50=greedy_cluster_ratio(
                            distances, identity_threshold=IDENTITY_THRESHOLDS[1]
                        ),
                    )
                )
    return estimates


def style_axis(axis: matplotlib.axes.Axes) -> None:
    """Apply the shared Figure 2/3 axis style."""

    axis.tick_params(
        axis="both",
        direction="in",
        labelsize=TICK_LABEL_SIZE,
        length=6,
        width=FRAME_LINE_WIDTH,
    )
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_linewidth(FRAME_LINE_WIDTH)
