"""Plot length-matched 2-mer Shannon entropy shifts for experiment_16."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXPERIMENT = "experiment_16"
KMER_LENGTH = 2
REAL_AMP_RANDOM_SEED = 2026
DBAASP_RANDOM_SEED = 2027
RAW_REAL_AMP_RANDOM_SEED = 2028
RAW_DBAASP_RANDOM_SEED = 2029
EXPECTED_COUNTS = {"real-AMP": 14_670, "OurMethod": 16_670}
EXPECTED_RAW_DECODER_COUNT = 259_264
TOP_KMERS = 50
REFERENCE_COLOR = "#8E64AD"
CANDIDATE_COLOR = "#F6C343"
SUM_COLOR = "#777777"
AXIS_LABEL_SIZE = 16
TICK_LABEL_SIZE = 12
ANNOTATION_SIZE = 10
FRAME_LINE_WIDTH = 1.5


@dataclass(frozen=True)
class EntropyShift:
    """Shannon entropies and normalized per-2-mer shift contributions."""

    reference_entropy: float
    candidate_entropy: float
    total_absolute_shift: float
    contributions: tuple[tuple[str, float], ...]


def _project_root() -> Path:
    return Path(__file__).resolve().parents[6]


def _configure_font(root: Path) -> None:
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


def _load_dbaasp_reference(root: Path) -> list[str]:
    """Load the configured DBAASP component of the real-AMP collection."""

    project_parent = root.parent
    if str(project_parent) not in sys.path:
        sys.path.insert(0, str(project_parent))
    from amp_iterative_gen.versions.baseline.analysis.compare.results.physicochemical.analysis.run import (
        load_dbaasp_sequences,
    )

    config_path = root / "versions/baseline/analysis/compare" / "results" / "physicochemical" / "analysis" / "config.json"
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)

    dbaasp_config = next(
        source
        for source in config["real_amp"]["sources"]
        if source["name"] == "DBAASP"
    )
    dbaasp, _ = load_dbaasp_sequences(
        root / dbaasp_config["path"],
        sequence_field=dbaasp_config["sequence_field"],
        minimum_length=config["real_amp"]["minimum_length"],
        maximum_length=config["real_amp"]["maximum_length"],
    )
    return dbaasp


def _load_candidate_and_real_amp_sequences(root: Path) -> tuple[list[str], list[str]]:
    """Load the pre-audit candidates and real-AMP sequences used by Figure 9."""

    source = (
        root
        / "versions/baseline/analysis/compare"
        / "results"
        / "physicochemical"
        / "output"
        / EXPERIMENT
        / "real_amp_values.csv"
    )
    values = pd.read_csv(source, usecols=["source", "sequence", "length"])
    missing_columns = {"source", "sequence", "length"}.difference(values.columns)
    if missing_columns:
        raise ValueError(f"Composition table is missing columns: {sorted(missing_columns)}.")

    sequences_by_source: dict[str, list[str]] = {}
    for source_name, expected_count in EXPECTED_COUNTS.items():
        group = values.loc[values["source"] == source_name]
        if len(group) != expected_count:
            raise ValueError(
                f"Expected {expected_count:,} {source_name} sequences; found {len(group):,}."
            )
        sequences = group["sequence"].astype(str).tolist()
        lengths = pd.to_numeric(group["length"], errors="raise").astype(int).tolist()
        if any(len(sequence) != length for sequence, length in zip(sequences, lengths)):
            raise ValueError(f"{source_name} contains inconsistent stored lengths.")
        if len(sequences) != len(set(sequences)):
            raise ValueError(f"{source_name} contains duplicate sequences.")
        sequences_by_source[source_name] = sequences
    return sequences_by_source["OurMethod"], sequences_by_source["real-AMP"]


def _load_raw_decoder_sequences(root: Path) -> list[str]:
    """Load every unfiltered Decoder proposal produced across all 20 cycles."""

    cycles_dir = root / "versions/baseline/outputs" / EXPERIMENT / "intermediate" / "cycles"
    batch_paths = sorted(cycles_dir.glob("cycle_*/proposal_batches/*.csv"))
    if not batch_paths:
        raise FileNotFoundError(f"No Decoder proposal batches found under {cycles_dir}.")

    sequences: list[str] = []
    for batch_path in batch_paths:
        with batch_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "sequence" not in reader.fieldnames:
                raise ValueError(f"Proposal batch lacks a sequence column: {batch_path}.")
            for row in reader:
                sequence = row["sequence"].strip()
                if not sequence:
                    raise ValueError(f"Proposal batch contains an empty sequence: {batch_path}.")
                sequences.append(sequence)

    if len(sequences) != EXPECTED_RAW_DECODER_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_RAW_DECODER_COUNT:,} raw Decoder proposals; "
            f"found {len(sequences):,}."
        )
    if len(sequences) != len(set(sequences)):
        raise ValueError("Raw Decoder proposal batches contain duplicate sequences.")
    return sequences


def _sample_pairwise_length_matched(
    reference_sequences: Sequence[str],
    candidate_sequences: Sequence[str],
    *,
    random_seed: int,
) -> tuple[list[str], list[str]]:
    """Downsample both cohorts to the maximum exact length-matched pair."""

    reference_by_length: dict[int, list[str]] = defaultdict(list)
    candidate_by_length: dict[int, list[str]] = defaultdict(list)
    for sequence in reference_sequences:
        reference_by_length[len(sequence)].append(sequence)
    for sequence in candidate_sequences:
        candidate_by_length[len(sequence)].append(sequence)

    generator = np.random.default_rng(random_seed)
    matched_reference: list[str] = []
    matched_candidates: list[str] = []
    lengths = sorted(reference_by_length.keys() | candidate_by_length.keys())
    for length in lengths:
        reference_group = reference_by_length[length]
        candidate_group = candidate_by_length[length]
        matched_count = min(len(reference_group), len(candidate_group))
        if matched_count == 0:
            continue
        reference_indices = generator.choice(
            len(reference_group), size=matched_count, replace=False
        )
        candidate_indices = generator.choice(
            len(candidate_group), size=matched_count, replace=False
        )
        matched_reference.extend(reference_group[index] for index in reference_indices)
        matched_candidates.extend(candidate_group[index] for index in candidate_indices)

    if not matched_reference or len(matched_reference) != len(matched_candidates):
        raise ValueError("Length matching produced empty or unequal cohorts.")
    if Counter(map(len, matched_reference)) != Counter(map(len, matched_candidates)):
        raise ValueError("Length-matched cohorts do not have identical distributions.")
    return matched_reference, matched_candidates


def _sample_to_length_distribution(
    sequences: Sequence[str],
    target_sequences: Sequence[str],
    *,
    random_seed: int,
) -> list[str]:
    """Sample a cohort with exactly the target cohort's length distribution."""

    sequences_by_length: dict[int, list[str]] = defaultdict(list)
    for sequence in sequences:
        sequences_by_length[len(sequence)].append(sequence)
    target_counts = Counter(map(len, target_sequences))

    generator = np.random.default_rng(random_seed)
    matched: list[str] = []
    for length, target_count in sorted(target_counts.items()):
        group = sequences_by_length[length]
        if len(group) < target_count:
            raise ValueError(
                f"Length {length} has {len(group):,} available sequences but "
                f"requires {target_count:,}."
            )
        indices = generator.choice(len(group), size=target_count, replace=False)
        matched.extend(group[index] for index in indices)

    if Counter(map(len, matched)) != target_counts:
        raise ValueError("Sampled cohort does not match the target length distribution.")
    return matched


def _kmer_counts(sequences: Sequence[str]) -> Counter[str]:
    """Count all overlapping fixed-length amino-acid k-mers."""

    counts: Counter[str] = Counter()
    for sequence in sequences:
        counts.update(
            sequence[start : start + KMER_LENGTH]
            for start in range(len(sequence) - KMER_LENGTH + 1)
        )
    if not counts:
        raise ValueError("No k-mers were counted.")
    return counts


def _relative_frequencies(counts: Counter[str]) -> dict[str, float]:
    """Convert positive 2-mer counts to relative frequencies."""

    total = sum(counts.values())
    if total <= 0:
        raise ValueError("A cohort must contain at least one 2-mer.")
    return {kmer: count / total for kmer, count in counts.items()}


def _entropy_shift(
    candidate_counts: Counter[str], reference_counts: Counter[str]
) -> EntropyShift:
    """Calculate a base-2 Shannon entropy shift normalized to 100%."""

    candidate_frequencies = _relative_frequencies(candidate_counts)
    reference_frequencies = _relative_frequencies(reference_counts)
    raw_contributions: list[tuple[str, float]] = []
    candidate_entropy = 0.0
    reference_entropy = 0.0
    for kmer in sorted(candidate_counts.keys() | reference_counts.keys()):
        candidate_frequency = candidate_frequencies.get(kmer, 0.0)
        reference_frequency = reference_frequencies.get(kmer, 0.0)
        candidate_term = (
            candidate_frequency * np.log2(1.0 / candidate_frequency)
            if candidate_frequency > 0.0
            else 0.0
        )
        reference_term = (
            reference_frequency * np.log2(1.0 / reference_frequency)
            if reference_frequency > 0.0
            else 0.0
        )
        candidate_entropy += candidate_term
        reference_entropy += reference_term
        raw_contributions.append((kmer, float(candidate_term - reference_term)))

    total_absolute_shift = sum(abs(value) for _, value in raw_contributions)
    if total_absolute_shift <= 0.0:
        raise ValueError("The two 2-mer entropy profiles are identical.")
    normalized = tuple(
        (kmer, value / total_absolute_shift * 100.0)
        for kmer, value in raw_contributions
    )
    return EntropyShift(
        reference_entropy=float(reference_entropy),
        candidate_entropy=float(candidate_entropy),
        total_absolute_shift=float(total_absolute_shift),
        contributions=normalized,
    )


def _jsd_divergence(
    candidate_counts: Counter[str], reference_counts: Counter[str]
) -> float:
    """Calculate base-2 Jensen-Shannon divergence as a supplementary metric."""

    candidate_frequencies = _relative_frequencies(candidate_counts)
    reference_frequencies = _relative_frequencies(reference_counts)
    divergence = 0.0
    for kmer in candidate_counts.keys() | reference_counts.keys():
        candidate_frequency = candidate_frequencies.get(kmer, 0.0)
        reference_frequency = reference_frequencies.get(kmer, 0.0)
        midpoint = 0.5 * (candidate_frequency + reference_frequency)
        if candidate_frequency > 0.0:
            divergence += 0.5 * candidate_frequency * np.log2(
                candidate_frequency / midpoint
            )
        if reference_frequency > 0.0:
            divergence += 0.5 * reference_frequency * np.log2(
                reference_frequency / midpoint
            )
    return float(divergence)


def _plot_shift(
    shift: EntropyShift,
    reference_label: str,
    output_path: Path,
) -> None:
    """Plot the largest entropy contributions in a Shifterator-style layout."""

    selected = sorted(
        shift.contributions, key=lambda item: abs(item[1]), reverse=True
    )[:TOP_KMERS]
    kmers = [item[0] for item in selected]
    values = [item[1] for item in selected]
    ranks = np.arange(1, len(selected) + 1)
    colors = [CANDIDATE_COLOR if value > 0 else REFERENCE_COLOR for value in values]
    positive_share = sum(value for _, value in shift.contributions if value > 0)
    negative_share = sum(-value for _, value in shift.contributions if value < 0)
    net_share = sum(value for _, value in shift.contributions)
    limit = max(abs(value) for value in values) * 1.18

    figure = plt.figure(figsize=(4.8, 9.5))
    grid = figure.add_gridspec(2, 1, height_ratios=(0.68, 8.5), hspace=0.0)
    summary_axis = figure.add_subplot(grid[0])
    axis = figure.add_subplot(grid[1])
    axis.barh(ranks, values, color=colors, edgecolor="white", linewidth=0.35, height=0.78)
    axis.axvline(0.0, color="black", linewidth=FRAME_LINE_WIDTH)
    axis.set(
        xlabel=r"Score shift $\delta\Phi_t$ (%)",
        ylabel="Rank",
        xlim=(-limit, limit),
    )
    axis.xaxis.label.set_size(AXIS_LABEL_SIZE)
    axis.yaxis.label.set_size(AXIS_LABEL_SIZE)
    axis.set_ylim(len(selected) + 1.2, 0.25)
    axis.set_yticks(np.arange(1, len(selected) + 1, 5))
    axis.tick_params(
        axis="both",
        direction="in",
        labelsize=TICK_LABEL_SIZE,
        length=6,
        width=FRAME_LINE_WIDTH,
    )
    for spine in axis.spines.values():
        spine.set_color("black")
        spine.set_linewidth(FRAME_LINE_WIDTH)
    axis.spines["top"].set_visible(False)

    label_offset = limit * 0.025
    for rank, kmer, value in zip(ranks, kmers, values):
        if value > 0:
            axis.text(
                value + label_offset,
                rank,
                kmer,
                ha="left",
                va="center",
                fontsize=ANNOTATION_SIZE,
            )
        else:
            axis.text(
                value - label_offset,
                rank,
                kmer,
                ha="right",
                va="center",
                fontsize=ANNOTATION_SIZE,
            )

    summary_limit = max(positive_share, negative_share) * 1.08
    summary_axis.barh(0.38, -negative_share, color=REFERENCE_COLOR, height=0.42)
    summary_axis.barh(0.38, positive_share, color=CANDIDATE_COLOR, height=0.42)
    summary_axis.barh(-0.38, net_share, color=SUM_COLOR, height=0.42)
    summary_axis.axvline(0.0, color="black", linewidth=FRAME_LINE_WIDTH)
    summary_axis.axhline(0.0, color="#777777", linewidth=1.0)
    summary_axis.set(
        xlim=(-summary_limit, summary_limit),
        ylim=(-0.82, 0.82),
    )
    summary_axis.set_xticks([])
    summary_axis.set_yticks([])
    for spine in summary_axis.spines.values():
        spine.set_color("black")
        spine.set_linewidth(FRAME_LINE_WIDTH)
    sigma_offset = summary_limit * 0.035
    summary_axis.text(
        -sigma_offset if net_share >= 0.0 else sigma_offset,
        -0.38,
        r"$\Sigma$",
        ha="right" if net_share >= 0.0 else "left",
        va="center",
        fontsize=TICK_LABEL_SIZE,
    )
    summary_axis.set_title(
        rf"{reference_label}: $\Phi_{{\mathrm{{avg}}}}={shift.reference_entropy:.1f}$"
        "\n"
        rf"SCTH-AMP: $\Phi_{{\mathrm{{avg}}}}={shift.candidate_entropy:.1f}$",
        fontsize=TICK_LABEL_SIZE,
        pad=3,
    )

    inset_axis = axis.inset_axes([0.07, 0.085, 0.17, 0.16])
    magnitudes = np.array(
        sorted(
            (abs(value) for _, value in shift.contributions if value != 0.0),
            reverse=True,
        )
    )
    cumulative_share = np.cumsum(magnitudes)
    contribution_ranks = np.arange(1, len(magnitudes) + 1)
    inset_axis.plot(
        cumulative_share,
        contribution_ranks,
        color="#6B7280",
        linewidth=1.2,
    )
    inset_axis.axhline(TOP_KMERS, color="#777777", linewidth=1.0)
    inset_axis.set_yscale("log")
    inset_axis.set_xlim(0.0, 100.0)
    inset_axis.set_ylim(len(magnitudes), 1.0)
    inset_axis.set_xlabel(r"$\Sigma|\delta\Phi_t|$", fontsize=8)
    inset_axis.tick_params(
        direction="in",
        labelsize=8,
        length=3,
        width=1.0,
    )
    for spine in inset_axis.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.0)
    figure.subplots_adjust(left=0.17, right=0.97, bottom=0.07, top=0.94)
    figure.savefig(output_path, dpi=500, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    root = _project_root()
    _configure_font(root)
    candidates, real_amp = _load_candidate_and_real_amp_sequences(root)
    raw_decoder_sequences = _load_raw_decoder_sequences(root)
    dbaasp = _load_dbaasp_reference(root)
    comparisons = (
        (
            "real-AMP",
            real_amp,
            REAL_AMP_RANDOM_SEED,
            RAW_REAL_AMP_RANDOM_SEED,
        ),
        ("DBAASP", dbaasp, DBAASP_RANDOM_SEED, RAW_DBAASP_RANDOM_SEED),
    )
    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(exist_ok=True)

    for reference_label, reference_sequences, selected_seed, raw_seed in comparisons:
        matched_reference, matched_candidates = _sample_pairwise_length_matched(
            reference_sequences,
            candidates,
            random_seed=selected_seed,
        )
        matched_raw_decoder = _sample_to_length_distribution(
            raw_decoder_sequences,
            matched_reference,
            random_seed=raw_seed,
        )
        reference_counts = _kmer_counts(matched_reference)
        stem = reference_label.lower().replace("-", "_")
        stages = (
            ("raw", matched_raw_decoder),
            ("selected", matched_candidates),
        )
        for stage, stage_sequences in stages:
            stage_counts = _kmer_counts(stage_sequences)
            shift = _entropy_shift(stage_counts, reference_counts)
            divergence = _jsd_divergence(stage_counts, reference_counts)
            for extension in ("pdf", "png", "tiff"):
                _plot_shift(
                    shift,
                    reference_label,
                    output_dir / f"{stem}_{stage}_2mer_shift.{extension}",
                )
            print(
                f"{reference_label} / {stage}: "
                f"H_ref={shift.reference_entropy:.6f} bits; "
                f"H_SCTH={shift.candidate_entropy:.6f} bits; "
                f"delta_H={shift.candidate_entropy - shift.reference_entropy:.6f} bits; "
                f"JSD={divergence:.6f} bits; "
                f"n={len(stage_sequences)} per cohort"
            )


if __name__ == "__main__":
    main()
