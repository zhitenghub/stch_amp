"""Compare per-peptide amino-acid fractions for real-AMP and SCTH-AMP."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

import matplotlib
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXPERIMENT = "experiment_16"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
RANDOM_SEED = 2026
RAW_DECODER_RANDOM_SEED = 2030
EXPECTED_COUNTS = {"real-AMP": 14_670, "OurMethod": 16_670}
EXPECTED_RAW_DECODER_COUNT = 259_264
SOURCE_LABELS = {
    "real-AMP": "real-AMP",
    "OurMethod": "SCTH-AMP",
}
SOURCE_COLORS = {
    "real-AMP": "#999999",
    "OurMethod": "#CC79A7",
}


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


def _load_length_matched_compositions(
    root: Path,
) -> tuple[dict[str, np.ndarray], int]:
    """Length-match both cohorts and calculate per-sequence composition means."""

    source = (
        root
        / "versions/baseline/analysis/compare"
        / "results"
        / "physicochemical"
        / "output"
        / EXPERIMENT
        / "real_amp_values.csv"
    )
    values = pd.read_csv(source)
    composition_columns = [f"composition_{residue}" for residue in AMINO_ACIDS]
    required_columns = ["source", "sequence", "length", *composition_columns]
    missing_columns = [column for column in required_columns if column not in values.columns]
    if missing_columns:
        raise ValueError(f"Composition table is missing columns: {missing_columns}")

    for source_name, expected_count in EXPECTED_COUNTS.items():
        group = values.loc[values["source"] == source_name]
        if len(group) != expected_count:
            raise ValueError(
                f"Expected {expected_count:,} {source_name} sequences; found {len(group):,}."
            )
        if group["sequence"].duplicated().any():
            raise ValueError(f"{source_name} contains duplicate sequences.")

    values["length"] = pd.to_numeric(values["length"], errors="raise").astype(int)
    generator = np.random.default_rng(RANDOM_SEED)
    matched_groups: dict[str, list[pd.DataFrame]] = {
        source_name: [] for source_name in EXPECTED_COUNTS
    }
    for length in sorted(values["length"].unique()):
        length_groups = {
            source_name: values.loc[
                (values["source"] == source_name) & (values["length"] == length)
            ]
            for source_name in EXPECTED_COUNTS
        }
        matched_count = min(len(group) for group in length_groups.values())
        if matched_count == 0:
            continue
        for source_name, group in length_groups.items():
            selected_indices = generator.choice(
                group.index.to_numpy(),
                size=matched_count,
                replace=False,
            )
            matched_groups[source_name].append(values.loc[selected_indices])

    matched = {
        source_name: pd.concat(groups, ignore_index=True)
        for source_name, groups in matched_groups.items()
    }
    reference_lengths = matched["real-AMP"]["length"].value_counts().sort_index()
    generated_lengths = matched["OurMethod"]["length"].value_counts().sort_index()
    if not reference_lengths.equals(generated_lengths):
        raise ValueError("Length-matched cohorts do not have identical length distributions.")

    matched_count = len(matched["real-AMP"])
    if matched_count == 0 or len(matched["OurMethod"]) != matched_count:
        raise ValueError("Length matching produced empty or unequal cohorts.")

    mean_compositions: dict[str, np.ndarray] = {}
    for source_name, group in matched.items():
        composition = group[composition_columns].to_numpy(dtype=float)
        if not np.isfinite(composition).all():
            raise ValueError(f"{source_name} contains non-finite composition values.")
        if not np.allclose(composition.sum(axis=1), 1.0, atol=1e-8):
            raise ValueError(f"{source_name} contains invalid per-sequence fractions.")
        mean_compositions[source_name] = composition.mean(axis=0)
    return mean_compositions, matched_count


def _load_raw_decoder_sequences(root: Path) -> list[str]:
    """Load all unfiltered Decoder proposals produced across 20 iterations."""

    cycles_dir = root / "versions/baseline/outputs" / EXPERIMENT / "intermediate" / "cycles"
    batch_paths = sorted(cycles_dir.glob("cycle_*/proposal_batches/*.csv"))
    if not batch_paths:
        raise FileNotFoundError(f"No Decoder proposal batches found under {cycles_dir}.")

    sequences: list[str] = []
    valid_residues = set(AMINO_ACIDS)
    for batch_path in batch_paths:
        with batch_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "sequence" not in reader.fieldnames:
                raise ValueError(f"Proposal batch lacks a sequence column: {batch_path}.")
            for row in reader:
                sequence = row["sequence"].strip()
                if not sequence:
                    raise ValueError(f"Proposal batch contains an empty sequence: {batch_path}.")
                if not set(sequence).issubset(valid_residues):
                    raise ValueError(
                        f"Proposal batch contains a non-standard sequence: {batch_path}."
                    )
                sequences.append(sequence)

    if len(sequences) != EXPECTED_RAW_DECODER_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_RAW_DECODER_COUNT:,} raw Decoder proposals; "
            f"found {len(sequences):,}."
        )
    if len(sequences) != len(set(sequences)):
        raise ValueError("Raw Decoder proposal batches contain duplicate sequences.")
    return sequences


def _mean_sequence_composition(sequences: Sequence[str]) -> np.ndarray:
    """Calculate equal-weight mean amino-acid fractions across sequences."""

    if not sequences:
        raise ValueError("Cannot calculate composition for an empty sequence cohort.")
    composition = np.zeros((len(sequences), len(AMINO_ACIDS)), dtype=float)
    residue_to_index = {residue: index for index, residue in enumerate(AMINO_ACIDS)}
    for row_index, sequence in enumerate(sequences):
        residue_counts = Counter(sequence)
        for residue, count in residue_counts.items():
            composition[row_index, residue_to_index[residue]] = count / len(sequence)
    if not np.allclose(composition.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("Raw Decoder sequences contain invalid composition fractions.")
    return composition.mean(axis=0)


def _load_raw_decoder_length_matched_compositions(
    root: Path,
) -> tuple[dict[str, np.ndarray], int]:
    """Match raw Decoder outputs to all real-AMP lengths and calculate AAC."""

    source = (
        root
        / "versions/baseline/analysis/compare"
        / "results"
        / "physicochemical"
        / "output"
        / EXPERIMENT
        / "real_amp_values.csv"
    )
    composition_columns = [f"composition_{residue}" for residue in AMINO_ACIDS]
    values = pd.read_csv(
        source,
        usecols=["source", "sequence", "length", *composition_columns],
    )
    reference = values.loc[values["source"] == "real-AMP"].copy()
    if len(reference) != EXPECTED_COUNTS["real-AMP"]:
        raise ValueError(
            f"Expected {EXPECTED_COUNTS['real-AMP']:,} real-AMP sequences; "
            f"found {len(reference):,}."
        )
    if reference["sequence"].duplicated().any():
        raise ValueError("real-AMP contains duplicate sequences.")
    reference["length"] = pd.to_numeric(reference["length"], errors="raise").astype(int)

    raw_sequences = _load_raw_decoder_sequences(root)
    raw_by_length: dict[int, list[str]] = defaultdict(list)
    for sequence in raw_sequences:
        raw_by_length[len(sequence)].append(sequence)

    generator = np.random.default_rng(RAW_DECODER_RANDOM_SEED)
    matched_raw: list[str] = []
    reference_length_counts = reference["length"].value_counts().sort_index()
    for length, target_count in reference_length_counts.items():
        group = raw_by_length[int(length)]
        if len(group) < target_count:
            raise ValueError(
                f"Length {length} has {len(group):,} raw proposals but "
                f"requires {target_count:,}."
            )
        indices = generator.choice(len(group), size=int(target_count), replace=False)
        matched_raw.extend(group[index] for index in indices)

    if len(matched_raw) != len(reference):
        raise ValueError("Raw Decoder matching produced an unequal cohort.")
    if Counter(map(len, matched_raw)) != Counter(reference["length"].tolist()):
        raise ValueError("Raw Decoder and real-AMP length distributions do not match.")

    reference_composition = reference[composition_columns].to_numpy(dtype=float)
    if not np.isfinite(reference_composition).all():
        raise ValueError("real-AMP contains non-finite composition values.")
    if not np.allclose(reference_composition.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("real-AMP contains invalid per-sequence fractions.")

    compositions = {
        "real-AMP": reference_composition.mean(axis=0),
        "OurMethod": _mean_sequence_composition(matched_raw),
    }
    return compositions, len(reference)


def _plot_compositions(
    compositions: dict[str, np.ndarray],
    output_stem: str,
) -> None:
    """Plot one real-AMP versus SCTH-AMP amino-acid composition comparison."""

    positions = np.arange(len(AMINO_ACIDS), dtype=float)
    bar_width = 0.36
    figure, axis = plt.subplots(figsize=(7.6, 4.2))
    for offset, source_name in (
        (-bar_width / 2.0, "real-AMP"),
        (bar_width / 2.0, "OurMethod"),
    ):
        axis.bar(
            positions + offset,
            compositions[source_name],
            color=SOURCE_COLORS[source_name],
            edgecolor="white",
            linewidth=0.5,
            width=bar_width,
            label=SOURCE_LABELS[source_name],
        )

    axis.set_xticks(positions, list(AMINO_ACIDS))
    axis.set_xlim(-0.65, len(AMINO_ACIDS) - 0.35)
    axis.set_ylim(0.0, 0.18)
    axis.set_yticks(np.arange(0.0, 0.181, 0.03))
    axis.set_xlabel("Amino acids", fontsize=16)
    axis.set_ylabel("Fraction", fontsize=16)
    axis.tick_params(
        axis="both",
        direction="in",
        labelsize=12,
        length=6,
        width=1.5,
    )
    # axis.spines[["top", "right"]].set_visible(False)
    # axis.spines[["left", "bottom"]].set_linewidth(1.5)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.5)
    axis.legend(frameon=False, fontsize=12, ncols=2, loc="upper right")
    figure.tight_layout()

    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(exist_ok=True)
    for extension in ("pdf", "tiff"):
        figure.savefig(
            output_dir / f"{output_stem}.{extension}",
            dpi=500,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(figure)


def main() -> None:
    root = Path(__file__).resolve().parents[6]
    _configure_font(root)
    selected_compositions, selected_count = _load_length_matched_compositions(root)
    raw_compositions, raw_count = _load_raw_decoder_length_matched_compositions(root)
    _plot_compositions(selected_compositions, "amino_acid_composition")
    _plot_compositions(raw_compositions, "amino_acid_composition_raw_decoder")
    print(f"selected candidates: n={selected_count:,} per cohort")
    print(f"raw Decoder outputs: n={raw_count:,} per cohort")


if __name__ == "__main__":
    main()
