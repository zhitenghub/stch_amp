"""Regenerate Figure 3 panels from the completed experiment_00 outputs."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from typing import Sequence

import matplotlib
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd

from amp_iterative_gen.analysis.compare.results.physicochemical.analysis.run import (
    _sequence_values,
    load_dbaasp_sequences,
    load_real_amp_sequences,
)
from amp_iterative_gen.analysis.picture.F3.figure_08_2mer_distribution_shift import (
    plot as shift_plot,
)
from amp_iterative_gen.analysis.picture.F3.umap.analysis.run import (
    _embed_sequences,
    _joint_umap,
    _load_esm_model,
)
from amp_iterative_gen.analysis.picture.diversity_trajectory_common import (
    greedy_cluster_ratio,
    pairwise_distance_matrix,
)


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
ITERATIONS = tuple(range(29))
DIVERSITY_SAMPLE_SIZE = 120
DIVERSITY_REPEATS = 20
RANDOM_SEED = 20260902
REFERENCE_SEED = 2027
RAW_SEED = 2029
RAW_COLOR = "#0072B2"
COMPARISON_COLOR = "#D55E00"
REFERENCE_COLOR = "#999999"
DBAASP_COLOR = "#58539F"
SCTH_COLOR = "#CC79A7"
AXIS_SIZE = 18
TICK_SIZE = 14
LEGEND_SIZE = 14
ANNOTATION_SIZE = 12
FRAME_WIDTH = 1.5
IDENTITY_THRESHOLDS = (0.20, 0.30, 0.40, 0.50)


def parse_args(root: Path) -> argparse.Namespace:
    """Parse experiment, output, and optional UMAP settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=root / "outputs" / "experiment_00",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "outputs" / "experiment_00" / "analysis",
    )
    parser.add_argument("--skip-umap", action="store_true")
    parser.add_argument("--umap-only", action="store_true")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/data/zzt/t233/model/esm2_t36_3B_UR50D.pt"),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def configure_font(root: Path) -> None:
    """Configure the bundled Arial font and editable PDF text."""
    font_path = root / "Arial.ttf"
    if not font_path.is_file():
        raise FileNotFoundError(f"Required Arial font was not found: {font_path}")
    font_manager.fontManager.addfont(str(font_path))
    family = font_manager.FontProperties(fname=str(font_path)).get_name()
    if family != "Arial":
        raise ValueError(f"Expected Arial in {font_path}; found {family!r}.")
    matplotlib.rcParams.update(
        {
            "font.family": family,
            "font.sans-serif": [family],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def read_sequences(path: Path) -> list[str]:
    """Read and validate canonical peptide sequences from one CSV file."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "sequence" not in reader.fieldnames:
            raise ValueError(f"CSV file lacks a sequence column: {path}")
        sequences = [str(row["sequence"]).strip() for row in reader]
    if not sequences or any(not sequence for sequence in sequences):
        raise ValueError(f"CSV file contains no sequences or empty values: {path}")
    if any(not set(sequence).issubset(AMINO_ACIDS) for sequence in sequences):
        raise ValueError(f"CSV file contains non-canonical sequences: {path}")
    return sequences


def load_raw_sequences(
    experiment_dir: Path,
) -> tuple[dict[int, tuple[str, ...]], list[str]]:
    """Load unique raw Decoder proposals for every completed iteration."""
    cycle_root = experiment_dir / "intermediate" / "cycles"
    by_iteration: dict[int, tuple[str, ...]] = {}
    all_sequences: list[str] = []
    for iteration in ITERATIONS:
        cycle_dir = cycle_root / f"cycle_{iteration:03d}"
        batch_paths = sorted((cycle_dir / "proposal_batches").glob("batch_*.csv"))
        if not batch_paths:
            raise FileNotFoundError(f"No proposal batches were found: {cycle_dir}")
        sequences = [
            sequence
            for batch_path in batch_paths
            for sequence in read_sequences(batch_path)
        ]
        unique_sequences = tuple(dict.fromkeys(sequences))
        if len(unique_sequences) < DIVERSITY_SAMPLE_SIZE:
            raise ValueError(
                f"Iteration {iteration} has only {len(unique_sequences)} unique proposals."
            )
        by_iteration[iteration] = unique_sequences
        all_sequences.extend(unique_sequences)
    return by_iteration, list(dict.fromkeys(all_sequences))


def load_references(root: Path) -> tuple[list[str], list[str]]:
    """Load the fixed real-AMP union and its DBAASP component."""
    config_path = root / "analysis" / "compare" / "results" / "physicochemical" / "analysis" / "config.json"
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    real_amp, _ = load_real_amp_sequences(config, root=root)
    dbaasp, _ = load_dbaasp_sequences(
        root / "data" / "property_predictor" / "qmap" / "dbaasp.json",
        sequence_field="sequence",
        minimum_length=11,
        maximum_length=40,
    )
    return real_amp, dbaasp


def sample_to_lengths(
    sequences: Sequence[str],
    target: Sequence[str],
    *,
    seed: int,
) -> list[str]:
    """Sample sequences to exactly reproduce a target length distribution."""
    by_length: dict[int, list[str]] = {}
    for sequence in sequences:
        by_length.setdefault(len(sequence), []).append(sequence)
    target_counts = Counter(map(len, target))
    rng = np.random.default_rng(seed)
    sampled: list[str] = []
    for length, count in sorted(target_counts.items()):
        group = by_length.get(length, [])
        if len(group) < count:
            raise ValueError(
                f"Length {length} has {len(group):,} sequences but requires {count:,}."
            )
        indices = rng.choice(len(group), size=count, replace=False)
        sampled.extend(group[index] for index in indices)
    if Counter(map(len, sampled)) != target_counts:
        raise ValueError("Length matching failed.")
    return sampled


def pairwise_length_match(
    reference: Sequence[str],
    candidates: Sequence[str],
    *,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Subsample two cohorts to a shared maximal length distribution."""
    reference_by_length: dict[int, list[str]] = {}
    candidate_by_length: dict[int, list[str]] = {}
    for sequence in reference:
        reference_by_length.setdefault(len(sequence), []).append(sequence)
    for sequence in candidates:
        candidate_by_length.setdefault(len(sequence), []).append(sequence)
    rng = np.random.default_rng(seed)
    matched_reference: list[str] = []
    matched_candidates: list[str] = []
    for length in sorted(reference_by_length.keys() | candidate_by_length.keys()):
        reference_group = reference_by_length.get(length, [])
        candidate_group = candidate_by_length.get(length, [])
        count = min(len(reference_group), len(candidate_group))
        if count == 0:
            continue
        reference_indices = rng.choice(len(reference_group), size=count, replace=False)
        candidate_indices = rng.choice(len(candidate_group), size=count, replace=False)
        matched_reference.extend(reference_group[index] for index in reference_indices)
        matched_candidates.extend(candidate_group[index] for index in candidate_indices)
    if not matched_reference or len(matched_reference) != len(matched_candidates):
        raise ValueError("Pairwise length matching produced empty or unequal cohorts.")
    return matched_reference, matched_candidates


def style_axis(axis: plt.Axes) -> None:
    """Apply the shared Figure 3 publication style."""
    axis.tick_params(
        axis="both",
        direction="in",
        labelsize=TICK_SIZE,
        length=6,
        width=FRAME_WIDTH,
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(FRAME_WIDTH)


def save_figure(figure: plt.Figure, output_dir: Path, stem: str) -> None:
    """Save one panel as PDF and 500-DPI TIFF."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "tiff"):
        figure.savefig(
            output_dir / f"{stem}.{extension}",
            dpi=500,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(figure)


def plot_diversity(
    by_iteration: dict[int, tuple[str, ...]],
    output_root: Path,
) -> None:
    """Plot resampled nearest-neighbor distance and cluster ratio."""
    rows: list[dict[str, float | int]] = []
    for iteration, sequences in by_iteration.items():
        for repeat in range(DIVERSITY_REPEATS):
            rng = np.random.default_rng(RANDOM_SEED + iteration * 10_000 + repeat)
            indices = rng.choice(
                len(sequences),
                size=DIVERSITY_SAMPLE_SIZE,
                replace=False,
            )
            sample = [sequences[index] for index in indices]
            distances = pairwise_distance_matrix(sample)
            row: dict[str, float | int] = {
                "iteration": iteration,
                "nearest_neighbor_ned": float(np.median(distances.min(axis=1))),
            }
            for threshold in IDENTITY_THRESHOLDS:
                row[f"cluster_{int(threshold * 100)}"] = greedy_cluster_ratio(
                    distances,
                    identity_threshold=threshold,
                )
            rows.append(row)
    values = pd.DataFrame(rows)
    summary = values.groupby("iteration", sort=True).agg(
        ned=("nearest_neighbor_ned", "median"),
        ned_lower=("nearest_neighbor_ned", lambda x: np.quantile(x, 0.025)),
        ned_upper=("nearest_neighbor_ned", lambda x: np.quantile(x, 0.975)),
        cluster=("cluster_50", "median"),
        cluster_lower=("cluster_50", lambda x: np.quantile(x, 0.025)),
        cluster_upper=("cluster_50", lambda x: np.quantile(x, 0.975)),
    )
    x = summary.index.to_numpy(dtype=float)
    figure, left = plt.subplots(figsize=(8.0, 5.0))
    right = left.twinx()
    left.fill_between(x, summary.ned_lower, summary.ned_upper, color=RAW_COLOR, alpha=0.16, linewidth=0)
    right.fill_between(x, summary.cluster_lower, summary.cluster_upper, color=COMPARISON_COLOR, alpha=0.16, linewidth=0)
    first = left.plot(x, summary.ned, color=RAW_COLOR, marker="o", markersize=5, linewidth=2.4, label="Nearest-neighbor NED")[0]
    second = right.plot(x, summary.cluster, color=COMPARISON_COLOR, marker="s", markersize=5, linewidth=2.4, label="Cluster ratio")[0]
    left.set_xlabel("Iteration", fontsize=AXIS_SIZE)
    left.set_ylabel("Nearest-neighbor NED", fontsize=AXIS_SIZE, color=RAW_COLOR)
    right.set_ylabel("Cluster ratio", fontsize=AXIS_SIZE, color=COMPARISON_COLOR)
    left.set_xlim(-0.3, 28.3)
    left.set_xticks(np.arange(0, 29, 2))
    left.set_xticks(np.arange(29), minor=True)
    for axis in (left, right):
        axis.set_ylim(0.0, 1.04)
        axis.set_yticks(np.arange(0.0, 1.01, 0.2))
        style_axis(axis)
    left.tick_params(axis="y", colors=RAW_COLOR)
    right.tick_params(axis="y", colors=COMPARISON_COLOR)
    left.legend(handles=(first, second), frameon=False, fontsize=LEGEND_SIZE, loc="lower left")
    figure.tight_layout()
    save_figure(
        figure,
        output_root / "figure_03_a_sequence_diversity",
        "sequence_diversity_trajectory",
    )

    figure, (ned_axis, cluster_axis) = plt.subplots(
        2,
        1,
        figsize=(8.0, 7.4),
        sharex=True,
    )
    ned_axis.fill_between(
        x,
        summary.ned_lower,
        summary.ned_upper,
        color=RAW_COLOR,
        alpha=0.18,
        linewidth=0,
    )
    ned_axis.plot(
        x,
        summary.ned,
        color=RAW_COLOR,
        marker="o",
        markersize=5,
        linewidth=2.4,
    )
    ned_axis.axhline(
        summary.ned.iloc[0],
        color="#777777",
        linestyle="--",
        linewidth=1.4,
    )
    ned_axis.set_ylabel("Nearest-neighbor NED", fontsize=AXIS_SIZE)

    threshold_colors = ("#0072B2", "#009E73", "#E69F00", "#CC79A7")
    for threshold, color in zip(
        IDENTITY_THRESHOLDS,
        threshold_colors,
        strict=True,
    ):
        column = f"cluster_{int(threshold * 100)}"
        grouped = values.groupby("iteration", sort=True)[column]
        median = grouped.median().to_numpy(dtype=float)
        lower = grouped.quantile(0.025).to_numpy(dtype=float)
        upper = grouped.quantile(0.975).to_numpy(dtype=float)
        cluster_axis.fill_between(
            x,
            lower,
            upper,
            color=color,
            alpha=0.10,
            linewidth=0,
        )
        cluster_axis.plot(
            x,
            median,
            color=color,
            marker="o",
            markersize=4,
            linewidth=2.0,
            label=f"{threshold:.0%} identity",
        )
    cluster_axis.set_xlabel("Iteration", fontsize=AXIS_SIZE)
    cluster_axis.set_ylabel("Cluster ratio", fontsize=AXIS_SIZE)
    cluster_axis.set_ylim(0.0, 1.04)
    cluster_axis.legend(
        frameon=False,
        fontsize=LEGEND_SIZE,
        ncols=2,
        loc="lower right",
    )
    cluster_axis.set_xlim(-0.3, 28.3)
    cluster_axis.set_xticks(np.arange(0, 29, 2))
    cluster_axis.set_xticks(np.arange(29), minor=True)
    for axis in (ned_axis, cluster_axis):
        style_axis(axis)
    figure.tight_layout()
    save_figure(
        figure,
        output_root / "figure_03_a_sequence_diversity",
        "sequence_diversity_multithreshold",
    )


def plot_shift(
    reference: Sequence[str],
    candidates: Sequence[str],
    *,
    reference_label: str,
    output_dir: Path,
    stem: str,
) -> None:
    """Plot one length-matched 2-mer entropy-shift panel."""
    shift_plot.AXIS_LABEL_SIZE = AXIS_SIZE
    shift_plot.TICK_LABEL_SIZE = TICK_SIZE
    shift_plot.ANNOTATION_SIZE = ANNOTATION_SIZE
    shift_plot.FRAME_LINE_WIDTH = FRAME_WIDTH
    shift = shift_plot._entropy_shift(
        shift_plot._kmer_counts(candidates),
        shift_plot._kmer_counts(reference),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "tiff"):
        shift_plot._plot_shift(
            shift,
            reference_label,
            output_dir / f"{stem}.{extension}",
        )


def descriptor_values(sequences: Sequence[str], source: str) -> pd.DataFrame:
    """Calculate existing physicochemical descriptors for one cohort."""
    return pd.DataFrame(_sequence_values(source, sequence) for sequence in sequences)


def plot_violin(
    frames: Sequence[pd.DataFrame],
    *,
    column: str,
    ylabel: str,
    output_dir: Path,
    stem: str,
) -> None:
    """Plot one three-cohort physicochemical distribution."""
    datasets = [frame[column].to_numpy(dtype=float) for frame in frames]
    if not all(np.isfinite(dataset).all() for dataset in datasets):
        raise ValueError(f"Non-finite values were found for {column}.")
    figure, axis = plt.subplots(figsize=(6.4, 5.2))
    colors = (REFERENCE_COLOR, DBAASP_COLOR, SCTH_COLOR)
    violin = axis.violinplot(
        datasets,
        positions=(0, 1, 2),
        widths=0.72,
        showextrema=False,
        points=200,
    )
    for body, color in zip(violin["bodies"], colors, strict=True):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.60)
    axis.boxplot(
        datasets,
        positions=(0, 1, 2),
        widths=0.13,
        patch_artist=True,
        showfliers=False,
        manage_ticks=False,
        boxprops={"facecolor": "white", "linewidth": 1.3},
        medianprops={"color": "black", "linewidth": 1.6},
        whiskerprops={"linewidth": 1.3},
        capprops={"linewidth": 1.3},
    )
    axis.set_xticks((0, 1, 2), ("real-AMP", "DBAASP", "STCH-AMP"))
    axis.set_ylabel(ylabel, fontsize=AXIS_SIZE)
    axis.set_xlim(-0.6, 2.6)
    style_axis(axis)
    figure.tight_layout()
    save_figure(figure, output_dir, stem)


def mean_composition(sequences: Sequence[str]) -> np.ndarray:
    """Return the equal-sequence-weight amino-acid composition."""
    residue_index = {residue: index for index, residue in enumerate(AMINO_ACIDS)}
    composition = np.zeros((len(sequences), len(AMINO_ACIDS)), dtype=float)
    for row, sequence in enumerate(sequences):
        for residue, count in Counter(sequence).items():
            composition[row, residue_index[residue]] = count / len(sequence)
    return composition.mean(axis=0)


def plot_composition(
    reference: Sequence[str],
    candidates: Sequence[str],
    output_root: Path,
) -> None:
    """Plot real-AMP and SCTH-AMP amino-acid frequencies."""
    positions = np.arange(len(AMINO_ACIDS), dtype=float)
    width = 0.36
    figure, axis = plt.subplots(figsize=(8.4, 5.0))
    axis.bar(positions - width / 2, mean_composition(reference), width=width, color=REFERENCE_COLOR, edgecolor="white", linewidth=0.5, label="real-AMP")
    axis.bar(positions + width / 2, mean_composition(candidates), width=width, color=SCTH_COLOR, edgecolor="white", linewidth=0.5, label="SCTH-AMP")
    axis.set_xticks(positions, list(AMINO_ACIDS))
    axis.set_xlim(-0.65, len(AMINO_ACIDS) - 0.35)
    axis.set_xlabel("Amino acid", fontsize=AXIS_SIZE)
    axis.set_ylabel("Frequency", fontsize=AXIS_SIZE)
    style_axis(axis)
    axis.legend(frameon=False, fontsize=LEGEND_SIZE, ncols=2, loc="upper right")
    figure.tight_layout()
    save_figure(
        figure,
        output_root / "figure_03_h_amino_acid_frequency",
        "amino_acid_frequency",
    )


def plot_umap(
    root: Path,
    reference: Sequence[str],
    candidates: Sequence[str],
    output_root: Path,
    *,
    checkpoint: Path,
    device: str,
    batch_size: int,
) -> None:
    """Plot a joint frozen-ESM-2/PCA/UMAP sequence space."""
    model, alphabet, torch, torch_device = _load_esm_model(
        checkpoint,
        device_name=device,
        use_fp16=True,
    )
    sequences = [*reference, *candidates]
    embeddings = _embed_sequences(
        sequences,
        model=model,
        alphabet=alphabet,
        torch=torch,
        device=torch_device,
        batch_size=batch_size,
    )
    coordinates = _joint_umap(
        embeddings,
        pca_components=50,
        n_neighbors=30,
        min_dist=0.15,
        metric="cosine",
        random_seed=17,
    )
    reference_count = len(reference)
    colors = np.empty((len(sequences), 4), dtype=float)
    colors[:reference_count] = to_rgba("#66B2E4", alpha=0.38)
    colors[reference_count:] = to_rgba("#E96B86", alpha=0.58)
    sizes = np.full(len(sequences), 7.0)
    sizes[:reference_count] = 5.5
    order = np.random.default_rng(RAW_SEED).permutation(len(sequences))
    figure, axis = plt.subplots(figsize=(8.0, 5.8))
    axis.scatter(coordinates[order, 0], coordinates[order, 1], s=sizes[order], color=colors[order], edgecolors="none", linewidths=0, rasterized=True)
    axis.set_xlabel("UMAP 1", fontsize=AXIS_SIZE)
    axis.set_ylabel("UMAP 2", fontsize=AXIS_SIZE)
    axis.set_xticks([])
    axis.set_yticks([])
    style_axis(axis)
    handles = (
        Line2D([], [], linestyle="none", marker="o", markersize=7, markerfacecolor="#66B2E4", markeredgecolor="none", label="DBAASP"),
        Line2D([], [], linestyle="none", marker="o", markersize=7, markerfacecolor="#E96B86", markeredgecolor="none", label="SCTH-AMP"),
    )
    axis.legend(handles=handles, frameon=False, fontsize=LEGEND_SIZE, loc="upper right")
    figure.tight_layout()
    save_figure(
        figure,
        output_root / "figure_03_b_sequence_space",
        "dbaasp_sequence_space_umap",
    )


def main() -> None:
    """Generate Figure 3a--h from one shared experiment_00 cohort."""
    root = Path(__file__).resolve().parents[4]
    args = parse_args(root)
    if args.skip_umap and args.umap_only:
        raise ValueError("--skip-umap and --umap-only cannot be used together.")
    configure_font(root)
    by_iteration, raw_sequences = load_raw_sequences(args.experiment_dir)
    real_amp, dbaasp = load_references(root)
    if not args.umap_only:
        final_candidates = read_sequences(
            args.experiment_dir
            / "generation"
            / "final_harvest"
            / "final_harvest_candidates.csv"
        )
        raw_real = sample_to_lengths(raw_sequences, real_amp, seed=RAW_SEED)
        raw_dbaasp = sample_to_lengths(raw_sequences, dbaasp, seed=RAW_SEED + 1)

        plot_diversity(by_iteration, args.output_root)
        plot_shift(real_amp, raw_real, reference_label="real-AMP", output_dir=args.output_root / "figure_03_c_real_amp_2mer_shift", stem="real_amp_2mer_shift")
        plot_shift(dbaasp, raw_dbaasp, reference_label="DBAASP", output_dir=args.output_root / "figure_03_d_dbaasp_2mer_shift", stem="dbaasp_2mer_shift")

        real_values = descriptor_values(real_amp, "real-AMP")
        dbaasp_values = descriptor_values(dbaasp, "DBAASP")
        raw_values = descriptor_values(raw_real, "OurMethod")
        frames = (real_values, dbaasp_values, raw_values)
        plot_violin(frames, column="charge_ph7", ylabel="Charge", output_dir=args.output_root / "figure_03_e_charge_distribution", stem="charge_distribution")
        plot_violin(frames, column="hydrophobic_moment_eisenberg", ylabel="Hydrophobic moment", output_dir=args.output_root / "figure_03_f_hydrophobic_moment", stem="hydrophobic_moment_distribution")
        plot_violin(frames, column="isoelectric_point", ylabel="Isoelectric point", output_dir=args.output_root / "figure_03_g_isoelectric_point", stem="isoelectric_point_distribution")
        plot_composition(real_amp, raw_real, args.output_root)
        length_frames = tuple(
            pd.DataFrame({"length": [len(sequence) for sequence in sequences]})
            for sequences in (real_amp, dbaasp, final_candidates)
        )
        plot_violin(
            length_frames,
            column="length",
            ylabel="Sequence length",
            output_dir=args.output_root / "figure_03_i_length_distribution",
            stem="length_distribution",
        )

    if not args.skip_umap:
        final_candidates = read_sequences(
            args.experiment_dir
            / "generation"
            / "final_harvest"
            / "final_harvest_candidates.csv"
        )
        umap_reference, _ = pairwise_length_match(
            dbaasp,
            final_candidates,
            seed=REFERENCE_SEED,
        )
        umap_raw = sample_to_lengths(raw_sequences, umap_reference, seed=RAW_SEED)
        plot_umap(
            root,
            umap_reference,
            umap_raw,
            args.output_root,
            checkpoint=args.checkpoint,
            device=args.device,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
