"""Plot the joint UMAP evolution of generated peptide sequence space."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
import umap


SELECTED_CYCLES = (0, 6, 12, 18, 23, 28)
ALL_CYCLES = tuple(range(29))
MIC_COLUMNS = (
    "robust_log10_MIC_Escherichia coli",
    "robust_log10_MIC_Pseudomonas aeruginosa",
    "robust_log10_MIC_Staphylococcus aureus",
)
HC50_COLUMN = "robust_log10_hc50"
SELECTED_SAMPLE_SIZE = 2_500
ALL_CYCLE_SAMPLE_SIZE = 500
RANDOM_SEED = 2029
SVD_COMPONENTS = 50
CYCLE_COLORS = {
    0: "#79C7F2",
    6: "#3F6FD9",
    12: "#E879E7",
    18: "#2FBF48",
    23: "#F28E0B",
    28: "#E31A1C",
}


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


def load_sampled_candidates(
    experiment_dir: Path,
    cycles: tuple[int, ...],
    sample_size: int,
) -> tuple[pd.DataFrame, dict[int, float]]:
    """Load equal random samples and full-cohort predicted pass rates."""
    required_columns = ["sequence", *MIC_COLUMNS, HC50_COLUMN]
    rng = np.random.default_rng(RANDOM_SEED)
    samples: list[pd.DataFrame] = []
    pass_rates: dict[int, float] = {}
    for cycle in cycles:
        source = (
            experiment_dir
            / "intermediate"
            / "cycles"
            / f"cycle_{cycle:03d}"
            / "basic_candidates.csv"
        )
        if not source.is_file():
            raise FileNotFoundError(f"Cycle {cycle} candidates were not found: {source}")
        candidates = pd.read_csv(source, usecols=required_columns)
        if len(candidates) < sample_size:
            raise ValueError(
                f"Cycle {cycle} contains {len(candidates)} candidates; "
                f"at least {sample_size} are required."
            )
        if candidates["sequence"].isna().any():
            raise ValueError(f"Cycle {cycle} contains missing sequences: {source}")

        mic_values = candidates.loc[:, MIC_COLUMNS].apply(
            pd.to_numeric,
            errors="raise",
        )
        hc50_values = pd.to_numeric(candidates[HC50_COLUMN], errors="raise")
        candidates = candidates.assign(
            predicted_pass=mic_values.le(1.0).any(axis="columns")
            & hc50_values.ge(2.0),
            cycle=cycle,
        )
        pass_rates[cycle] = float(candidates["predicted_pass"].mean() * 100.0)
        sample_indices = rng.choice(len(candidates), size=sample_size, replace=False)
        samples.append(
            candidates.iloc[sample_indices][
                ["sequence", "predicted_pass", "cycle"]
            ].copy()
        )
    return pd.concat(samples, ignore_index=True), pass_rates


def embed_sequences(sequences: pd.Series) -> np.ndarray:
    """Jointly embed peptide 2-mer and 3-mer TF-IDF representations."""
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 3),
        lowercase=False,
        min_df=2,
        norm="l2",
    )
    features = vectorizer.fit_transform(sequences.astype(str))
    component_count = min(SVD_COMPONENTS, min(features.shape) - 1)
    if component_count < 2:
        raise ValueError(f"Sequence feature matrix is too small: {features.shape}")
    reduced = TruncatedSVD(
        n_components=component_count,
        random_state=RANDOM_SEED,
    ).fit_transform(features)
    reducer = umap.UMAP(
        n_neighbors=30,
        min_dist=0.25,
        n_components=2,
        metric="euclidean",
        random_state=RANDOM_SEED,
        n_jobs=1,
    )
    return reducer.fit_transform(reduced)


def main() -> None:
    """Create a joint sequence-space evolution figure."""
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

    candidates, pass_rates = load_sampled_candidates(
        args.experiment_dir,
        SELECTED_CYCLES,
        SELECTED_SAMPLE_SIZE,
    )
    coordinates = embed_sequences(candidates["sequence"])
    candidates = candidates.assign(umap_1=coordinates[:, 0], umap_2=coordinates[:, 1])

    figure, axis = plt.subplots(figsize=(8.2, 6.3))
    for order, cycle in enumerate(SELECTED_CYCLES):
        cycle_data = candidates.loc[candidates["cycle"] == cycle]
        axis.scatter(
            cycle_data["umap_1"],
            cycle_data["umap_2"],
            s=9 if cycle == 0 else 11,
            color=CYCLE_COLORS[cycle],
            alpha=0.30 if cycle == 0 else 0.62,
            linewidths=0,
            rasterized=True,
            label=f"Iteration {cycle} ({pass_rates[cycle]:.2f}%)",
            zorder=order + 1,
        )
    axis.set_xlabel("UMAP 1", fontsize=18)
    axis.set_ylabel("UMAP 2", fontsize=18)
    axis.tick_params(
        axis="both",
        direction="in",
        labelsize=14,
        length=6,
        width=1.4,
    )
    for spine in axis.spines.values():
        spine.set_linewidth(1.4)
    axis.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#D0D0D0",
        framealpha=0.92,
        fontsize=14,
        markerscale=1.7,
    )
    axis.text(
        0.02,
        0.03,
        "Legend values: predicted pass rate",
        transform=axis.transAxes,
        fontsize=12,
    )
    figure.tight_layout()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "tiff"):
        figure.savefig(
            args.output_dir / f"sequence_space_evolution.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)

    all_candidates, _ = load_sampled_candidates(
        args.experiment_dir,
        ALL_CYCLES,
        ALL_CYCLE_SAMPLE_SIZE,
    )
    all_coordinates = embed_sequences(all_candidates["sequence"])
    all_candidates = all_candidates.assign(
        umap_1=all_coordinates[:, 0],
        umap_2=all_coordinates[:, 1],
    ).sample(frac=1.0, random_state=RANDOM_SEED)

    figure, axis = plt.subplots(figsize=(8.2, 6.3))
    points = axis.scatter(
        all_candidates["umap_1"],
        all_candidates["umap_2"],
        c=all_candidates["cycle"],
        cmap="turbo",
        vmin=ALL_CYCLES[0],
        vmax=ALL_CYCLES[-1],
        s=10,
        alpha=0.58,
        linewidths=0,
        rasterized=True,
    )
    axis.set_xlabel("UMAP 1", fontsize=18)
    axis.set_ylabel("UMAP 2", fontsize=18)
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
    colorbar.set_ticks(np.arange(0, 29, 4))
    colorbar.ax.tick_params(direction="in", labelsize=14)
    figure.tight_layout()

    for extension in ("pdf", "tiff"):
        figure.savefig(
            args.output_dir / f"sequence_space_all_cycles_colorbar.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)


if __name__ == "__main__":
    main()
