"""Prepare balanced raw proposals and plot STREME protein motif matrices."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, transforms
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
import numpy as np

ROOT = Path(__file__).resolve().parents[7]
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output" / "experiment_16" / "motifs"
FIGURES = HERE / "figures" / "experiment_16"
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
SEED = 20260905


def prepare() -> None:
    """Sample each iteration equally without applying property selection."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selected = []
    counts = {}
    for iteration in range(20):
        paths = sorted((ROOT / "versions/baseline/outputs/experiment_16/intermediate/cycles" /
                        f"cycle_{iteration:03d}/proposal_batches").glob("*.csv"))
        sequences = []
        for path in paths:
            with path.open(encoding="utf-8", newline="") as handle:
                sequences.extend(row["sequence"].strip() for row in csv.DictReader(handle))
        if len(sequences) < 1000 or any(set(s) - set(ALPHABET) for s in sequences):
            raise ValueError(f"Invalid raw cohort at iteration {iteration}")
        counts[iteration] = len(sequences)
        for index, sequence in enumerate(random.Random(SEED + iteration).sample(sequences, 1000)):
            selected.append((f"cycle{iteration:02d}_{index:04d}", sequence))
    with (OUTPUT / "raw_balanced.fasta").open("w", encoding="utf-8") as handle:
        for name, sequence in selected:
            handle.write(f">{name}\n{sequence}\n")
    (OUTPUT / "sampling.json").write_text(json.dumps({
        "seed": SEED, "per_iteration": 1000, "total_sample": len(selected),
        "raw_counts": counts, "stage": "raw proposal_batches before selection",
        "control": "STREME order-0 shuffle preserves each peptide composition",
    }, indent=2), encoding="utf-8")


def plot() -> None:
    """Draw the four pre-specified discoveries and label validation status."""
    text = (OUTPUT / "streme" / "streme.txt").read_text(encoding="utf-8")
    motifs = []
    for block in re.split(r"\nMOTIF ", text)[1:]:
        lines = block.splitlines()
        header_index = next(i for i, line in enumerate(lines) if line.startswith("letter-probability matrix:"))
        header = lines[header_index]
        width = int(re.search(r"w=\s*(\d+)", header)[1])
        evalue = float(re.search(r"E=\s*([^ ]+)", header)[1])
        sites = float(re.search(r"nsites=\s*([^ ]+)", header)[1])
        matrix = np.array([[float(x) for x in line.split()]
                           for line in lines[header_index + 1:header_index + 1 + width]])
        if matrix.shape != (width, 20) or not np.allclose(matrix.sum(axis=1), 1, atol=1e-4):
            raise ValueError("Invalid STREME matrix")
        motifs.append((lines[0], width, evalue, sites, matrix))
    displayed = motifs[:4]
    if not displayed:
        raise ValueError("STREME reported no motif matrices.")
    font_manager.fontManager.addfont(str(ROOT / "Arial.ttf"))
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
    fig, axes = plt.subplots(len(displayed), 1, figsize=(9, 2.5 * len(displayed)), squeeze=False)
    colors = {a: "#525252" for a in ALPHABET}
    colors.update({a: "#3274A1" for a in "KRH"})
    colors.update({a: "#C65F5F" for a in "DE"})
    colors.update({a: "#499568" for a in "STNQ"})
    colors.update({a: "#9673A6" for a in "GP"})
    colors["C"] = "#C09A3D"
    summary = []
    for ax, (name, width, evalue, sites, matrix) in zip(axes[:, 0], displayed):
        information = math.log2(20) + np.sum(matrix * np.log2(np.maximum(matrix, 1e-300)), axis=1)
        for position, probabilities in enumerate(matrix):
            bottom = 0.0
            for index in np.argsort(probabilities):
                probability = probabilities[index]
                height = probability * information[position]
                if probability >= 0.01 and height > 0:
                    letter = TextPath((0, 0), ALPHABET[index], size=1,
                                      prop=font_manager.FontProperties(family="DejaVu Sans Mono", weight="bold"))
                    box = letter.get_extents()
                    transform = (transforms.Affine2D().translate(-box.x0, -box.y0)
                                 .scale(0.78 / box.width, height / box.height)
                                 .translate(position + 0.61, bottom))
                    ax.add_patch(PathPatch(letter, transform=transform + ax.transData,
                                           facecolor=colors[ALPHABET[index]], linewidth=0))
                bottom += height
        ax.set(xlim=(0.45, width + 0.55), ylim=(0, math.log2(20)),
               xticks=range(1, width + 1), yticks=range(5), ylabel="bits", xlabel="Motif position")
        status = "E <= 0.05" if evalue <= 0.05 else "Not significant (E > 0.05)"
        ax.set_title(f"{name.split()[0]}   |   E = {evalue:.2g}   |   Sites = {sites:g}   |   Width = {width}\n{status}", fontsize=11)
        ax.tick_params(direction="in", labelsize=10)
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)
        summary.append({"motif": name, "width": width, "E_value": evalue,
                        "STREME_nsites": sites, "significant_E_0.05": evalue <= 0.05})
    fig.tight_layout(h_pad=2)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png", "tiff"):
        fig.savefig(FIGURES / f"motif_logo.{extension}", dpi=500, bbox_inches="tight")
    plt.close(fig)
    (OUTPUT / "displayed_motifs.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "plot"))
    args = parser.parse_args()
    prepare() if args.action == "prepare" else plot()
