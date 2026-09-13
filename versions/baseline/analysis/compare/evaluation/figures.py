"""Create publication-oriented figures from the common comparison tables."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


_PALETTE = (
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#72B7B2",
    "#B279A2",
    "#FF9DA6",
    "#9D755D",
    "#BAB0AC",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _save_figure(figure: object, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def _method_order(summary_rows: Sequence[Mapping[str, str]]) -> list[str]:
    return [str(row["method"]) for row in summary_rows]


def _valid_by_method(
    sequence_rows: Sequence[Mapping[str, str]],
    methods: Sequence[str],
) -> dict[str, list[Mapping[str, str]]]:
    grouped = {method: [] for method in methods}
    for row in sequence_rows:
        if str(row.get("evaluable", "")).lower() != "true":
            continue
        method = str(row["method"])
        if method in grouped:
            grouped[method].append(row)
    return grouped


def plot_physicochemical_distributions(
    sequence_rows: Sequence[Mapping[str, str]],
    methods: Sequence[str],
    output_stem: Path,
) -> None:
    """Plot four model-agnostic physicochemical descriptor distributions."""

    grouped = _valid_by_method(sequence_rows, methods)
    panels = (
        ("length", "Length (aa)"),
        ("charge_ph7", "Net charge at pH 7"),
        ("hydrophobicity_eisenberg", "Hydrophobicity"),
        ("hydrophobic_moment_eisenberg", "Hydrophobic moment"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for axis, (column, label) in zip(axes.flat, panels):
        values = [
            [float(row[column]) for row in grouped[method]]
            for method in methods
        ]
        box = axis.boxplot(
            values,
            tick_labels=methods,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.2},
        )
        for patch, color in zip(box["boxes"], _PALETTE):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        axis.set_ylabel(label)
        axis.tick_params(axis="x", rotation=30)
        axis.grid(axis="y", alpha=0.2)
    _save_figure(figure, output_stem)


def plot_predicted_objective_space(
    sequence_rows: Sequence[Mapping[str, str]],
    methods: Sequence[str],
    output_stem: Path,
    *,
    mic_target: float = 16.0,
    hc50_target: float = 100.0,
) -> None:
    """Plot every fixed comparison cohort under shared MIC/HC50 predictors."""

    grouped = _valid_by_method(sequence_rows, methods)
    figure, axis = plt.subplots(figsize=(8.2, 6.4), constrained_layout=True)
    for method, color in zip(methods, _PALETTE):
        rows = grouped[method]
        mic = np.asarray([float(row["robust_broad_mic_um"]) for row in rows])
        hc50 = np.asarray([float(row["robust_hc50_um"]) for row in rows])
        small_final_set = len(rows) <= 50
        axis.scatter(
            mic,
            hc50,
            s=42 if small_final_set else 13,
            alpha=0.9 if small_final_set else 0.35,
            edgecolors="black" if small_final_set else "none",
            linewidths=0.5 if small_final_set else 0.0,
            marker="D" if small_final_set else "o",
            zorder=3 if small_final_set else 2,
            label=f"{method} (n={len(rows)})",
            color=color,
        )
    axis.axvline(mic_target, color="black", linestyle="--", linewidth=1.0)
    axis.axhline(hc50_target, color="black", linestyle="--", linewidth=1.0)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Predicted robust broad MIC (µM; lower is better)")
    axis.set_ylabel("Predicted robust HC50 (µM; higher is better)")
    axis.grid(alpha=0.2, which="both")
    axis.legend(frameon=False, fontsize=8, ncols=2)
    _save_figure(figure, output_stem)


def plot_target_relative_objectives(
    sequence_rows: Sequence[Mapping[str, str]],
    methods: Sequence[str],
    output_stem: Path,
    *,
    mic_target: float = 16.0,
    hc50_target: float = 100.0,
) -> None:
    """Plot two dimensionless minimized objectives with the ideal at lower left."""

    if mic_target <= 0.0 or hc50_target <= 0.0:
        raise ValueError("MIC and HC50 targets must be positive.")
    grouped = _valid_by_method(sequence_rows, methods)
    figure, axis = plt.subplots(figsize=(8.2, 6.4), constrained_layout=True)
    for method, color in zip(methods, _PALETTE):
        rows = grouped[method]
        mic_objective = np.asarray(
            [float(row["robust_broad_mic_um"]) / mic_target for row in rows]
        )
        hemolysis_risk = np.asarray(
            [hc50_target / float(row["robust_hc50_um"]) for row in rows]
        )
        if np.any(mic_objective <= 0.0) or np.any(hemolysis_risk <= 0.0):
            raise ValueError(
                f"Method {method!r} contains non-positive target-relative values."
            )
        small_final_set = len(rows) <= 50
        axis.scatter(
            mic_objective,
            hemolysis_risk,
            s=42 if small_final_set else 13,
            alpha=0.9 if small_final_set else 0.35,
            edgecolors="black" if small_final_set else "none",
            linewidths=0.5 if small_final_set else 0.0,
            marker="D" if small_final_set else "o",
            zorder=3 if small_final_set else 2,
            label=f"{method} (n={len(rows)})",
            color=color,
        )
    axis.axvline(1.0, color="black", linestyle="--", linewidth=1.0)
    axis.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel(
        "Target-relative antibacterial-activity objective "
        "(robust broad MIC / 16 µM; lower is better)"
    )
    axis.set_ylabel(
        "Target-relative hemolysis-risk objective "
        "(100 µM / robust HC50; lower is better)"
    )
    axis.grid(alpha=0.2, which="both")
    axis.legend(frameon=False, fontsize=8, ncols=2)
    _save_figure(figure, output_stem)


def plot_summary_rates(
    summary_rows: Sequence[Mapping[str, str]],
    output_stem: Path,
) -> None:
    """Plot final-set quality and common target attainment fractions."""

    methods = _method_order(summary_rows)
    metrics = (
        ("unique_fraction", "Unique"),
        ("novelty_fraction", "Novel"),
        ("mic_pass_fraction", "MIC ≤ target"),
        ("hc50_pass_fraction", "HC50 ≥ target"),
        ("both_pass_fraction", "Both targets"),
    )
    x_positions = np.arange(len(methods), dtype=np.float64)
    width = 0.15
    figure, axis = plt.subplots(figsize=(11, 5.8), constrained_layout=True)
    for metric_index, (column, label) in enumerate(metrics):
        offset = (metric_index - (len(metrics) - 1) / 2.0) * width
        values = [float(row[column]) for row in summary_rows]
        axis.bar(x_positions + offset, values, width=width, label=label)
    axis.set_xticks(x_positions, methods, rotation=25, ha="right")
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("Fraction of fixed comparison cohort")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False, ncols=3)
    _save_figure(figure, output_stem)


def plot_posthoc_hypervolume(
    summary_rows: Sequence[Mapping[str, str]],
    output_stem: Path,
) -> None:
    """Plot common-evaluator HV without implying native Pareto optimization."""

    methods = _method_order(summary_rows)
    values = [float(row["equal_size_hypervolume"]) for row in summary_rows]
    figure, axis = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
    positions = np.arange(len(methods))
    axis.bar(positions, values, color=_PALETTE[: len(methods)])
    axis.set_xticks(positions, methods, rotation=25, ha="right")
    axis.set_ylabel("Post-hoc equal-size hypervolume")
    axis.grid(axis="y", alpha=0.2)
    sample_size = min(int(row["valid_count"]) for row in summary_rows)
    axis.set_title(
        f"Shared MIC/HC50 evaluator (equal n={sample_size}); "
        "not a native training objective"
    )
    _save_figure(figure, output_stem)


def create_all_figures(
    results_dir: Path,
    *,
    mic_target: float = 16.0,
    hc50_target: float = 100.0,
) -> list[str]:
    """Create the standard figure set and return output stems."""

    results_dir = results_dir.resolve()
    sequence_rows = _read_csv(results_dir / "final_sequences.csv")
    summary_rows = _read_csv(results_dir / "summary.csv")
    methods = _method_order(summary_rows)
    figure_dir = results_dir / "figures"
    outputs = [
        figure_dir / "physicochemical_distributions",
        figure_dir / "predicted_mic_hc50",
        figure_dir / "target_relative_mic_hemolysis_objectives",
        figure_dir / "final_set_rates",
        figure_dir / "posthoc_equal_size_hypervolume",
    ]
    plot_physicochemical_distributions(sequence_rows, methods, outputs[0])
    plot_predicted_objective_space(
        sequence_rows,
        methods,
        outputs[1],
        mic_target=mic_target,
        hc50_target=hc50_target,
    )
    plot_target_relative_objectives(
        sequence_rows,
        methods,
        outputs[2],
        mic_target=mic_target,
        hc50_target=hc50_target,
    )
    plot_summary_rates(summary_rows, outputs[3])
    plot_posthoc_hypervolume(summary_rows, outputs[4])
    return [str(path) for path in outputs]


__all__ = ["create_all_figures"]
