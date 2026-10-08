"""Create Nature-style MIC/HC50 comparison figures from frozen predictions."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import NormalDist
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd


METHOD_ORDER = (
    "OurMethod",
    "MOFormer",
    "PepZOO",
    "SoftPrompt-MCLAMP",
    "HydrAMP",
    "PepGAN",
    "PepCVAE",
    "BasicCVAE",
    "LSTM",
    "Random",
)
METHOD_COLOURS = {
    "OurMethod": "#0072B2",
    "MOFormer": "#AA4499",
    "PepZOO": "#EE7733",
    "SoftPrompt-MCLAMP": "#E69F00",
    "HydrAMP": "#56B4E9",
    "PepGAN": "#009E73",
    "PepCVAE": "#D55E00",
    "BasicCVAE": "#CC79A7",
    "LSTM": "#F0E442",
    "Random": "#767676",
}
PANEL_SPECS = (
    ("mic_sa_um", r"$\it{S.\ aureus}$ ATCC 25923", "Predicted MIC (µM)"),
    ("mic_ec_um", r"$\it{E.\ coli}$ ATCC 25922", "Predicted MIC (µM)"),
    (
        "mic_pa_um",
        r"$\it{P.\ aeruginosa}$ ATCC 27853",
        "Predicted MIC (µM)",
    ),
    ("hc50_um", "Hemolytic concentration", "Predicted HC50 (µM)"),
)
PREDICTION_COLUMNS = tuple(spec[0] for spec in PANEL_SPECS)
FIGURE_WIDTH_INCHES = 183.0 / 25.4
FIGURE_HEIGHT_INCHES = 135.0 / 25.4
BOXEN_FIGURE_HEIGHT_INCHES = 155.0 / 25.4
MIC_THRESHOLD_UM = 10.0
HC50_THRESHOLD_UM = 100.0
THRESHOLD_SPECS = (
    ("mic_sa_um", r"$\it{S.\ aureus}$ MIC", MIC_THRESHOLD_UM, True),
    ("mic_ec_um", r"$\it{E.\ coli}$ MIC", MIC_THRESHOLD_UM, True),
    ("mic_pa_um", r"$\it{P.\ aeruginosa}$ MIC", MIC_THRESHOLD_UM, True),
    ("hc50_um", "HC50", HC50_THRESHOLD_UM, False),
)
OUTPUT_STEMS = (
    "mic_hc50_distributions",
    "mic_hc50_threshold_curves",
    "mic_hc50_threshold_rates",
)
METHOD_LABELS = {
    "OurMethod": "STCH-AMP",
    "SoftPrompt-MCLAMP": "SoftPrompt-\nMCLAMP",
}


def _emphasize_stch_amp_tick_labels(
    axis: Axes,
    method_order: Sequence[str],
) -> None:
    """Highlight the STCH-AMP tick without changing the other method labels."""

    for tick_label, method in zip(axis.get_xticklabels(), method_order):
        if method == "OurMethod":
            tick_label.set_color(METHOD_COLOURS[method])
            tick_label.set_fontweight("bold")


def _project_root() -> Path:
    return Path(__file__).resolve().parents[5]


def load_predictions(path: Path) -> pd.DataFrame:
    """Read and validate one frozen prediction table."""

    if not path.is_file():
        raise FileNotFoundError(f"Prediction table does not exist: {path}")
    predictions = pd.read_csv(path)
    required = {"method", "sequence", *PREDICTION_COLUMNS}
    missing_columns = sorted(required.difference(predictions.columns))
    if missing_columns:
        raise ValueError(f"Prediction table is missing columns: {missing_columns}.")
    if predictions.empty:
        raise ValueError("Prediction table is empty.")

    methods = set(predictions["method"].astype(str))
    expected_methods = set(METHOD_ORDER)
    unexpected_methods = sorted(methods.difference(expected_methods))
    if unexpected_methods:
        raise ValueError(
            f"Prediction methods are unknown: {unexpected_methods}."
        )

    for column in PREDICTION_COLUMNS:
        try:
            predictions[column] = pd.to_numeric(predictions[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Prediction column {column!r} is not numeric.") from exc
        values = predictions[column].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError(
                f"Prediction column {column!r} must contain positive finite values."
            )
    return predictions


def _figure_method_order(config: dict[str, object]) -> tuple[str, ...]:
    """Return configured methods that should appear in comparison figures."""

    method_configs = [dict(config["our_method"])]
    method_configs.extend(dict(item) for item in config["baselines"])
    visibility: dict[str, bool] = {}
    for method_config in method_configs:
        method = str(method_config["method"])
        show_in_figures = method_config.get("show_in_figures", True)
        if not isinstance(show_in_figures, bool):
            raise ValueError(f"{method}.show_in_figures must be a boolean.")
        visibility[method] = show_in_figures
    if set(visibility).difference(METHOD_ORDER):
        raise ValueError("Configured methods do not match the frozen scoring methods.")
    visible_methods = tuple(method for method in METHOD_ORDER if visibility.get(method, False))
    if not visible_methods:
        raise ValueError("At least one method must be enabled for figures.")
    return visible_methods


def _threshold_counts(
    predictions: pd.DataFrame,
    *,
    method_order: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return attained and scored counts for the fixed four thresholds."""

    attained = np.zeros((len(method_order), len(THRESHOLD_SPECS)), dtype=int)
    scored = np.zeros(len(method_order), dtype=int)
    for method_index, method in enumerate(method_order):
        method_predictions = predictions.loc[predictions["method"] == method]
        scored[method_index] = len(method_predictions)
        for outcome_index, (column, _, threshold, lower_is_better) in enumerate(
            THRESHOLD_SPECS
        ):
            values = method_predictions[column].to_numpy(dtype=np.float64)
            attained[method_index, outcome_index] = int(
                np.count_nonzero(values <= threshold)
                if lower_is_better
                else np.count_nonzero(values >= threshold)
            )
    return attained, scored


def _wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """Return a two-sided 95% Wilson interval for one threshold rate."""

    if total <= 0:
        raise ValueError("Wilson intervals require a positive scored count.")
    proportion = successes / total
    z_value = NormalDist().inv_cdf(0.975)
    denominator = 1.0 + z_value**2 / total
    centre = (proportion + z_value**2 / (2.0 * total)) / denominator
    half_width = (
        z_value
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z_value**2 / (4.0 * total**2)
        )
        / denominator
    )
    return centre - half_width, centre + half_width


def _decade_bounds(values: np.ndarray) -> tuple[float, float]:
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    return (
        10.0 ** math.floor(math.log10(minimum)),
        10.0 ** math.ceil(math.log10(maximum)),
    )


def _format_decade(value: float, _: int) -> str:
    if value <= 0.0:
        return ""
    exponent = round(math.log10(value))
    if not math.isclose(value, 10.0**exponent, rel_tol=1e-8):
        return ""
    return f"{value:g}" if value < 1.0 else f"{value:,.0f}"


def _style_axis(axis: Axes) -> None:
    axis.grid(False)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["bottom"].set_linewidth(0.5)
    axis.spines["left"].set_linewidth(0.5)
    axis.tick_params(axis="both", which="major", length=2.5, width=0.5)
    axis.tick_params(axis="x", which="minor", length=1.5, width=0.4)
    axis.xaxis.set_major_locator(LogLocator(base=10.0))
    axis.xaxis.set_major_formatter(FuncFormatter(_format_decade))
    axis.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10)))
    axis.xaxis.set_minor_formatter(NullFormatter())


def _style_boxen_axis(axis: Axes) -> None:
    axis.grid(False)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["bottom"].set_linewidth(0.5)
    axis.spines["left"].set_linewidth(0.5)
    axis.tick_params(axis="both", which="major", length=2.5, width=0.5)


def _draw_letter_value_boxes(
    axis: Axes,
    predictions: pd.DataFrame,
    *,
    value_column: str,
    title: str,
    y_label: str,
    y_limits: tuple[float, float],
    method_order: Sequence[str],
) -> None:
    positions = np.arange(len(method_order))
    central_width = 0.72
    for position, method in zip(positions, method_order):
        values = np.log10(
            predictions.loc[
                predictions["method"] == method,
                value_column,
            ].to_numpy(dtype=np.float64)
        )
        depth = max(1, math.floor(math.log2(values.size)) - 3)
        colour = METHOD_COLOURS[method]

        lower_quartile, median, upper_quartile = np.quantile(
            values,
            [0.25, 0.5, 0.75],
        )
        axis.add_patch(
            Rectangle(
                (position - central_width / 2.0, lower_quartile),
                central_width,
                upper_quartile - lower_quartile,
                facecolor=colour,
                edgecolor="#404040",
                linewidth=0.55,
                alpha=0.88,
                zorder=2,
            )
        )

        for level in range(2, depth + 1):
            inner_probability = 0.5**level
            outer_probability = 0.5 ** (level + 1)
            lower_outer, lower_inner, upper_inner, upper_outer = np.quantile(
                values,
                [
                    outer_probability,
                    inner_probability,
                    1.0 - inner_probability,
                    1.0 - outer_probability,
                ],
            )
            width = central_width * 0.72 ** (level - 1)
            for lower, upper in (
                (lower_outer, lower_inner),
                (upper_inner, upper_outer),
            ):
                axis.add_patch(
                    Rectangle(
                        (position - width / 2.0, lower),
                        width,
                        upper - lower,
                        facecolor=colour,
                        edgecolor="#505050",
                        linewidth=0.45,
                        alpha=0.78,
                        zorder=2,
                    )
                )

        axis.plot(
            [position - central_width / 2.0, position + central_width / 2.0],
            [median, median],
            color="#303030",
            linewidth=0.8,
            zorder=3,
        )
        outer_probability = 0.5 ** (depth + 1)
        lower_limit, upper_limit = np.quantile(
            values,
            [outer_probability, 1.0 - outer_probability],
        )
        fliers = values[(values < lower_limit) | (values > upper_limit)]
        axis.scatter(
            np.full(fliers.size, position),
            fliers,
            marker="d",
            s=5.0,
            facecolor="#4a4a4a",
            edgecolor="none",
            linewidth=0.0,
            zorder=1,
        )

    axis.set_ylim(*y_limits)
    axis.set_yticks(
        np.arange(math.ceil(y_limits[0]), math.floor(y_limits[1]) + 1)
    )
    axis.set_xlim(-0.6, len(method_order) - 0.4)
    axis.set_xticks(positions)
    axis.set_xticklabels(
        [METHOD_LABELS.get(method, method) for method in method_order],
        rotation=35,
        ha="right",
        rotation_mode="anchor",
    )
    _emphasize_stch_amp_tick_labels(axis, method_order)
    axis.set_title(title, pad=4.0)
    axis.set_ylabel(y_label, labelpad=3.0)
    _style_boxen_axis(axis)


def _build_boxplot_figure(
    predictions: pd.DataFrame,
    *,
    method_order: Sequence[str],
) -> Figure:
    """Build the fixed four-panel letter-value figure."""

    mic_values = predictions[["mic_sa_um", "mic_ec_um", "mic_pa_um"]].to_numpy(
        dtype=np.float64
    )
    mic_limits = (
        float(math.floor(math.log10(float(np.min(mic_values))))),
        float(math.ceil(math.log10(float(np.max(mic_values))))),
    )
    hc50_values = predictions["hc50_um"].to_numpy(dtype=np.float64)
    hc50_limits = (
        float(math.floor(math.log10(float(np.min(hc50_values))))),
        float(math.ceil(math.log10(float(np.max(hc50_values))))),
    )
    with plt.rc_context(_figure_style()):
        figure, axes = plt.subplots(
            2,
            2,
            figsize=(FIGURE_WIDTH_INCHES, BOXEN_FIGURE_HEIGHT_INCHES),
        )
        for index, (axis, spec) in enumerate(zip(axes.flat, PANEL_SPECS)):
            value_column, title, _ = spec
            is_mic = value_column.startswith("mic_")
            y_label = (
                r"Predicted $\log_{10}(\mathrm{MIC}/\mu\mathrm{M})$"
                if is_mic
                else r"Predicted $\log_{10}(\mathrm{HC50}/\mu\mathrm{M})$"
            )
            _draw_letter_value_boxes(
                axis,
                predictions,
                value_column=value_column,
                title=title,
                y_label=y_label,
                y_limits=mic_limits if is_mic else hc50_limits,
                method_order=method_order,
            )
            _add_panel_label(axis, index)
        figure.subplots_adjust(
            left=0.10,
            right=0.985,
            bottom=0.13,
            top=0.945,
            wspace=0.22,
            hspace=0.62,
        )
    return figure


def _draw_threshold_panel(
    axis: Axes,
    predictions: pd.DataFrame,
    *,
    value_column: str,
    title: str,
    x_label: str,
    x_limits: tuple[float, float],
    threshold: float,
    lower_is_better: bool,
    method_order: Sequence[str],
) -> None:
    our_threshold_fraction = 0.0
    for method in method_order:
        values = np.sort(
            predictions.loc[
                predictions["method"] == method,
                value_column,
            ].to_numpy(dtype=np.float64)
        )
        if lower_is_better:
            cumulative_fraction = np.arange(1, values.size + 1) / values.size
            threshold_fraction = float(np.mean(values <= threshold))
        else:
            cumulative_fraction = 1.0 - np.arange(values.size) / values.size
            threshold_fraction = float(np.mean(values >= threshold))
        is_our_method = method == "OurMethod"
        if is_our_method:
            our_threshold_fraction = threshold_fraction
        axis.step(
            values,
            cumulative_fraction,
            where="post",
            color=METHOD_COLOURS[method],
            linewidth=2.1 if is_our_method else 0.85,
            alpha=1.0 if is_our_method else 0.68,
            zorder=4 if is_our_method else 1,
        )
        axis.plot(
            threshold,
            threshold_fraction,
            marker="o",
            markersize=5.0 if is_our_method else 2.8,
            markerfacecolor=METHOD_COLOURS[method],
            markeredgecolor="#000000",
            markeredgewidth=0.5 if is_our_method else 0.3,
            linestyle="none",
            alpha=1.0 if is_our_method else 0.75,
            zorder=5 if is_our_method else 3,
        )

    criterion = "≤" if lower_is_better else "≥"
    axis.axvline(
        threshold,
        color="#404040",
        linewidth=0.7,
        linestyle=(0, (3, 2)),
        zorder=0,
    )
    axis.text(
        threshold,
        0.985,
        f" {criterion}{threshold:g} µM",
        rotation=90,
        fontsize=5.5,
        color="#404040",
        ha="left",
        va="top",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
    )
    axis.annotate(
        f"STCH-AMP: {our_threshold_fraction:.1%}",
        xy=(threshold, our_threshold_fraction),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=5.5,
        fontweight="bold",
        color=METHOD_COLOURS["OurMethod"],
        ha="left",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.85},
        zorder=6,
    )
    axis.set_xscale("log")
    axis.set_xlim(*x_limits)
    axis.set_ylim(0.0, 1.01)
    axis.set_yticks(np.linspace(0.0, 1.0, 6))
    axis.set_title(title, pad=4.0)
    axis.set_xlabel(x_label, labelpad=3.0)
    probability_label = (
        r"Fraction (MIC $\leq x$)"
        if lower_is_better
        else r"Fraction (HC50 $\geq x$)"
    )
    axis.set_ylabel(probability_label, labelpad=3.0)
    _style_axis(axis)


def _build_threshold_figure(
    predictions: pd.DataFrame,
    *,
    method_order: Sequence[str],
) -> Figure:
    """Build empirical threshold-attainment curves for all four properties."""

    mic_values = predictions[["mic_sa_um", "mic_ec_um", "mic_pa_um"]].to_numpy(
        dtype=np.float64
    )
    mic_limits = _decade_bounds(mic_values)
    hc50_limits = _decade_bounds(
        predictions["hc50_um"].to_numpy(dtype=np.float64)
    )
    limits_by_column = {
        "mic_sa_um": mic_limits,
        "mic_ec_um": mic_limits,
        "mic_pa_um": mic_limits,
        "hc50_um": hc50_limits,
    }

    with plt.rc_context(_figure_style()):
        figure, axes = plt.subplots(
            2,
            2,
            figsize=(FIGURE_WIDTH_INCHES, FIGURE_HEIGHT_INCHES),
        )
        for index, (axis, spec) in enumerate(zip(axes.flat, PANEL_SPECS)):
            value_column, title, x_label = spec
            is_mic = value_column.startswith("mic_")
            _draw_threshold_panel(
                axis,
                predictions,
                value_column=value_column,
                title=title,
                x_label=x_label,
                x_limits=limits_by_column[value_column],
                threshold=MIC_THRESHOLD_UM if is_mic else HC50_THRESHOLD_UM,
                lower_is_better=is_mic,
                method_order=method_order,
            )
            _add_panel_label(axis, index)

        legend_handles = [
            Line2D(
                [0],
                [0],
                color=METHOD_COLOURS[method],
                linewidth=2.2 if method == "OurMethod" else 1.0,
                alpha=1.0 if method == "OurMethod" else 0.72,
                label=METHOD_LABELS.get(method, method),
            )
            for method in method_order
        ]
        legend = figure.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.005),
            ncol=4,
            frameon=False,
            handlelength=2.0,
            columnspacing=1.6,
        )
        for text in legend.get_texts():
            if text.get_text() == "STCH-AMP":
                text.set_color(METHOD_COLOURS["OurMethod"])
                text.set_fontweight("bold")
        figure.subplots_adjust(
            left=0.10,
            right=0.985,
            bottom=0.18,
            top=0.945,
            wspace=0.28,
            hspace=0.40,
        )
    return figure


def _draw_threshold_rate_panel(
    axis: Axes,
    *,
    attained: np.ndarray,
    scored: np.ndarray,
    outcome_index: int,
    title: str,
    method_order: Sequence[str],
) -> None:
    rates_percent = attained[:, outcome_index] / scored * 100.0
    positions = np.arange(len(method_order))
    for position, method, rate, successes, total in zip(
        positions,
        method_order,
        rates_percent,
        attained[:, outcome_index],
        scored,
    ):
        lower, upper = _wilson_interval(int(successes), int(total))
        is_our_method = method == "OurMethod"
        axis.errorbar(
            position,
            rate,
            yerr=[[rate - lower * 100.0], [upper * 100.0 - rate]],
            color=METHOD_COLOURS[method],
            linewidth=1.0 if is_our_method else 0.65,
            capsize=1.8,
            capthick=1.0 if is_our_method else 0.65,
            zorder=3 if is_our_method else 2,
        )
        axis.scatter(
            position,
            rate,
            s=26.0 if is_our_method else 14.0,
            color=METHOD_COLOURS[method],
            edgecolor="#202020",
            linewidth=0.4,
            zorder=4,
        )

    axis.set_xlim(-0.6, len(method_order) - 0.4)
    axis.set_ylim(-2.0, 102.0)
    axis.set_yticks(np.arange(0.0, 101.0, 20.0))
    axis.set_xticks(positions)
    axis.set_xticklabels(
        [METHOD_LABELS.get(method, method) for method in method_order],
        rotation=35,
        ha="right",
        rotation_mode="anchor",
    )
    _emphasize_stch_amp_tick_labels(axis, method_order)
    axis.set_title(title, pad=4.0)
    axis.set_ylabel("Predicted attainment (%)", labelpad=3.0)
    _style_boxen_axis(axis)


def _build_threshold_rate_figure(
    predictions: pd.DataFrame,
    *,
    method_order: Sequence[str],
) -> Figure:
    """Build four threshold-rate panels with 95% Wilson confidence intervals."""

    attained, scored = _threshold_counts(predictions, method_order=method_order)
    with plt.rc_context(_figure_style()):
        figure, axes = plt.subplots(
            2,
            2,
            figsize=(FIGURE_WIDTH_INCHES, BOXEN_FIGURE_HEIGHT_INCHES),
        )
        for index, (axis, (_, label, threshold, lower_is_better)) in enumerate(
            zip(axes.flat, THRESHOLD_SPECS)
        ):
            criterion = "≤" if lower_is_better else "≥"
            _draw_threshold_rate_panel(
                axis,
                attained=attained,
                scored=scored,
                outcome_index=index,
                title=f"{label} {criterion} {threshold:g} µM",
                method_order=method_order,
            )
            _add_panel_label(axis, index)
        figure.subplots_adjust(
            left=0.10,
            right=0.985,
            bottom=0.13,
            top=0.945,
            wspace=0.22,
            hspace=0.62,
        )
    return figure


def _figure_style() -> dict[str, object]:
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
        "font.size": 6.5,
        "axes.titlesize": 7.0,
        "axes.labelsize": 6.5,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "legend.fontsize": 6.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    }


def _add_panel_label(axis: Axes, index: int) -> None:
    axis.text(
        -0.18 if index % 2 == 0 else -0.08,
        1.06,
        chr(ord("a") + index),
        transform=axis.transAxes,
        fontsize=8.0,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="#000000",
    )


def _output_paths(output_dir: Path) -> tuple[Path, ...]:
    return tuple(
        output_dir / f"{stem}.{suffix}"
        for stem in OUTPUT_STEMS
        for suffix in ("pdf", "png")
    )


def create_figures(
    predictions_path: Path,
    output_dir: Path,
    *,
    method_order: Sequence[str] = METHOD_ORDER,
    overwrite: bool = False,
) -> tuple[Path, ...]:
    """Validate predictions and write all figures as PDF and 450-dpi PNG."""

    output_paths = _output_paths(output_dir)
    existing = [path for path in output_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Figure output already exists; use --overwrite to replace existing files: "
            + ", ".join(str(path) for path in existing)
        )

    predictions = load_predictions(predictions_path)
    unknown_methods = sorted(set(method_order).difference(METHOD_ORDER))
    if not method_order or unknown_methods:
        raise ValueError(
            "Figure method order must be a non-empty subset of scored methods; "
            f"unknown={unknown_methods}."
        )
    figure_predictions = predictions.loc[
        predictions["method"].isin(method_order)
    ].copy()
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = (
        _build_boxplot_figure(figure_predictions, method_order=method_order),
        _build_threshold_figure(figure_predictions, method_order=method_order),
        _build_threshold_rate_figure(figure_predictions, method_order=method_order),
    )
    for figure, stem in zip(figures, OUTPUT_STEMS):
        pdf_path = output_dir / f"{stem}.pdf"
        png_path = output_dir / f"{stem}.png"
        try:
            figure.savefig(pdf_path, format="pdf", facecolor="white")
            figure.savefig(png_path, format="png", dpi=450, facecolor="white")
        finally:
            plt.close(figure)
    return output_paths


def create_figure4_panels(
    predictions_path: Path,
    output_dir: Path,
    *,
    method_order: Sequence[str] = METHOD_ORDER,
    overwrite: bool = False,
) -> tuple[Path, ...]:
    """Export individual distributions and joint rates from frozen predictions."""
    from matplotlib import font_manager

    stems = (
        "mic_sa_distribution", "mic_ec_distribution", "mic_pa_distribution",
        "hc50_distribution", "joint_pass_rates", "joint_threshold_curve",
    )
    paths = tuple(output_dir / f"{stem}.{ext}" for stem in stems
                  for ext in ("pdf", "png", "tiff"))
    table_paths = (output_dir / "joint_pass_rates.csv",
                   output_dir / "joint_threshold_curve.csv")
    if not overwrite and any(path.exists() for path in paths + table_paths):
        raise FileExistsError("Figure 4 output exists; use --overwrite explicitly.")
    predictions = load_predictions(predictions_path)
    if not method_order or set(method_order).difference(METHOD_ORDER):
        raise ValueError("Invalid Figure 4 method order.")
    missing_methods = set(method_order).difference(predictions["method"])
    if missing_methods:
        raise ValueError(f"Missing Figure 4 cohorts: {sorted(missing_methods)}.")
    predictions = predictions.loc[predictions.method.isin(method_order)].copy()
    font_manager.fontManager.addfont(str(_project_root() / "Arial.ttf"))
    font_manager.fontManager.addfont(str(_project_root() / "Arial Italic.ttf"))
    labels = [
        f"{'STCH-AMP' if m == 'OurMethod' else m}\n(n={int((predictions.method == m).sum())})"
        for m in method_order
    ]
    style = {
        "font.family": "Arial", "font.size": 14, "axes.labelsize": 18,
        "axes.titlesize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14,
        "legend.fontsize": 14, "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    }
    output_dir.mkdir(parents=True, exist_ok=True)

    def finish(figure: Figure, axis: Axes, stem: str) -> None:
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.5)
        axis.tick_params(direction="in", length=6, width=1.5)
        figure.tight_layout(pad=1.2)
        for ext in ("pdf", "png", "tiff"):
            kwargs = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
            figure.savefig(output_dir / f"{stem}.{ext}", dpi=500,
                           facecolor="white", **kwargs)
        plt.close(figure)

    with plt.rc_context(style):
        mic_values = predictions[list(PREDICTION_COLUMNS[:3])].to_numpy()
        mic_limits = (math.floor(np.log10(mic_values.min())),
                      math.ceil(np.log10(mic_values.max())))
        for stem, (column, title, _) in zip(stems[:4], PANEL_SPECS):
            is_mic = column.startswith("mic_")
            values = predictions[column].to_numpy()
            limits = mic_limits if is_mic else (
                math.floor(np.log10(values.min())), math.ceil(np.log10(values.max())))
            figure, axis = plt.subplots(figsize=(7.4, 5.5))
            quantity = "MIC" if is_mic else "HC50"
            _draw_letter_value_boxes(
                axis, predictions, value_column=column, title=title if is_mic else "HC50",
                y_label=rf"$\log_{{10}}(\mathrm{{{quantity}}}/\mu\mathrm{{M}})$",
                y_limits=limits, method_order=method_order,
            )
            axis.set_xticklabels(labels, rotation=40, ha="right", rotation_mode="anchor")
            _emphasize_stch_amp_tick_labels(axis, method_order)
            finish(figure, axis, stem)

        rates = np.zeros((len(method_order), 3))
        rate_rows = []
        curve_rows = []
        thresholds = np.linspace(0.0, 100.0, 201)
        figure_curve, axis_curve = plt.subplots(figsize=(7.4, 3.5))
        for index, method in enumerate(method_order):
            group = predictions.loc[predictions.method == method]
            hc_pass = group.hc50_um.to_numpy() >= HC50_THRESHOLD_UM
            for j, column in enumerate(PREDICTION_COLUMNS[:3]):
                count = int(np.count_nonzero(hc_pass & (group[column].to_numpy() <= MIC_THRESHOLD_UM)))
                rates[index, j] = 100.0 * count / len(group)
                rate_rows.append({"method": method, "mic_column": column,
                                  "n_scored": len(group), "n_joint_pass": count,
                                  "joint_pass_percent": rates[index, j]})
            worst_mic = group[list(PREDICTION_COLUMNS[:3])].max(axis=1).to_numpy()
            curve = []
            for threshold in thresholds:
                count = int(np.count_nonzero(hc_pass & (worst_mic <= threshold)))
                percent = 100.0 * count / len(group)
                curve.append(percent)
                curve_rows.append({"method": method, "mic_threshold_um": threshold,
                                   "hc50_threshold_um": HC50_THRESHOLD_UM,
                                   "n_scored": len(group), "n_joint_pass": count,
                                   "joint_pass_percent": percent})
            axis_curve.plot(thresholds, curve, color=METHOD_COLOURS[method],
                            linewidth=2.5 if method == "OurMethod" else 1.6,
                            label=labels[index].replace("\n", " "))
        axis_curve.set(xlim=(0, 100), ylim=(0, 100), xlabel="MIC threshold (µM)",
                       ylabel="Joint pass rate (%)")
        axis_curve.set_yticks(np.arange(0, 101, 20))
        axis_curve.legend(frameon=False, ncol=2, loc="upper left")
        finish(figure_curve, axis_curve, stems[5])

        figure, axis = plt.subplots(figsize=(6.8, 5.5))
        mesh = axis.imshow(rates, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        axis.set_xticks(range(3))
        axis.set_xticklabels([r"$\it{S.\ aureus}$", r"$\it{E.\ coli}$", r"$\it{P.\ aeruginosa}$"])
        axis.set_yticks(range(len(labels)))
        axis.set_yticklabels(labels)
        for i in range(len(labels)):
            for j in range(3):
                axis.text(j, i, f"{rates[i, j]:.1f}", ha="center", va="center",
                          color="white" if rates[i, j] > 55 else "black")
        colorbar = figure.colorbar(mesh, ax=axis, pad=0.03, fraction=0.035,
                                  ticks=np.arange(0, 101, 20))
        colorbar.set_label("Joint pass rate (%)")
        colorbar.outline.set_linewidth(1.5)
        finish(figure, axis, stems[4])
    pd.DataFrame(rate_rows).to_csv(table_paths[0], index=False)
    pd.DataFrame(curve_rows).to_csv(table_paths[1], index=False)
    return paths + table_paths


def create_individual_pass_heatmap(
    predictions_path: Path,
    output_dir: Path,
    *,
    method_order: Sequence[str] = METHOD_ORDER,
    overwrite: bool = False,
) -> tuple[Path, ...]:
    """Export four marginal attainment rates; denominators are all scored rows."""
    from matplotlib import font_manager

    paths = tuple(output_dir / f"individual_pass_rates.{ext}"
                  for ext in ("pdf", "png", "tiff", "csv"))
    if not overwrite and any(path.exists() for path in paths):
        raise FileExistsError("Individual pass heatmap already exists.")
    predictions = load_predictions(predictions_path)
    if not method_order or set(method_order).difference(METHOD_ORDER):
        raise ValueError("Invalid method order.")
    attained, scored = _threshold_counts(predictions, method_order=method_order)
    rates = 100.0 * attained / scored[:, None]
    rows = []
    for i, method in enumerate(method_order):
        for j, (column, _, threshold, lower) in enumerate(THRESHOLD_SPECS):
            rows.append({"method": method, "property": column, "threshold_um": threshold,
                         "criterion": "<=" if lower else ">=", "n_scored": int(scored[i]),
                         "n_pass": int(attained[i, j]), "pass_percent": rates[i, j]})
    font_manager.fontManager.addfont(str(_project_root() / "Arial.ttf"))
    font_manager.fontManager.addfont(str(_project_root() / "Arial Italic.ttf"))
    output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "Arial", "font.size": 14,
                         "axes.labelsize": 18, "pdf.fonttype": 42,
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic"}):
        figure, axis = plt.subplots(figsize=(7.6, 6.0))
        mesh = axis.imshow(rates, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        axis.set_xticks(range(4))
        axis.set_xticklabels([r"$\it{S.\ aureus}$", r"$\it{E.\ coli}$",
                              r"$\it{P.\ aeruginosa}$", "HC50"],
                             rotation=20, ha="right", rotation_mode="anchor")
        axis.set_yticks(range(len(method_order)))
        axis.set_yticklabels([
            f"{'STCH-AMP' if m == 'OurMethod' else m} (n={int(scored[i])})"
            for i, m in enumerate(method_order)
        ])
        for i in range(len(method_order)):
            for j in range(4):
                axis.text(j, i, f"{rates[i, j]:.1f}", ha="center", va="center",
                          color="white" if rates[i, j] > 55 else "black")
        bar = figure.colorbar(mesh, ax=axis, fraction=0.035, pad=0.03,
                             ticks=np.arange(0, 101, 20))
        bar.set_label("Pass rate (%)")
        bar.outline.set_linewidth(1.5)
        for spine in axis.spines.values():
            spine.set_linewidth(1.5)
        axis.tick_params(direction="in", length=6, width=1.5)
        figure.tight_layout(pad=1.2)
        try:
            for path in paths[:3]:
                kwargs = {"pil_kwargs": {"compression": "tiff_lzw"}} if path.suffix == ".tiff" else {}
                figure.savefig(path, dpi=500, facecolor="white", **kwargs)
        finally:
            plt.close(figure)
    pd.DataFrame(rows).to_csv(paths[3], index=False)
    return paths


def create_hc50_joint_curve(
    predictions_path: Path,
    output_dir: Path,
    *,
    method_order: Sequence[str] = METHOD_ORDER,
    overwrite: bool = False,
) -> tuple[Path, ...]:
    """Sweep HC50 with all three predicted MIC values fixed at <=10 µM."""
    from matplotlib import font_manager

    stem = "joint_hc50_threshold_curve"
    paths = tuple(output_dir / f"{stem}.{ext}" for ext in ("pdf", "png", "tiff", "csv"))
    if not overwrite and any(path.exists() for path in paths):
        raise FileExistsError("HC50 curve exists; use --overwrite explicitly.")
    predictions = load_predictions(predictions_path)
    if not method_order or set(method_order).difference(METHOD_ORDER):
        raise ValueError("Invalid method order.")
    font_manager.fontManager.addfont(str(_project_root() / "Arial.ttf"))
    thresholds = np.arange(0.0, 301.0, 1.0)
    rows = []
    output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "Arial", "font.size": 15, "axes.labelsize": 19,
        "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 12,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }):
        figure, axis = plt.subplots(figsize=(7.4, 3.5))
        for method in method_order:
            group = predictions.loc[predictions.method == method]
            mic_pass = (group[list(PREDICTION_COLUMNS[:3])] <= MIC_THRESHOLD_UM).all(axis=1).to_numpy()
            hc50 = group.hc50_um.to_numpy()
            curve = []
            for threshold in thresholds:
                count = int(np.count_nonzero(mic_pass & (hc50 >= threshold)))
                percent = 100.0 * count / len(group)
                curve.append(percent)
                rows.append({"method": method, "mic_threshold_um": MIC_THRESHOLD_UM,
                             "hc50_threshold_um": threshold, "n_scored": len(group),
                             "n_joint_pass": count, "joint_pass_percent": percent})
            axis.plot(thresholds, curve, color=METHOD_COLOURS[method],
                      linewidth=2.5 if method == "OurMethod" else 1.6,
                      label=f"{'STCH-AMP' if method == 'OurMethod' else method} (n={len(group)})")
        axis.set(xlim=(0, 300), ylim=(0, 100), xlabel="HC50 threshold (µM)",
                 ylabel="Joint pass rate (%)")
        axis.set_xticks(np.arange(0, 301, 50))
        axis.set_yticks(np.arange(0, 101, 20))
        axis.legend(frameon=False, ncol=2, loc="upper right")
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.5)
        axis.tick_params(direction="in", length=6, width=1.5)
        figure.tight_layout(pad=1.2)
        try:
            for path in paths[:3]:
                kwargs = {"pil_kwargs": {"compression": "tiff_lzw"}} if path.suffix == ".tiff" else {}
                figure.savefig(path, dpi=500, facecolor="white", **kwargs)
        finally:
            plt.close(figure)
    pd.DataFrame(rows).to_csv(paths[3], index=False)
    return paths


def create_joint_curve_stack(output_dir: Path, *, overwrite: bool = False) -> tuple[Path, ...]:
    """Combine saved joint-rate tables into aligned axes with one shared legend."""
    from matplotlib import font_manager

    paths = tuple(output_dir / f"joint_threshold_curves_combined.{ext}"
                  for ext in ("pdf", "png", "tiff"))
    if not overwrite and any(path.exists() for path in paths):
        raise FileExistsError("Combined curve exists; use --overwrite explicitly.")
    font_manager.fontManager.addfont(str(_project_root() / "Arial.ttf"))
    with plt.rc_context({"font.family": "Arial", "font.size": 15,
                         "axes.labelsize": 19, "legend.fontsize": 12,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        figure, axes = plt.subplots(2, 1, figsize=(7.4, 6.2))
        specs = (
            ("joint_threshold_curve.csv", "mic_threshold_um", "MIC threshold (µM)", 100),
            ("joint_hc50_threshold_curve.csv", "hc50_threshold_um", "HC50 threshold (µM)", 250),
        )
        for axis, (filename, column, label, upper) in zip(axes, specs):
            data = pd.read_csv(output_dir / filename)
            for method in METHOD_ORDER:
                group = data.loc[data.method == method]
                if group.empty:
                    continue
                axis.plot(group[column], group.joint_pass_percent,
                          color=METHOD_COLOURS[method],
                          linewidth=2.5 if method == "OurMethod" else 1.6,
                          label=METHOD_LABELS.get(method, method))
            axis.set(xlim=(0, upper), ylim=(0, 100), xlabel=label)
            axis.set_xticks(np.arange(0, upper + 1, 20 if upper == 100 else 50))
            axis.set_yticks(np.arange(0, 101, 20))
            axis.tick_params(direction="in", length=6, width=1.5)
            for spine in axis.spines.values():
                spine.set_linewidth(1.5)
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
                      bbox_to_anchor=(0.56, 1.0), columnspacing=1.0)
        figure.subplots_adjust(left=0.16, right=0.97, bottom=0.12, top=0.84, hspace=0.40)
        figure.text(0.065, 0.48, "Joint pass rate (%)", rotation=90,
                    va="center", ha="center", fontsize=19)
        try:
            for path in paths:
                kwargs = {"pil_kwargs": {"compression": "tiff_lzw"}} if path.suffix == ".tiff" else {}
                figure.savefig(path, dpi=500, facecolor="white", **kwargs)
        finally:
            plt.close(figure)
    return paths


def _parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create frozen MIC/HC50 comparison figures."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.json"),
        help="Comparison configuration controlling figure visibility.",
    )
    parser.add_argument(
        "--experiment",
        required=True,
        help="Experiment output name, for example experiment_10.",
    )
    parser.add_argument(
        "--figure4-panels",
        action="store_true",
        help="Export six standalone Figure 4 panels without changing legacy figures.",
    )
    parser.add_argument(
        "--hc50-joint-curve", action="store_true",
        help="Export only the HC50 joint threshold curve, preserving older figures.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing PDF and PNG outputs for the selected experiment.",
    )
    arguments = parser.parse_args(argv)
    if arguments.figure4_panels and arguments.hc50_joint_curve:
        parser.error("Choose only one standalone figure export mode.")
    if re.fullmatch(r"experiment_[0-9]+", arguments.experiment) is None:
        parser.error("--experiment must have the form experiment_NN.")
    return arguments


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    with arguments.config.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    method_order = _figure_method_order(config)
    experiment_dir = (
        _project_root()
        / "versions/baseline/analysis/compare"
        / "results"
        / "mic_hc50"
        / "output"
        / arguments.experiment
    )
    creator = create_figure4_panels if arguments.figure4_panels else create_figures
    if arguments.hc50_joint_curve:
        creator = create_hc50_joint_curve
    outputs = creator(
        experiment_dir / "predictions.csv",
        (
            _project_root()
            / "versions/baseline/analysis/compare"
            / "results"
            / "mic_hc50"
            / "figures"
            / arguments.experiment
        ),
        method_order=method_order,
        overwrite=bool(arguments.overwrite),
    )
    for path in outputs:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
