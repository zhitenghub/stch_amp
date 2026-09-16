"""Plot per-iteration MIC, HC50, and joint pass rates for experiment_16."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator


EXPERIMENT = "experiment_16"


def _load_thresholds(root: Path) -> tuple[float, float]:
    """Return the configured broad-MIC and HC50 target thresholds in micromolar."""

    source = root / "versions/baseline/outputs" / EXPERIMENT / "intermediate" / "resolved_config.json"
    with source.open(encoding="utf-8") as handle:
        config = json.load(handle)
    objectives = config["predictor"]["robust_objectives"]
    return float(objectives["mic_target_um"]), float(objectives["hc50_target_um"])


def main() -> None:
    root = Path(__file__).resolve().parents[6]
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

    source = root / "versions/baseline/outputs" / EXPERIMENT / "generation" / "run_summary.json"
    with source.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    mic_target, hc50_target = _load_thresholds(root)

    iterations: list[int] = []
    mic_rates: list[float] = []
    hc50_rates: list[float] = []
    joint_rates: list[float] = []
    for item in summary["cycles"]:
        cycle = int(item["cycle"])
        audit_count = int(item["independent_audit"]["candidate_count"])
        audit_path = (
            root
            / "versions/baseline/outputs"
            / EXPERIMENT
            / "intermediate"
            / "cycles"
            / f"cycle_{cycle:03d}"
            / "selected_candidates_audited.csv"
        )
        audited = pd.read_csv(audit_path)
        required_columns = {"audit_broad_mic_um", "audit_hc50_um"}
        missing_columns = required_columns.difference(audited.columns)
        if missing_columns:
            raise ValueError(f"Cycle {cycle} audit table is missing: {sorted(missing_columns)}.")
        if len(audited) != audit_count:
            raise ValueError(
                f"Cycle {cycle} audit table has {len(audited)} rows; expected {audit_count}."
            )

        mic_pass = pd.to_numeric(audited["audit_broad_mic_um"], errors="raise") <= mic_target
        hc50_pass = pd.to_numeric(audited["audit_hc50_um"], errors="raise") >= hc50_target
        joint_pass = int(item["independent_audit"]["both_models_target_pass_count"])
        iterations.append(cycle)
        mic_rates.append(float(mic_pass.mean() * 100.0))
        hc50_rates.append(float(hc50_pass.mean() * 100.0))
        joint_rates.append(joint_pass / audit_count * 100.0)

    iteration_values = np.asarray(iterations, dtype=int)
    if len(iteration_values) < 2 or np.any(np.diff(iteration_values) <= 0):
        raise ValueError("At least two strictly increasing iterations are required.")
    smooth_iterations = np.linspace(iteration_values[0], iteration_values[-1], 500)

    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    series = (
        (mic_rates, "#0072B2", "MIC (≤10 μM)"),
        (hc50_rates, "#009E73", "HC50 (≥100 μM)"),
        (joint_rates, "#D55E00", "Dual pass"),
    )
    for rates, color, label in series:
        rate_values = np.asarray(rates, dtype=float)
        smooth_rates = PchipInterpolator(iteration_values, rate_values)(
            smooth_iterations
        )
        axis.plot(
            smooth_iterations,
            smooth_rates,
            color=color,
            label=label,
            linewidth=2.0,
        )
        axis.scatter(
            iteration_values,
            rate_values,
            color=color,
            edgecolor="white",
            linewidth=1.0,
            s=45,
            zorder=3,
        )

    axis.set(xlim=(-0.2, iteration_values[-1] + 0.2), ylim=(0, 100))
    axis.set_xlabel("Iteration", fontsize=16)
    axis.set_ylabel("Pass rate (%)", fontsize=16)
    axis.set_xticks(iteration_values)
    axis.tick_params(
        axis="both",
        direction="in",
        labelsize=12,
        length=6,
        width=1.5,
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.5)
    axis.legend(frameon=False, loc="upper left", fontsize=12)
    figure.tight_layout()

    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(exist_ok=True)
    for extension in ("pdf", "tiff"):
        figure.savefig(
            output_dir / f"dual_pass_yield.{extension}",
            dpi=500,
            bbox_inches="tight",
        )
    plt.close(figure)


if __name__ == "__main__":
    main()
