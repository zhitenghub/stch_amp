"""Select experiment 05 candidates and export Figure 4 panels."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/experiment_05/generation/final_harvest/final_harvest_candidates.csv"
ANALYSIS = ROOT / "outputs/experiment_05/analysis"
SELECTION_DIR = ANALYSIS / "figure_04_selection"
COMPARISON_DIR = ANALYSIS / "figure_04_comparison"
PREDICTIONS = COMPARISON_DIR / "predictions.csv"
BASE_CONFIG = ROOT / "analysis/compare/results/mic_hc50/analysis/config.json"

MIC_COLUMNS = {
    "mic_sa_um": "robust_log10_MIC_Staphylococcus aureus",
    "mic_ec_um": "robust_log10_MIC_Escherichia coli",
    "mic_pa_um": "robust_log10_MIC_Pseudomonas aeruginosa",
}


def select_candidates(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank the full harvest and return the ranked pool and selected cohort."""

    required = {
        *MIC_COLUMNS.values(),
        "robust_log10_hc50",
        "tchebycheff_score",
        "sequence",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Missing selection columns: {missing}")

    data = data.copy()
    data["selection_pass"] = (
        data[list(MIC_COLUMNS.values())].le(1.0).all(axis=1)
        & data["robust_log10_hc50"].ge(2.0)
    )
    species_loss = data[list(MIC_COLUMNS.values())]
    data["worst_species_log10_mic"] = species_loss.max(axis=1)
    data["species_balance_log10_mic"] = species_loss.std(axis=1)
    data["hc50_margin"] = data["robust_log10_hc50"] - 2.0
    data = data.sort_values(
        ["selection_pass", "worst_species_log10_mic",
         "species_balance_log10_mic", "hc50_margin", "tchebycheff_score",
         "sequence"],
        ascending=[False, True, True, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    data.insert(0, "rank_all", range(1, len(data) + 1))
    selected = data.loc[data["selection_pass"]].head(2000).copy()
    if len(selected) != 2000:
        raise ValueError(f"Only {len(selected)} candidates pass the selection rule.")
    selected.insert(1, "rank_selected", range(1, len(selected) + 1))
    return data, selected


def prepare() -> None:
    """Write ranked cohorts and a config for the frozen external scorer."""

    data = pd.read_csv(SOURCE)
    ranked, selected = select_candidates(data)
    SELECTION_DIR.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(SELECTION_DIR / "sorted_10000.csv", index=False)
    selected.to_csv(SELECTION_DIR / "selected_2000.csv", index=False)
    config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    config["our_method"]["path_template"] = str(SELECTION_DIR / "selected_2000.csv")
    config["our_method"]["ranking_column"] = "rank_selected"
    config["baselines"] = []
    config["output_root"] = str(ANALYSIS / "figure_04_scoring")
    (SELECTION_DIR / "scoring_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "source": str(SOURCE),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "source_count": len(data),
        "selection_count": len(selected),
        "selection_rule": {
            "robust_log10_MIC_each_species_max": 1.0,
            "robust_log10_hc50_min": 2.0,
            "sort_keys": [
                "selection_pass descending",
                "max(SA, EC, PA) robust log10 MIC ascending",
                "std(SA, EC, PA) robust log10 MIC ascending",
                "HC50 margin descending",
                "tchebycheff_score ascending",
                "sequence ascending",
            ],
        },
        "pass_count_before_selection": int(ranked["selection_pass"].sum()),
        "scoring_config": str(SELECTION_DIR / "scoring_config.json"),
        "scoring_method": "frozen external esAMPMIC and HemoPI2 models",
    }
    (SELECTION_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def plot() -> None:
    """Copy frozen baseline scores and render the experiment 03 Figure 4 panels."""

    from amp_iterative_gen.analysis.compare.results.mic_hc50.analysis.figures import (
        create_figure4_panels,
        create_individual_pass_heatmap,
        METHOD_ORDER,
        PREDICTION_COLUMNS,
    )
    from amp_iterative_gen.analysis.compare.results.mic_hc50.analysis.summary import (
        write_summary,
    )

    scored_path = ANALYSIS / "figure_04_scoring/experiment_05/predictions.csv"
    scored = pd.read_csv(scored_path)
    baseline_path = ROOT / "outputs/experiment_03/analysis/figure_04_comparison/predictions.csv"
    baseline = pd.read_csv(baseline_path)
    ours = scored.loc[scored["method"] == "OurMethod"].copy()
    others = baseline.loc[baseline["method"] != "OurMethod"].copy()
    if len(ours) != 2000 or len(others) != 18000:
        raise ValueError("Expected 2000 experiment 05 and 18000 baseline predictions.")
    predictions = pd.concat([ours, others], ignore_index=True)
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(PREDICTIONS, index=False)
    write_summary(
        predictions.to_dict("records"),
        mic_path=COMPARISON_DIR / "mic_summary.csv",
        hc50_path=COMPARISON_DIR / "hc50_summary.csv",
    )

    visible_methods = tuple(method for method in METHOD_ORDER if method != "SoftPrompt-MCLAMP")
    panels_dir = ANALYSIS / "figure_04_panels"
    panel_paths = create_figure4_panels(PREDICTIONS, panels_dir, method_order=visible_methods,
                                        overwrite=True)
    individual_dir = ANALYSIS / "figure_04_e_individual_pass_rates"
    individual_paths = create_individual_pass_heatmap(
        PREDICTIONS, individual_dir, method_order=visible_methods, overwrite=True
    )
    manifest = {
        "source_selected": str(SELECTION_DIR / "selected_2000.csv"),
        "selected_sha256": hashlib.sha256(
            (SELECTION_DIR / "selected_2000.csv").read_bytes()
        ).hexdigest(),
        "scoring_run": str(scored_path.parent / "run.json"),
        "baseline_predictions_source": str(baseline_path),
        "baseline_prediction_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
        "rows": len(predictions),
        "scored_new_sequences": len(ours),
        "figure4_panel_outputs": [str(path) for path in panel_paths],
        "individual_pass_outputs": [str(path) for path in individual_paths],
    }
    (COMPARISON_DIR / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def compare_all_10000() -> None:
    """Score the complete generated pools after the frozen model length filter."""
    from amp_iterative_gen.analysis.compare.results.mic_hc50.analysis.figures import (
        METHOD_ORDER,
        PREDICTION_COLUMNS,
        create_figure4_panels,
        create_hc50_joint_curve,
        create_individual_pass_heatmap,
    )

    config_path = ROOT / "analysis/compare/results/mic_hc50/analysis/config_10000.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    subprocess.run(
        [
            "conda", "run", "--no-capture-output", "-n", "mic_hc50",
            "python", "-m",
            "amp_iterative_gen.analysis.compare.results.mic_hc50.analysis.run",
            "--config", str(config_path), "--experiment", "experiment_05",
            "--overwrite",
        ],
        cwd=ROOT.parent,
        check=True,
    )
    scored_dir = Path(config["output_root"]) / "experiment_05"
    predictions_path = scored_dir / "predictions.csv"
    predictions = pd.read_csv(predictions_path)
    configured = {config["our_method"]["method"]}
    configured.update(item["method"] for item in config["baselines"])
    if set(predictions["method"]) != configured:
        raise ValueError("Predicted cohorts differ from the configured full pools.")
    order = tuple(method for method in METHOD_ORDER if method in configured)
    output_dir = ANALYSIS / "figure_04_10000"
    outputs = list(create_figure4_panels(
        predictions_path, output_dir, method_order=order, overwrite=True,
    ))
    outputs.extend(create_individual_pass_heatmap(
        predictions_path, output_dir, method_order=order, overwrite=True,
    ))
    outputs.extend(create_hc50_joint_curve(
        predictions_path, output_dir, method_order=order, overwrite=True,
    ))
    summary_rows = []
    for method in order:
        group = predictions.loc[predictions["method"] == method]
        mic_pass = group[list(PREDICTION_COLUMNS[:3])].le(10.0).all(axis=1)
        hc50_pass = group["hc50_um"].ge(100.0)
        joint_count = int((mic_pass & hc50_pass).sum())
        summary_rows.append({
            "method": method,
            "n_scored": len(group),
            **{f"median_{column}": float(group[column].median())
               for column in PREDICTION_COLUMNS},
            "n_joint_pass": joint_count,
            "joint_pass_percent": 100.0 * joint_count / len(group),
        })
    summary_path = output_dir / "comparison_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    outputs.append(summary_path)
    run_report = json.loads((scored_dir / "run.json").read_text(encoding="utf-8"))
    pd.DataFrame(run_report["cohorts"]).to_csv(output_dir / "cohort_counts.csv", index=False)
    manifest = {
        "predictions": str(predictions_path),
        "scoring_run": str(scored_dir / "run.json"),
        "excluded_methods": ["HMAMP", "SoftPrompt-MCLAMP"],
        "comparison": "all eligible sequences from each complete 10000-row input",
        "thresholds_um": {"MIC_max": 10.0, "HC50_min": 100.0},
        "cohorts": run_report["cohorts"],
        "outputs": [str(path) for path in outputs],
    }
    (output_dir / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "plot", "all10000"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "plot":
        plot()
    else:
        compare_all_10000()


if __name__ == "__main__":
    main()
