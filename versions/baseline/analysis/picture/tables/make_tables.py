"""Generate concise experiment_16 result tables for the SCTH-AMP figures."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


EXPERIMENT = "experiment_16"


def load_json(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected an object in {path}.")
    return payload


def main() -> None:
    root = Path(__file__).resolve().parents[5]
    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(exist_ok=True)
    property_dir = root / "versions/baseline/outputs" / EXPERIMENT / "training" / "properties"
    mic_metadata = load_json(property_dir / "mic_metadata.json")
    hc50_metadata = load_json(property_dir / "hc50_metadata.json")

    predictor_rows = []
    for label, metadata in (("MIC", mic_metadata), ("HC50", hc50_metadata)):
        metrics = metadata["metrics"]["test"]
        overall = metrics.get("overall", metrics)
        predictor_rows.append({"predictor": label, "test_n": overall["n"], "mae_log10_um": overall["mae"], "rmse_log10_um": overall["rmse"], "pearson_r": overall["pearson_r"], "spearman_r": overall["spearman_r"]})
    pd.DataFrame(predictor_rows).to_csv(output_dir / "predictor_test_performance.csv", index=False)

    run_summary = load_json(root / "versions/baseline/outputs" / EXPERIMENT / "generation" / "run_summary.json")
    cycle_rows = []
    for item in run_summary["cycles"]:
        selected = item["selected_candidate_count"]
        audit = item["independent_audit"]
        cycle_rows.append({"cycle": item["cycle"], "selected_candidates": selected, "cross_cycle_candidates": item["cross_cycle_candidate_count"], "tchebycheff_loss": item["stopping"]["metrics"]["current_tchebycheff_loss"], "primary_pass_count": audit["primary_target_pass_count"], "audit_pass_count": audit["audit_target_pass_count"], "both_pass_count": audit["both_models_target_pass_count"], "both_pass_rate": audit["both_models_target_pass_count"] / selected})
    pd.DataFrame(cycle_rows).to_csv(output_dir / "iterative_summary.csv", index=False)

    candidates = pd.read_csv(root / "versions/baseline/outputs" / EXPERIMENT / "generation" / "final_candidates.csv")
    collection = load_json(root / "versions/baseline/outputs" / EXPERIMENT / "intermediate" / "cycles" / "cycle_019" / "candidate_collection.json")
    final_rows = [
        ("final_candidate_count", len(candidates)),
        ("unique_sequence_count", candidates["sequence"].nunique()),
        ("minimum_length_aa", candidates["length"].min()),
        ("maximum_length_aa", candidates["length"].max()),
        ("mean_length_aa", candidates["length"].mean()),
        ("median_length_aa", candidates["length"].median()),
        ("mean_robust_broad_mic_um", candidates["robust_broad_mic_um"].mean()),
        ("mean_hc50_um", candidates["hc50_um"].mean()),
        ("covered_composition_clusters", collection["eligible_cluster_count"]),
        ("composition_reference_cluster_count", collection["composition_reference_cluster_count"]),
        ("selected_normalized_amino_acid_entropy", collection["selected_normalized_amino_acid_entropy"]),
        ("selected_effective_amino_acid_count", collection["selected_effective_amino_acid_count"]),
    ]
    pd.DataFrame(final_rows, columns=["metric", "value"]).to_csv(output_dir / "final_candidate_summary.csv", index=False)


if __name__ == "__main__":
    main()
