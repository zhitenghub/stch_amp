"""Offline full-pool ceiling diagnostic, never a production selection rule.

Score with mic_hc50 Python; report with iter Python (SciPy MILP).
Frozen Experiment 00 comparators, MIC<=10 uM and HC50>=100 uM.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .hydramp_pilot import ROOT, PROPERTIES, digest, write_json

EXPERIMENTS = ("experiment_00", "experiment_03", "experiment_04")
OUTPUT = ROOT / "outputs/experiment_04/analysis/pool_ceiling_diagnostic"
FROZEN = ROOT / "analysis/compare/results/mic_hc50/output/experiment_00"
COUNT = 2000
SA_PA_TRIAL_OUTPUT = (
    ROOT / "outputs/experiment_03/analysis/sa_pa_internal_selection_trial"
)
SA_PA_COLUMNS = (
    "robust_log10_MIC_Staphylococcus aureus",
    "robust_log10_MIC_Escherichia coli",
    "robust_log10_MIC_Pseudomonas aeruginosa",
    "robust_log10_hc50",
)


def refresh_hc50(output: Path, chunk_size: int, workers: int) -> None:
    """Re-score fixed cohorts with local RAAC fix; never overwrite frozen scores."""
    from .hemopi2 import predict_hc50
    from .run import _load_config, inspect_assets

    destination = output / "hc50_raac_reset_v1"
    destination.mkdir(parents=True, exist_ok=True)
    config_path = Path(__file__).with_name("config.json")
    config = _load_config(config_path)
    assets, fingerprint = inspect_assets(config, root=ROOT, config_path=config_path)
    old_assets = json.loads((FROZEN / "run.json").read_text(encoding="utf-8"))["models"]
    backup = ROOT / "backup/hemopi2_raac_before_fix/composition_calculate_hemopi2_2.py"
    if digest(backup) != old_assets["sha256"]["hemopi2_features"]:
        raise ValueError("Original preprocessor backup does not match frozen baseline")
    for key, value in assets["sha256"].items():
        if not key.startswith("local_") and key != "hemopi2_features" and old_assets["sha256"].get(key) != value:
            raise ValueError("Unexpected asset change: " + key)
    pools = load_pools()
    old = pd.read_csv(FROZEN / "predictions.csv")
    fixed = old.loc[old.method != "SoftPrompt-MCLAMP"].copy()
    fixed["experiment"] = "experiment_00"
    cohorts = [fixed[["experiment", "method", "sequence", "hc50_um"]].rename(columns={"hc50_um": "old_hc50_um"})]
    for name in EXPERIMENTS[1:]:
        group = pools[name].head(COUNT)[["sequence"]].copy()
        group["experiment"] = name
        group["method"] = "OurMethod"
        group["old_hc50_um"] = np.nan
        cohorts.append(group)
    cohort = pd.concat(cohorts, ignore_index=True)
    if not (cohort.groupby(["experiment", "method"]).size() == COUNT).all():
        raise ValueError("Fixed cohort size mismatch")
    upstream = ROOT / "external/hemopi2/upstream"
    protocol = {
        "version": "local_hemopi2_raac_reset_v1", "models": assets, "asset_fingerprint": fingerprint,
        "original_feature_sha256": digest(backup), "frozen_predictions_sha256": digest(FROZEN / "predictions.csv"),
        "data_asset_sha256": {str(p.relative_to(upstream)): digest(p) for p in sorted((upstream / "Model/Data").rglob("*")) if p.is_file()},
        "pool_sha256": {name: digest(ROOT / "outputs" / name / "generation/final_harvest/final_harvest_candidates.csv") for name in EXPERIMENTS},
        "chunk_size": chunk_size, "threshold_um": 100, "mic_rescored": False,
        "cohort_rule": "exact frozen experiment00 comparator sequences; stable original tchebycheff top2000 for experiment03/04",
    }
    protocol_path = destination / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Re-score protocol changed; use another output directory")
    else:
        write_json(protocol_path, protocol)
        cohort.to_csv(destination / "fixed_cohorts.csv", index=False)
    if (destination / "completion.json").exists():
        raise FileExistsError("Corrected re-score already completed")
    sequences = sorted(set(cohort.sequence))
    print("RAAC-reset HC50: {} unique sequences, {} workers".format(len(sequences), workers), flush=True)

    def score_batch(start: int) -> pd.DataFrame:
        batch = sequences[start:start+chunk_size]
        path = destination / "batch_{:05d}.csv".format(start)
        metadata = path.with_suffix(".json")
        if path.exists():
            info = json.loads(metadata.read_text(encoding="utf-8"))
            if digest(path) != info["sha256"]:
                raise ValueError("HC50 batch checksum mismatch")
            frame = pd.read_csv(path)
        else:
            values = predict_hc50(batch, hemopi2_root=upstream, python_executable=Path(sys.executable))
            frame = pd.DataFrame({"sequence": batch, "hc50_um": [values[s] for s in batch]})
            frame.to_csv(path, index=False)
            write_json(metadata, {"sha256": digest(path), "asset_fingerprint": fingerprint})
        if frame.sequence.tolist() != batch or not np.isfinite(frame.hc50_um).all() or (frame.hc50_um <= 0).any():
            raise ValueError("Invalid HC50 batch")
        print("Finished batch {} ({} sequences)".format(start, len(batch)), flush=True)
        return frame

    with ThreadPoolExecutor(max_workers=workers) as executor:
        frames = list(executor.map(score_batch, range(0, len(sequences), chunk_size)))
    predictions = pd.concat(frames, ignore_index=True)
    if not predictions.sequence.is_unique or set(predictions.sequence) != set(sequences):
        raise ValueError("Incomplete corrected HC50 scores")
    predictions.to_csv(destination / "hc50_predictions.csv", index=False)
    comparison = cohort.merge(predictions, on="sequence", validate="many_to_one")
    comparison.to_csv(destination / "cohort_predictions.csv", index=False)
    # Reuse MIC numbers exactly; only the explicitly versioned HC50 column changes.
    corrected_baseline = fixed.drop(columns=["hc50_um", "experiment"]).merge(predictions, on="sequence", validate="many_to_one")
    corrected_baseline.to_csv(destination / "experiment_00_predictions.csv", index=False)
    rows = []
    for (name, method), group in comparison.groupby(["experiment", "method"]):
        passed = group.hc50_um >= 100
        have_old = group.old_hc50_um.notna().all()
        rows.append({"experiment": name, "method": method, "n": len(group),
                     "corrected_n_pass": int(passed.sum()), "corrected_pass_percent": 100*passed.mean(),
                     "old_pass_percent": 100*(group.old_hc50_um >= 100).mean() if have_old else None,
                     "pass_status_changes": int(((group.old_hc50_um >= 100) != passed).sum()) if have_old else None})
    summary = pd.DataFrame(rows)
    summary.to_csv(destination / "pass_rate_comparison.csv", index=False)
    write_json(destination / "completion.json", {
        "unique_sequences": len(predictions), "cohort_rows": len(cohort),
        "sha256": {name: digest(destination / name) for name in ("fixed_cohorts.csv", "hc50_predictions.csv", "cohort_predictions.csv", "experiment_00_predictions.csv", "pass_rate_comparison.csv")},
    })
    print(summary.to_string(index=False), flush=True)


def load_pools() -> dict:
    """Reject incomplete/invalid candidate pools rather than silently filter."""
    pools = {}
    for name in EXPERIMENTS:
        path = ROOT / "outputs" / name / "generation/final_harvest/final_harvest_candidates.csv"
        frame = pd.read_csv(path)
        valid = frame.sequence.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]{1,40}")
        if len(frame) != 10000 or not frame.sequence.is_unique or not valid.all():
            raise ValueError("Invalid full pool: " + name)
        if not np.isfinite(frame.tchebycheff_score).all():
            raise ValueError("Invalid internal scores: " + name)
        pools[name] = frame.sort_values("tchebycheff_score", kind="mergesort")
    return pools


def score(output: Path, chunk_size: int) -> None:
    """Resume hashed per-batch actual predictions without changing shared cache."""
    from .run import _load_config, inspect_assets, _score_missing_sequences

    pools = load_pools()
    config_path = Path(__file__).with_name("config.json")
    config = _load_config(config_path)
    assets, fingerprint = inspect_assets(config, root=ROOT, config_path=config_path)
    old = json.loads((FROZEN / "run.json").read_text(encoding="utf-8"))["models"]
    for key, value in assets["sha256"].items():
        if not key.startswith("local_") and old["sha256"].get(key) != value:
            raise ValueError("Frozen external asset mismatch: " + key)
    output.mkdir(parents=True, exist_ok=True)
    lock = {
        "asset_fingerprint": fingerprint, "models": assets,
        "pool_sha256": {name: digest(ROOT / "outputs" / name / "generation/final_harvest/final_harvest_candidates.csv") for name in EXPERIMENTS},
        "frozen_predictions_sha256": digest(FROZEN / "predictions.csv"),
        "count": COUNT, "chunk_size": chunk_size,
        "thresholds_um": {"mic_max": 10, "hc50_min": 100},
        "purpose": "diagnostic only; no oracle-selected sequences exported or used in generation",
    }
    lock_path = output / "protocol.json"
    if lock_path.exists():
        if json.loads(lock_path.read_text(encoding="utf-8")) != lock:
            raise ValueError("Diagnostic input/assets changed since lock")
    else:
        write_json(lock_path, lock)
    os.environ["PYTHONPATH"] = str(ROOT.parent) + os.pathsep + os.environ.get("PYTHONPATH", "")
    sequences = sorted(set().union(*(set(frame.sequence) for frame in pools.values())))
    cached = pd.read_csv(FROZEN / "predictions.csv").drop_duplicates("sequence").set_index("sequence")
    reference = sorted(set(sequences) & set(cached.index))[:12]
    reference_path = output / "reference_validation.json"
    if not reference_path.exists():
        fresh, validation = _score_missing_sequences(reference, config=config, root=ROOT)
        errors = {}
        failed = []
        reference_rows = []
        for col in PROPERTIES:
            before = cached.loc[reference, col].to_numpy(float)
            after = np.array([float(fresh[seq][col]) for seq in reference])
            errors[col] = float(np.max(np.abs(np.log10(before)-np.log10(after))))
            pass_before = before >= 100 if col == "hc50_um" else before <= 10
            pass_after = after >= 100 if col == "hc50_um" else after <= 10
            if errors[col] > 0.001 or not np.array_equal(pass_before, pass_after):
                failed.append(col)
            for seq, old_value, new_value, old_pass, new_pass in zip(reference, before, after, pass_before, pass_after):
                reference_rows.append({"sequence": seq, "property": col, "frozen_um": old_value,
                                       "fresh_um": new_value, "frozen_pass": bool(old_pass), "fresh_pass": bool(new_pass)})
        pd.DataFrame(reference_rows).to_csv(output / "reference_comparison.csv", index=False)
        if failed:
            write_json(output / "reference_failure.json", {"errors_log10": errors, "failed_properties": failed,
                       "embedding_validation": validation, "n": len(reference),
                       "status": "full scoring stopped; do not mix incompatible frozen and fresh predictions"})
            raise ValueError("Frozen reference mismatch: " + ", ".join(failed))
        write_json(reference_path, {"errors_log10": errors, "embedding_validation": validation, "n": len(reference)})
    missing = [seq for seq in sequences if seq not in cached.index]
    print("Unique={}, frozen={}, missing={}".format(len(sequences), len(sequences)-len(missing), len(missing)), flush=True)
    frames = [cached.loc[[seq for seq in sequences if seq in cached.index], list(PROPERTIES)].reset_index()]
    for start in range(0, len(missing), chunk_size):
        batch = missing[start:start+chunk_size]
        path = output / "batch_{:05d}.csv".format(start)
        metadata = path.with_suffix(".json")
        if path.exists():
            info = json.loads(metadata.read_text(encoding="utf-8"))
            if digest(path) != info["sha256"]:
                raise ValueError("Batch checksum mismatch")
            frame = pd.read_csv(path)
        else:
            print("Scoring {}..{} / {}".format(start, start+len(batch), len(missing)), flush=True)
            values, validation = _score_missing_sequences(batch, config=config, root=ROOT)
            frame = pd.DataFrame([values[seq] for seq in batch])
            frame.to_csv(path, index=False)
            write_json(metadata, {"sha256": digest(path), "embedding_validation": validation})
        if frame.sequence.tolist() != batch:
            raise ValueError("Batch sequence order mismatch")
        frames.append(frame)
        print("Completed {} / {}".format(start+len(batch), len(missing)), flush=True)
    predictions = pd.concat(frames, ignore_index=True)
    values = predictions[list(PROPERTIES)].to_numpy(float)
    if not predictions.sequence.is_unique or set(predictions.sequence) != set(sequences) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Incomplete or invalid predictions")
    predictions.to_csv(output / "full_pool_external_predictions.csv", index=False)
    write_json(output / "completion.json", {"predictions_sha256": digest(output / "full_pool_external_predictions.csv"), "unique_count": len(predictions), "reused_frozen_count": len(sequences)-len(missing)})


def flags(frame: pd.DataFrame) -> np.ndarray:
    """Four binary external endpoints; higher pass counts are better."""
    values = frame[list(PROPERTIES)].to_numpy(float)
    return np.column_stack((values[:, :3] <= 10, values[:, 3] >= 100)).astype(int)


def select_sa_pa_trial(output: Path) -> None:
    """Freeze an internal-only SA/PA ranking before reading external predictions."""
    if output.exists():
        raise FileExistsError("Trial output exists; use a new output directory")
    source = (
        ROOT / "outputs/experiment_03/generation/final_harvest/"
        "final_harvest_candidates.csv"
    )
    pool = pd.read_csv(source)
    required = {"sequence", "tchebycheff_score", "basic_feasible", *SA_PA_COLUMNS}
    if not required.issubset(pool.columns):
        raise ValueError("Final harvest is missing required internal prediction columns")
    valid = pool.sequence.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]{1,40}")
    numeric = pool[["tchebycheff_score", *SA_PA_COLUMNS]].to_numpy(float)
    if (len(pool) != 10000 or not pool.sequence.is_unique or not valid.all()
            or not np.isfinite(numeric).all()
            or not pool.basic_feasible.isin([True, False]).all()):
        raise ValueError("Invalid or incomplete final harvest")
    sa, ec, pa, hc50 = (pool[column].to_numpy(float) for column in SA_PA_COLUMNS)
    eligible = pool.basic_feasible.to_numpy(bool) & (sa <= 1.0) & (ec <= 1.0)
    eligible &= (pa <= 1.0) & (hc50 >= 2.0)
    if int(eligible.sum()) < COUNT:
        raise ValueError("Fewer than 2,000 candidates meet the frozen internal gates")
    ranked = pool.loc[eligible].copy()
    ranked["sa_pa_worst_log10_mic"] = np.maximum(sa[eligible], pa[eligible])
    ranked["sa_pa_mean_log10_mic"] = (sa[eligible] + pa[eligible]) / 2.0
    ranked.sort_values(
        ["sa_pa_worst_log10_mic", "sa_pa_mean_log10_mic",
         "tchebycheff_score", "sequence"],
        kind="mergesort", inplace=True,
    )
    selected = ranked.head(COUNT)
    output.mkdir(parents=True)
    selected_path = output / "selected_2000.csv"
    selected.to_csv(selected_path, index=False)
    write_json(output / "protocol.json", {
        "purpose": "Retrospective, exploratory internal-only selection trial",
        "source": str(source), "source_sha256": digest(source),
        "selected_sha256": digest(selected_path), "pool_count": len(pool),
        "eligible_count": int(eligible.sum()), "selected_count": len(selected),
        "rule": (
            "robust internal SA, EC, PA log10 MIC <= 1 and robust internal "
            "log10 HC50 >= 2; rank by max(SA, PA), mean(SA, PA), "
            "original STCH, sequence"
        ),
        "external_predictions_used_for_selection": False,
        "interpretation": (
            "Experiment 03 external scores were already inspected before this "
            "trial; evaluation is retrospective, not an independent blind test"
        ),
    })
    print(f"Locked {len(selected)} of {int(eligible.sum())} eligible candidates")


def evaluate_sa_pa_trial(output: Path) -> None:
    """Compare the frozen cohort with the existing external prediction cache."""
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    selected_path = output / "selected_2000.csv"
    source = Path(protocol["source"])
    if digest(source) != protocol["source_sha256"]:
        raise ValueError("Source pool changed after selection was locked")
    if digest(selected_path) != protocol["selected_sha256"]:
        raise ValueError("Selected cohort changed after selection was locked")
    selected = pd.read_csv(selected_path)
    baseline = pd.read_csv(source).sort_values("tchebycheff_score", kind="mergesort").head(COUNT)
    if len(selected) != COUNT or not selected.sequence.is_unique:
        raise ValueError("Locked selection must contain 2,000 unique sequences")
    external_path = (
        ROOT / "outputs/experiment_03/analysis/full_pool_external_audit/"
        "full_pool_external_predictions.csv"
    )
    external = pd.read_csv(external_path)
    if (len(external) != 10000 or not external.sequence.is_unique
            or set(external.sequence) != set(pd.read_csv(source, usecols=["sequence"]).sequence)):
        raise ValueError("External scores do not cover exactly the frozen pool")
    external = external.set_index("sequence")
    comparators_path = (
        ROOT / "outputs/experiment_03/analysis/figure_04_comparison/predictions.csv"
    )
    comparators = pd.read_csv(comparators_path)
    comparator_counts = {}
    for method, frame in comparators.groupby("method"):
        if method in ("OurMethod", "SoftPrompt-MCLAMP"):
            continue
        if len(frame) != COUNT:
            raise ValueError(f"Comparator {method} does not contain 2,000 sequences")
        comparator_counts[method] = flags(frame).sum(axis=0).tolist()
    best = np.max(np.asarray(list(comparator_counts.values()), dtype=int), axis=0)
    rows = []
    for name, sequences in (("original_stch", baseline.sequence),
                            ("sa_pa_internal_only", selected.sequence)):
        scored = external.loc[sequences]
        if len(scored) != COUNT or scored[list(PROPERTIES)].isna().any().any():
            raise ValueError("Incomplete external scores for selected cohort")
        counts = flags(scored).sum(axis=0)
        rows.append({
            "selection": name,
            "pass_counts": dict(zip(PROPERTIES, counts.tolist())),
            "pass_rates_percent": dict(zip(PROPERTIES, (counts / COUNT * 100).tolist())),
        })
    report = {
        "status": "retrospective_exploratory_only",
        "protocol_sha256": digest(output / "protocol.json"),
        "external_predictions_sha256": digest(external_path),
        "comparator_predictions_sha256": digest(comparators_path),
        "cohort_overlap": int(len(set(selected.sequence) & set(baseline.sequence))),
        "best_third_party_pass_counts": dict(zip(PROPERTIES, best.tolist())),
        "selections": rows,
        "sa_pa_both_improve": all(
            rows[1]["pass_counts"][name] > rows[0]["pass_counts"][name]
            for name in PROPERTIES[:3:2]
        ),
        "beats_best_third_party_on_all_four": all(
            rows[1]["pass_counts"][name] > best[index]
            for index, name in enumerate(PROPERTIES)
        ),
        "external_scores_used_for_selection": False,
    }
    report_path = output / "evaluation.json"
    if report_path.exists():
        raise FileExistsError("Trial evaluation already exists")
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def report(output: Path) -> None:
    """Exact marginal ceilings and joint max-min margin via 16-pattern MILP."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    lock = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    completion = json.loads((output / "completion.json").read_text(encoding="utf-8"))
    prediction_path = output / "full_pool_external_predictions.csv"
    if digest(prediction_path) != completion["predictions_sha256"] or digest(FROZEN / "predictions.csv") != lock["frozen_predictions_sha256"]:
        raise ValueError("Diagnostic inputs modified")
    predictions = pd.read_csv(prediction_path).set_index("sequence")
    baseline = pd.read_csv(FROZEN / "predictions.csv")
    baseline_rows = []
    for method, group in baseline.groupby("method"):
        if method in ("OurMethod", "SoftPrompt-MCLAMP"):
            continue
        if len(group) != COUNT:
            raise ValueError("Unequal comparator count")
        baseline_rows.append(dict(method=method, **dict(zip(PROPERTIES, flags(group).sum(axis=0).tolist()))))
    benchmarks = pd.DataFrame(baseline_rows).set_index("method")
    benchmarks.to_csv(output / "frozen_baseline_pass_counts.csv")
    target = benchmarks.max().to_numpy(int)
    patterns = ((np.arange(16)[:, None] >> np.arange(4)) & 1)
    rows, joint = [], {}
    for name, pool in load_pools().items():
        source = ROOT / "outputs" / name / "generation/final_harvest/final_harvest_candidates.csv"
        if digest(source) != lock["pool_sha256"][name]:
            raise ValueError("Candidate pool changed")
        scored = predictions.loc[pool.sequence]
        passed = flags(scored)
        current = passed[:COUNT].sum(axis=0)
        capacities = np.bincount(passed @ (1 << np.arange(4)), minlength=16)
        # Variables: selected counts per pass-pattern, and shared count margin t.
        # Maximize t with each endpoint >= best comparator count + t.
        objective = np.r_[np.zeros(16), -1.0]
        matrix = np.vstack((np.r_[np.ones(16), 0], np.column_stack((patterns.T, -np.ones(4)))))
        constraint = LinearConstraint(matrix, np.r_[COUNT, target], np.r_[COUNT, np.repeat(np.inf, 4)])
        result = milp(objective, integrality=np.ones(17), bounds=Bounds(np.r_[np.zeros(16), -COUNT], np.r_[capacities, COUNT]), constraints=constraint)
        if not result.success:
            raise RuntimeError("Joint optimization failed: " + result.message)
        counts = np.rint(result.x[:16]).astype(int)
        witness = counts @ patterns
        margin = int(round(result.x[-1]))
        if counts.sum() != COUNT or (counts > capacities).any() or (witness < target+margin).any():
            raise RuntimeError("Invalid integer witness")
        joint[name] = {"max_shared_margin_count": margin, "max_shared_margin_pp": margin/COUNT*100,
                       "can_strictly_beat_all_four_best_baselines": margin >= 1,
                       "one_optimal_witness_pass_counts": dict(zip(PROPERTIES, witness.tolist())),
                       "pool_pattern_counts": capacities.tolist(), "witness_pattern_counts": counts.tolist()}
        for j, col in enumerate(PROPERTIES):
            rows.append({"experiment": name, "property": col, "pool_pass_count": int(passed[:, j].sum()),
                         "current_top2000_pass_percent": current[j]/COUNT*100,
                         "single_endpoint_ceiling_percent": min(COUNT, int(passed[:, j].sum()))/COUNT*100,
                         "best_baseline": benchmarks[col].idxmax(), "best_baseline_percent": target[j]/COUNT*100,
                         "joint_witness_percent": witness[j]/COUNT*100})
    pd.DataFrame(rows).to_csv(output / "ceiling_summary.csv", index=False)
    write_json(output / "joint_feasibility.json", joint)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print(json.dumps(joint, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("score", "report", "hc50-refresh",
                          "sa-pa-select", "sa-pa-evaluate")
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--chunk-size", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.chunk_size < 1 or args.workers < 1:
        parser.error("chunk size and workers must be positive")
    if args.phase in ("sa-pa-select", "sa-pa-evaluate") and args.output == OUTPUT:
        args.output = SA_PA_TRIAL_OUTPUT
    if args.phase == "hc50-refresh":
        refresh_hc50(args.output, args.chunk_size, args.workers)
    elif args.phase == "score":
        score(args.output, args.chunk_size)
    elif args.phase == "sa-pa-select":
        select_sa_pa_trial(args.output)
    elif args.phase == "sa-pa-evaluate":
        evaluate_sa_pa_trial(args.output)
    else:
        report(args.output)


if __name__ == "__main__":
    main()
