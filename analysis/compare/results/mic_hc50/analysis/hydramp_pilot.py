"""Locked offline HydrAMP auxiliary-screening pilot; no generator updates.

Run prepare in hydramp_compare, then evaluate in mic_hc50. The latter phase
scores only locked cohorts, persists actual per-sequence predictions, and reports
an exploratory comparison. HydrAMP checkpoints are used only up to 25 aa.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[5]
PROPERTIES = ("mic_sa_um", "mic_ec_um", "mic_pa_um", "hc50_um")
ARMS = ("internal", "hydramp_gate", "length_matched_internal")


def digest(path: Path) -> str:
    """Hash an input without loading large model files into memory."""
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path: Path, value: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def prepare(args: argparse.Namespace) -> None:
    """Freeze rules, score native classifiers, and lock three equal-size arms."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    if args.output.exists() and {path.name for path in args.output.iterdir()} != {"protocol.json"}:
        raise FileExistsError("Pilot output exists; use a new output directory.")
    candidates = pd.read_csv(args.candidates)
    if candidates.sequence.duplicated().any():
        raise ValueError("Candidate sequences must be unique.")
    alphabet = set("ACDEFGHIKLMNPQRSTVWY")
    if not candidates.sequence.map(lambda seq: bool(seq) and set(seq) <= alphabet).all():
        raise ValueError("Candidates contain non-canonical or empty sequences.")
    if not np.isfinite(candidates.tchebycheff_score).all():
        raise ValueError("Non-finite internal ranking score.")
    candidates["length"] = candidates.sequence.str.len()
    pool = candidates.loc[candidates.length <= (40 if args.length_stratified else 25)].copy()
    pool = pool.sort_values(["tchebycheff_score", "sequence"], kind="mergesort")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidates": str(args.candidates), "candidates_sha256": digest(args.candidates),
        "source_root": str(args.source_root), "maximum_length": 25,
        "requested_n_per_arm": args.count, "amp_threshold": 0.8, "low_mic_threshold": 0.8,
        "ranking": "ascending original tchebycheff_score; sequence tie-break",
        "arms": {
            "internal": "top n from all eligible <=25 aa candidates",
            "hydramp_gate": "AMP>=0.8 AND low-MIC>=0.8, then original internal rank",
            "length_matched_internal": "best original internal rank per exact length, matching treatment counts",
        },
        "shortfall": "n=min(requested_n, native_gate_pass_count); do not relax thresholds",
        "exploratory_success_rule": "n>=100; E.coli pass rate +5 percentage points or more versus BOTH controls; no other property pass rate decreases by more than 5 percentage points versus either control",
        "external_labels_used_for_selection": False,
        "external_properties": list(PROPERTIES),
        "external_thresholds_um": {"MIC_max": 10.0, "HC50_min": 100.0},
        "external_reference_log10_tolerance": 0.001,
        "interpretation": "offline screening pilot only; does not establish improved iterative generation or performance for 26-40 aa",
        "native_model_sha256": {
            str(path.relative_to(args.source_root)): digest(path)
            for model in ("amp_classifier", "mic_classifier")
            for path in sorted((args.source_root / "models" / model).rglob("*"))
            if path.is_file()
        },
    }
    protocol_path = args.output / "protocol.json"
    if args.length_stratified:
        baseline = pool.head(args.count)
        protocol.update({
            "maximum_length": 40, "length_stratified": True,
            "short_quota": int((baseline.length <= 25).sum()),
            "long_quota": int((baseline.length > 25).sum()),
            "shortfall": "fail if requested total or fixed short quota cannot be filled; never transfer quotas",
            "arms": {
                "internal": "original top n across all eligible <=40 aa",
                "hydramp_gate": "fixed baseline short quota with native gate; identical baseline long sequences",
                "length_matched_internal": "exact treatment length counts; identical baseline long sequences",
            },
            "interpretation": "offline length-stratified screening only; long peptides keep original ranking, never truncated or native-scored",
        })
    if protocol_path.exists():
        locked = json.loads(protocol_path.read_text(encoding="utf-8"))
        protocol["locked_at_utc"] = locked["locked_at_utc"]
        if protocol != locked:
            raise ValueError("Retry would change the locked protocol.")
    else:
        write_json(protocol_path, protocol)
    sys.path.insert(0, str(args.source_root))
    from amp.data_utils.sequence import pad, to_one_hot
    from amp.utils.basic_model_serializer import BasicModelSerializer

    models = [BasicModelSerializer().load_model(str(args.source_root / "models" / name))()
              for name in ("amp_classifier", "mic_classifier")]

    def score(sequences: List[str]) -> np.ndarray:
        if not sequences:
            return np.empty((0, 2))
        if any(len(seq) > 25 for seq in sequences):
            raise ValueError("HydrAMP cannot score sequences longer than 25 aa; truncation is forbidden.")
        encoded = pad(to_one_hot(sequences), max_length=25)
        values = np.column_stack([model.predict(encoded, batch_size=256, verbose=0).reshape(-1)
                                  for model in models])
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise RuntimeError("Invalid HydrAMP probabilities.")
        return values

    reference_path = ROOT / "analysis/compare/runs/exp10_full_repeat03/native_outputs/hydramp/original_output.csv"
    historical = pd.read_csv(reference_path)
    # Exporting decoded strings removes zero tokens. Only full-length strings
    # preserve the exact historical classifier input without its padding layout.
    reference = historical.loc[historical.sequence.str.len() == 25].head(32)
    if len(reference) < 32:
        raise ValueError("Insufficient unchanged full-length reference inputs.")
    reference_expected = reference[["native_amp_probability", "native_low_mic_probability"]].values
    reference_error = float(np.max(np.abs(score(reference.sequence.tolist()) - reference_expected)))
    if reference_error > 1e-5:
        raise RuntimeError("Native classifier reference mismatch: {}".format(reference_error))
    historical_subset = historical.head(32)
    exported_error = float(np.max(np.abs(
        score(historical_subset.sequence.tolist()) -
        historical_subset[["native_amp_probability", "native_low_mic_probability"]].values
    )))
    short = pool.length <= 25
    values = score(pool.loc[short, "sequence"].tolist())
    pool["native_applicable"] = short
    pool["native_amp_probability"] = np.nan
    pool["native_low_mic_probability"] = np.nan
    pool["native_gate"] = pd.Series(None, index=pool.index, dtype=object)
    pool.loc[short, "native_amp_probability"] = values[:, 0]
    pool.loc[short, "native_low_mic_probability"] = values[:, 1]
    pool.loc[short, "native_gate"] = (values[:, 0] >= 0.8) & (values[:, 1] >= 0.8)
    keep = ["sequence", "length", "tchebycheff_score", "native_applicable", "native_amp_probability", "native_low_mic_probability", "native_gate"]
    pool[keep].to_csv(args.output / "native_scores.csv", index=False)
    accepted = pool.loc[pool.native_gate.fillna(False).astype(bool)]
    n = min(args.count, len(accepted))
    if n == 0 and not args.length_stratified:
        write_json(args.output / "selection_report.json", {"eligible_count": len(pool), "gate_pass_count": 0})
        raise RuntimeError("No candidates pass the fixed native gate.")
    treatment = accepted.head(n)
    length_counts = Counter(treatment.length.tolist())
    matched = pd.concat([pool.loc[pool.length == length].head(count)
                         for length, count in sorted(length_counts.items())]) if length_counts else pool.head(0)
    groups = {"internal": pool.head(n), "hydramp_gate": treatment, "length_matched_internal": matched}
    if args.length_stratified:
        n = args.count
        baseline = pool.head(n)
        quota = protocol["short_quota"]
        if len(baseline) != n or len(accepted) < quota:
            raise RuntimeError("Insufficient candidates for locked length quotas; thresholds unchanged.")
        long_group = baseline.loc[baseline.length > 25]
        short_treatment = accepted.head(quota)
        treatment = pd.concat([short_treatment, long_group])
        matched_parts = [pool.loc[pool.length == length].head(count)
                         for length, count in sorted(Counter(short_treatment.length).items())]
        matched = pd.concat(matched_parts + [long_group])
        groups = {"internal": baseline, "hydramp_gate": treatment, "length_matched_internal": matched}
    cohorts = pd.concat([frame[keep].assign(arm=arm) for arm, frame in groups.items()], ignore_index=True)
    cohorts.to_csv(args.output / "cohorts.csv", index=False)
    overlap = {arm: len(set(frame.sequence) & set(treatment.sequence)) for arm, frame in groups.items()}
    report = {
        "source_count": len(candidates), "eligible_count": len(pool), "excluded_over_maximum_length": len(candidates)-len(pool),
        "length_stratified": args.length_stratified,
        "native_not_applicable_count": int((~short).sum()),
        "length_group_quotas": {arm: {"up_to_25": int((frame.length <= 25).sum()), "26_to_40": int((frame.length > 25).sum())} for arm, frame in groups.items()},
        "gate_pass_count": len(accepted), "n_per_arm": n, "unique_external_sequences": cohorts.sequence.nunique(),
        "native_reference_max_absolute_error": reference_error,
        "native_reference_length": 25,
        "historical_exported_string_max_probability_difference": exported_error,
        "historical_padding_note": "Historical scores were computed on raw decoder tokens; string export removes zero tokens. Pilot scores canonical full strings with official post-padding, and does not reuse historical native probabilities.",
        "native_reference_sha256": digest(reference_path),
        "cohorts_sha256": digest(args.output / "cohorts.csv"),
        "protocol_sha256": digest(args.output / "protocol.json"),
        "native_scores_sha256": digest(args.output / "native_scores.csv"),
        "overlap_with_treatment": overlap,
        "length_histograms": {arm: {str(k): int(v) for k,v in Counter(frame.length).items()} for arm,frame in groups.items()},
    }
    write_json(args.output / "selection_report.json", report)
    print(json.dumps(report, indent=2), flush=True)


def evaluate(args: argparse.Namespace) -> None:
    """Apply frozen external scorers after cohort lock, retaining actual scores."""
    from .run import _load_config, inspect_assets, _score_missing_sequences

    report = json.loads((args.output / "selection_report.json").read_text(encoding="utf-8"))
    for name in ("cohorts", "protocol", "native_scores"):
        suffix = ".json" if name == "protocol" else ".csv"
        if digest(args.output / (name + suffix)) != report[name + "_sha256"]:
            raise ValueError("Locked pilot inputs changed: " + name)
    prediction_path = args.output / "external_predictions.csv"
    if prediction_path.exists():
        raise FileExistsError("External predictions already exist; use report phase.")
    config_path = Path(__file__).with_name("config.json")
    config = _load_config(config_path)
    assets, fingerprint = inspect_assets(config, root=ROOT, config_path=config_path)
    frozen_dir = ROOT / "analysis/compare/results/mic_hc50/output/experiment_00"
    old_assets = json.loads((frozen_dir / "run.json").read_text(encoding="utf-8"))["models"]
    for key, value in assets["sha256"].items():
        if not key.startswith("local_") and old_assets["sha256"].get(key) != value:
            raise ValueError("External model/preprocessing asset changed: " + key)
    baseline = pd.read_csv(frozen_dir / "predictions.csv").drop_duplicates("sequence").set_index("sequence")
    cohorts = pd.read_csv(args.output / "cohorts.csv")
    sequences = sorted(set(cohorts.sequence))
    missing = [seq for seq in sequences if seq not in baseline.index]
    reference = sorted(set(sequences) & set(baseline.index))[:12]
    if not reference:
        reference = baseline.index.tolist()[:12]
    score_input = list(dict.fromkeys(missing + reference))
    print("Locked unique={}, cached={}, new={}, reference={}".format(len(sequences), len(sequences)-len(missing), len(missing),len(reference)), flush=True)
    # Existing subprocess scorer starts in ROOT; expose its package parent.
    os.environ["PYTHONPATH"] = str(ROOT.parent) + os.pathsep + os.environ.get("PYTHONPATH", "")
    fresh, validation = _score_missing_sequences(score_input, config=config, root=ROOT)
    reference_errors = {}
    for column in PROPERTIES:
        before = np.array([float(baseline.loc[seq, column]) for seq in reference])
        after = np.array([float(fresh[seq][column]) for seq in reference])
        reference_errors[column] = float(np.max(np.abs(np.log10(before)-np.log10(after))))
        before_pass = before >= 100 if column == "hc50_um" else before <= 10
        after_pass = after >= 100 if column == "hc50_um" else after <= 10
        if reference_errors[column] > 0.001 or not np.array_equal(before_pass, after_pass):
            raise RuntimeError("External reference mismatch: {}".format(column))
    rows = []
    for seq in sequences:
        values = fresh[seq] if seq in fresh else baseline.loc[seq].to_dict()
        row = {"sequence": seq, "score_origin": "fresh" if seq in fresh else "experiment_00_frozen"}
        row.update({column: float(values[column]) for column in PROPERTIES})
        if not all(math.isfinite(row[column]) and row[column] > 0 for column in PROPERTIES):
            raise ValueError("Non-positive/non-finite external prediction.")
        rows.append(row)
    pd.DataFrame(rows).to_csv(prediction_path, index=False)
    write_json(args.output / "evaluation_report.json", {
        "finished_at_utc": datetime.now(timezone.utc).isoformat(), "asset_fingerprint": fingerprint,
        "models": assets, "embedding_validation": validation, "reference_log10_errors": reference_errors,
        "new_sequence_count": len(missing), "available_frozen_count": len(sequences)-len(missing),
        "reused_count": sum(row["score_origin"] == "experiment_00_frozen" for row in rows),
        "rescored_reference_count": len(reference),
        "frozen_predictions_sha256": digest(frozen_dir / "predictions.csv"),
        "predictions_sha256": digest(prediction_path), "cohorts_sha256": report["cohorts_sha256"],
    })
    summarize(args)


def summarize(args: argparse.Namespace) -> None:
    """Report rates/medians and the prospectively fixed descriptive criterion."""
    cohorts = pd.read_csv(args.output / "cohorts.csv")
    predictions = pd.read_csv(args.output / "external_predictions.csv")
    data = cohorts.merge(predictions, on="sequence", validate="many_to_one")
    if len(data) != len(cohorts):
        raise ValueError("Some locked candidates have no external score.")
    rows = []
    for arm in ARMS:
        group = data.loc[data.arm == arm]
        flags = group[list(PROPERTIES[:3])] <= 10
        tests = {column: (group[column] >= 100 if column == "hc50_um" else group[column] <= 10) for column in PROPERTIES}
        tests["any_mic_and_hc50"] = flags.any(axis=1) & (group.hc50_um >= 100)
        tests["all_mic_and_hc50"] = flags.all(axis=1) & (group.hc50_um >= 100)
        for metric, passed in tests.items():
            n, k = len(group), int(passed.sum())
            p, z = k/n, 1.959963984540054
            center = (p+z*z/(2*n))/(1+z*z/n)
            radius = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
            rows.append({"arm": arm, "metric": metric, "n": n, "n_pass": k,
                         "pass_percent": 100*p, "wilson_low_percent": 100*(center-radius),
                         "wilson_high_percent": 100*(center+radius),
                         "median_um": float(group[metric].median()) if metric in PROPERTIES else None})
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output / "metrics.csv", index=False)
    rates = summary.pivot(index="arm", columns="metric", values="pass_percent")
    deltas = rates.loc[["internal", "length_matched_internal"]].copy()
    for arm in deltas.index:
        deltas.loc[arm] = rates.loc["hydramp_gate"] - rates.loc[arm]
    deltas.to_csv(args.output / "rate_differences_pp.csv", index_label="control")
    n = int(summary.n.iloc[0])
    passed = n >= 100 and all(deltas.loc[arm,"mic_ec_um"] >= 5-1e-10 and
             all(deltas.loc[arm,col] >= -5-1e-10 for col in ("mic_sa_um","mic_pa_um","hc50_um"))
             for arm in deltas.index)
    selection = json.loads((args.output / "selection_report.json").read_text(encoding="utf-8"))
    lines = ["# HydrAMP 原生活性辅助筛选离线试验", "",
             "固定协议：protocol.json；使用 Experiment 00 最终候选中≤25 aa 的完整序列。", "",
             "原生 AMP≥0.8 且低 MIC 概率≥0.8 后，仍按原 STCH score 排序。外部预测不参与选择。", "",
             "候选池 {} 条；原生门槛通过 {} 条；每组 {} 条。".format(selection["eligible_count"],selection["gate_pass_count"],n), "",
             "|组别|SA MIC通过率|EC MIC通过率|PA MIC通过率|HC50通过率|任一MIC且HC50|三MIC且HC50|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    labels = {"internal": "原内部排序", "hydramp_gate": "HydrAMP门槛＋原内部排序", "length_matched_internal": "长度匹配的内部排序对照"}
    for arm in ARMS:
        lines.append("|{}|{}|".format(labels[arm],"|".join("{:.2f}%".format(rates.loc[arm,col]) for col in (*PROPERTIES,"any_mic_and_hc50","all_mic_and_hc50"))))
    lines.extend(["", "预先固定的探索性判据：{}。".format("通过" if passed else "未通过"), "",
                  "判据要求：n≥100；相对两个对照，EC通过率均至少+5个百分点，其他三项均不下降超过5个百分点。", "",
                  "长度匹配对照按 treatment 的每个精确长度配额，选取内部 STCH score 最好的序列。各组可能重叠，不能按独立样本解释差异。", "",
                  "这是同一生成池的离线筛选比较，不证明迭代生成质量改善，也不证明最终2000条胜过其他方法。26–40 aa未评分、未截断。", "",
                  "本次每组200条短肽并非Figure 4中原先的2000条队列，不能把两者通过率差异解释为同一比较。", "",
                  "原生模型校验：32条完整25-aa参考序列的最大预测误差为 {:.3g}；历史字符串重编码与旧原生评分最大差异为 {:.3g}。旧生成器评分输入含零符号，导出字符串会移除零符号；本试验一律使用完整字符串经官方后补齐编码后的重新评分。".format(selection["native_reference_max_absolute_error"], selection["historical_exported_string_max_probability_difference"]), "",
                  "外部结果用于本次探索性评价，既有Experiment 00结果此前已被查看，不属于全新盲测。运行前已固定筛选规则和名单。", "",
                  "Wilson区间仅为候选比例的描述性区间，不覆盖模型预测误差、序列同源性或运行间变异。", "",
                  "各个序列的真实外部预测见 external_predictions.csv，固定名单见 cohorts.csv；没有构造或替代预测数据。", ""])
    if selection.get("length_stratified"):
        lines[2] = "固定协议：protocol.json；使用≤40 aa完整序列。≤25 aa辅助筛选；26–40 aa保留原内部排序选中的相同序列。"
        lines = [line for line in lines if "26–40 aa未评分" not in line and "本次每组200条短肽" not in line]
        lines.extend(["", "各组固定长度配额：{}。长肽原生概率为空，不视为筛选失败；HC50未使用HydrAMP。".format(selection["length_group_quotas"]),
                      "本次仅验证离线筛选，不代表正式迭代改进或最终2000条的效果。分长度结果见 metrics_by_length.csv。"])
        length_rows = []
        for arm in ARMS:
            for label, mask in (("up_to_25", data.length <= 25), ("26_to_40", data.length > 25)):
                group = data.loc[(data.arm == arm) & mask]
                for column in PROPERTIES:
                    flags = group[column] >= 100 if column == "hc50_um" else group[column] <= 10
                    length_rows.append({"arm": arm, "length_group": label, "metric": column,
                                        "n": len(group), "n_pass": int(flags.sum()),
                                        "pass_percent": 100*float(flags.mean()) if len(group) else None})
        pd.DataFrame(length_rows).to_csv(args.output / "metrics_by_length.csv", index=False)
    (args.output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "evaluate", "report"))
    parser.add_argument("--candidates", type=Path, default=ROOT / "outputs/experiment_00/generation/final_harvest/final_harvest_candidates.csv")
    parser.add_argument("--source-root", type=Path, default=ROOT.parent / "pepzoo")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--length-stratified", action="store_true")
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    if args.output is None:
        name = "hydramp_length_stratified_pilot" if args.length_stratified else "hydramp_auxiliary_pilot"
        args.output = ROOT / "outputs/experiment_00/analysis" / name
    if args.count < 1:
        parser.error("--count must be positive")
    {"prepare": prepare, "evaluate": evaluate, "report": summarize}[args.phase](args)


if __name__ == "__main__":
    main()
