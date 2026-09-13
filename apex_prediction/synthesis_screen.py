"""Annotate synthesis review flags; never discard peptides or predict success."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from run import AMINO_ACIDS, ROOT, sha256


RULES = {
    "length_gt": 30, "hydrophobic_residues": "AVILMFWY",
    "hydrophobic_fraction_gt": 0.5, "hydrophobic_run_ge": 3,
    "repeat_window": 5, "repeat_count_ge": 3,
}
STATUS = ("未触发审查规则", "建议合成审查", "输入异常，暂缓")
FLAGS = ("long", "hydrophobic_fraction", "hydrophobic_run", "repeat", "cys")


def annotate(sequence: str, declared_length: str) -> dict:
    """Return flags and inclusive 1-based positions, without normalizing input."""
    errors = []
    if not sequence:
        errors.append("空序列")
    if set(sequence) - AMINO_ACIDS:
        errors.append("非标准大写氨基酸字符")
    try:
        if float(declared_length) != len(sequence):
            errors.append("长度不一致")
    except ValueError:
        errors.append("长度字段无效")
    result = {"synth_actual_length": len(sequence), "synth_input_errors": ";".join(errors)}
    hydrophobic = set(RULES["hydrophobic_residues"])
    runs = []
    start = 0
    while start < len(sequence):
        if sequence[start] not in hydrophobic:
            start += 1
            continue
        end = start + 1
        while end < len(sequence) and sequence[end] in hydrophobic:
            end += 1
        runs.append({"start": start + 1, "end": end, "fragment": sequence[start:end]})
        start = end
    repeated = []
    window = RULES["repeat_window"]
    for start in range(len(sequence) - window + 1):
        fragment = sequence[start:start + window]
        hits = sorted(aa for aa, count in Counter(fragment).items()
                      if count >= RULES["repeat_count_ge"])
        if hits:
            repeated.append({"start": start + 1, "end": start + window,
                             "fragment": fragment, "residues": hits})
    fraction = sum(aa in hydrophobic for aa in sequence) / len(sequence) if sequence else None
    longest = max((len(r["fragment"]) for r in runs), default=0)
    result.update({
        "synth_hydrophobic_fraction": fraction,
        "synth_longest_hydrophobic_run": longest,
        "synth_hydrophobic_fragments": json.dumps([
            r for r in runs if len(r["fragment"]) >= RULES["hydrophobic_run_ge"]
        ]),
        "synth_repeat_windows": json.dumps(repeated),
    })
    for aa in "CMW":
        positions = [i + 1 for i, residue in enumerate(sequence) if residue == aa]
        result[f"synth_{aa}_count"] = len(positions)
        result[f"synth_{aa}_positions"] = json.dumps(positions)
    flags = [len(sequence) > RULES["length_gt"],
             fraction is not None and fraction > RULES["hydrophobic_fraction_gt"],
             longest >= RULES["hydrophobic_run_ge"], bool(repeated), "C" in sequence]
    for flag, value in zip(FLAGS, flags):
        result[f"synth_flag_{flag}"] = value
    reasons = [label for label, hit in zip(
        ("长度>30", "疏水比例>50%", "连续疏水残基>=3", "5残基窗口内同残基>=3", "含Cys，需确认化学形式"),
        flags,
    ) if hit]
    result["synth_status"] = STATUS[2] if errors else STATUS[1] if any(flags) else STATUS[0]
    result["synth_review_reasons"] = ";".join(reasons)
    result["synth_chemical_form"] = "待确认：末端修饰、二硫键、交付量、纯度及溶解要求"
    return result


def main() -> None:
    """Preserve all rows and write diagnostics plus complete-run provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT.parent / "versions/baseline/ec_sa_selection/candidate_pool/candidates.csv")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "versions/baseline/ec_sa_selection/synthesis_review")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    input_hash = sha256(args.input)
    source = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    if source.empty or not {"sequence", "length"}.issubset(source.columns):
        raise ValueError("Expected nonempty input with sequence and length columns")
    if any(c.startswith("synth_") for c in source):
        raise ValueError("Input already contains synthesis screening columns")
    annotations = pd.DataFrame([annotate(s, n) for s, n in zip(source.sequence, source.length)])
    counts = source.sequence.map(source.sequence.value_counts())
    annotations["synth_duplicate_sequence"] = counts.gt(1)
    # String identity only: actual chemical forms remain unconfirmed.
    first_rows = {}
    annotations["synth_first_sequence_row"] = [
        first_rows.setdefault(s, i + 1) for i, s in enumerate(source.sequence)
    ]
    summary = []
    for scope, indices in (("all", np.arange(len(source))),):
        subset = annotations.iloc[indices]
        metrics = {f"status:{s}": subset.synth_status.eq(s).sum() for s in STATUS}
        metrics.update({f"rule:{f}": subset[f"synth_flag_{f}"].sum() for f in FLAGS})
        metrics["duplicate_sequence_rows"] = subset.synth_duplicate_sequence.sum()
        for metric, count in metrics.items():
            summary.append({"scope": scope, "metric": metric, "count": int(count),
                            "n": len(subset), "fraction": float(count / len(subset))})
    args.output.mkdir(parents=True, exist_ok=False)
    pd.concat([source, annotations], axis=1).to_csv(args.output / "candidates.csv", index=False)
    pd.DataFrame(summary).to_csv(args.output / "summary.csv", index=False)
    metadata = {
        "status": "complete", "n": len(source), "input": str(args.input.resolve()),
        "input_sha256": input_hash, "script_sha256": sha256(Path(__file__)),
        "rules": RULES, "positions": "1-based inclusive; first_sequence_row excludes CSV header",
        "assumption": "standard L-amino-acid linear peptides; chemical form unconfirmed",
        "behavior": "annotation only; no deletion; no MIC or HC50 cutoff; M/W advisory only",
        "top_selection": "none; independent of predictions",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(annotations.synth_status.value_counts().to_string())
    print(f"Saved {len(source)} rows: {args.output}")


if __name__ == "__main__":
    main()
