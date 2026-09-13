"""Run synthesis screening, full APEX scoring, EC/SA STCH and diversity review."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_candidates import ROOT, SOURCE, prepare

# Reuse the existing frozen APEX adapter and synthesis rules, without copying models.
sys.path.insert(0, str(ROOT.parents[2] / "apex_prediction"))
import run as apex
from synthesis_screen import STATUS, RULES, annotate


LOGGER = logging.getLogger(__name__)
MIC_COLUMNS = [f"APEX_MIC_uM::{strain}" for strain in apex.STRAINS]


def edit_distance(left: str, right: str) -> int:
    """Exact Levenshtein distance using unit insertion/deletion/substitution costs."""
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, start=1):
        current = [i]
        for j, b in enumerate(right, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def diversity_order(ranked: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Greedily retain STCH-ordered representatives with pairwise NED > threshold.

    NED is edit distance / max sequence length. Every deferred sequence is linked
    to a better-ranked retained representative; no transitive cluster exclusions.
    """
    if not np.isfinite(threshold) or not 0 <= threshold < 1:
        raise ValueError("NED threshold must be finite and in [0, 1)")
    kept, diagnostics = [], []
    for index, row in ranked.iterrows():
        match, distance = None, None
        for other in kept:
            sequence = ranked.at[other, "sequence"]
            length = max(len(row.sequence), len(sequence))
            if abs(len(row.sequence) - len(sequence)) / length > threshold:
                continue
            ned = edit_distance(row.sequence, sequence) / length
            if ned <= threshold and (distance is None or ned < distance):
                match, distance = other, ned
        if match is None:
            kept.append(index)
        diagnostics.append({
            "STCH_rank": row.STCH_rank, "sequence": row.sequence,
            "diversity_representative": match is None,
            "matched_better_rank": "" if match is None else int(ranked.at[match, "STCH_rank"]),
            "matched_NED": distance,
        })
    return ranked.loc[kept].copy(), pd.DataFrame(diagnostics)


def run_pipeline(args: argparse.Namespace) -> None:
    """Execute a fresh run; preserve all screening records and prediction provenance."""
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    if args.batch_size < 1 or args.expected_count < 0 or (args.budget is not None and args.budget < 1):
        raise ValueError("Invalid batch size, expected count or budget")
    if not np.isfinite(args.ned_threshold) or not 0 <= args.ned_threshold < 1:
        raise ValueError("NED threshold must be in [0, 1)")
    if not np.isfinite(args.mu) or args.mu <= 0:
        raise ValueError("mu must be positive and finite")
    if not 1 <= args.min_length <= args.max_length <= 50:
        raise ValueError("Length limits must satisfy 1 <= min <= max <= 50")
    metadata = prepare(args.input, args.output / "01_input", args.expected_count)
    source = pd.read_csv(args.output / "01_input/candidates.csv", keep_default_na=False)
    LOGGER.info("Validated %d unique candidates", len(source))
    valid_count = len(source)
    length_ok = source.length.between(args.min_length, args.max_length)
    source.loc[~length_ok].to_csv(args.output / "01_input/outside_length_range.csv", index=False)
    source = source.loc[length_ok].reset_index(drop=True)
    if source.empty:
        raise ValueError("No candidates within length range")
    for stage in ("02_synthesis", "03_apex", "05_diversity", "06_shortlist"):
        (args.output / stage).mkdir()
    source.to_csv(args.output / "01_input/length_eligible.csv", index=False)
    annotations = pd.DataFrame([annotate(s, str(n)) for s, n in zip(source.sequence, source.length)])
    screened = pd.concat([source, annotations], axis=1)
    screened.to_csv(args.output / "02_synthesis/all_review.csv", index=False, encoding="utf-8-sig")
    clean = screened.synth_status.eq(STATUS[0])
    screened.loc[~clean].to_csv(args.output / "02_synthesis/needs_review.csv", index=False, encoding="utf-8-sig")
    eligible = source.loc[clean if args.synthesis_scope == "unflagged" else screened.synth_status.ne(STATUS[2])].copy()
    if eligible.empty:
        raise ValueError("No candidates eligible for prediction")
    eligible.to_csv(args.output / "03_apex/input.csv", index=False)
    LOGGER.info("Synthesis: %d unflagged, %d need review; evaluating %d", int(clean.sum()), int((~clean).sum()), len(eligible))
    LOGGER.info("Predicting all %d eligible sequences in one APEX run", len(eligible))
    subprocess.run([
        sys.executable, "-B", str(apex.ROOT / "run.py"), "--input",
        str(args.output / "03_apex/input.csv"), "--output",
        str(args.output / "03_apex/full_prediction"), "--expected-count",
        str(len(eligible)), "--batch-size", str(args.batch_size), "--device", args.device,
    ], check=True)
    predictions = pd.read_csv(args.output / "03_apex/full_prediction/predictions.csv")
    if predictions.sequence.duplicated().any() or predictions.sequence.tolist() != eligible.sequence.tolist():
        raise ValueError("APEX predictions do not preserve the eligible input sequence order")
    predictions.to_csv(args.output / "03_apex/predictions.csv", index=False)
    subprocess.run([
        sys.executable, "-B", str(ROOT / "select_candidates.py"),
        "--input", str(args.output / "03_apex/predictions.csv"), "--output", str(args.output / "04_stch"),
        "--expected-count", str(len(eligible)), "--mu", str(args.mu),
    ], check=True)
    ranked = pd.read_csv(args.output / "04_stch/all_ranked.csv")
    LOGGER.info("Checking sequence diversity after STCH ranking for %d candidates", len(ranked))
    representatives, diagnostics = diversity_order(ranked, args.ned_threshold)
    diagnostics.to_csv(args.output / "05_diversity/review.csv", index=False, encoding="utf-8-sig")
    representatives.to_csv(args.output / "05_diversity/diverse_ranked.csv", index=False, encoding="utf-8-sig")
    count = len(representatives) if args.budget is None else min(args.budget, len(representatives))
    chosen = representatives.head(count)
    stem = "priority_candidates" if args.budget is None else f"selected_{count}"
    chosen.to_csv(args.output / "06_shortlist" / f"{stem}.csv", index=False, encoding="utf-8-sig")
    with (args.output / "06_shortlist" / f"{stem}.fasta").open("x", encoding="utf-8") as handle:
        for row in chosen.itertuples(index=False):
            handle.write(f">EC_SA_rank_{row.STCH_rank}\n{row.sequence}\n")
    representatives.iloc[count:].to_csv(args.output / "06_shortlist/reserves.csv", index=False, encoding="utf-8-sig")
    metadata.update({
        "status": "complete", "synthesis_scope": args.synthesis_scope, "synthesis_rules": RULES,
        "min_length": args.min_length, "max_length": args.max_length,
        "length_eligible": len(source), "outside_length_range": valid_count - len(source),
        "synthesis_unflagged": int(clean.sum()), "synthesis_review": int((~clean).sum()),
        "predicted_count": len(predictions), "prediction_mode": "full cohort; no historical result reuse",
        "ned_threshold": args.ned_threshold, "diversity_representatives": len(representatives),
        "diversity_method": "STCH-ordered greedy representatives, NED=Levenshtein/max(length); defer <= threshold",
        "budget": args.budget, "exported_count": count,
        "budget_shortfall": 0 if args.budget is None else max(0, args.budget - count),
        "selection_status": "priority order; budget not specified" if args.budget is None else "provisional budget shortlist",
        "mu": args.mu, "device": args.device, "batch_size": args.batch_size,
        "code_hashes": {str(p): apex.sha256(p) for p in [Path(__file__), ROOT / "prepare_candidates.py", ROOT / "select_candidates.py", apex.ROOT / "synthesis_screen.py", apex.ROOT / "run.py"]},
        "output_hashes": {str(p.relative_to(args.output)): apex.sha256(p) for p in sorted(args.output.rglob("*.csv"))},
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    })
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Complete: %d priority candidates; %s", len(chosen), args.output / "06_shortlist" / f"{stem}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=ROOT / "results_16670")
    parser.add_argument("--expected-count", type=int, default=16670)
    parser.add_argument("--synthesis-scope", choices=("unflagged", "all-valid"), default="unflagged")
    parser.add_argument("--mu", type=float, default=0.05)
    parser.add_argument("--ned-threshold", type=float, default=0.20)
    parser.add_argument("--budget", type=int, default=30, help="Preferred shortlist size; all representatives also retained")
    parser.add_argument("--min-length", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_pipeline(args)
