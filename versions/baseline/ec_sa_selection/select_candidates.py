"""Rank saved APEX predictions by E. coli and S. aureus worst-strain MIC."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp


ROOT = Path(__file__).resolve().parent
STRAINS = (
    "E. coli ATCC 11775", "E. coli AIC221", "E. coli AIC222",
    "S. aureus ATCC 12600", "S. aureus (ATCC BAA-1556) - MRSA",
)
MIC_COLUMNS = [f"APEX_MIC_uM::{strain}" for strain in STRAINS]
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


def species_objectives(values: np.ndarray) -> np.ndarray:
    """Return N by 2 worst-strain MICs in uM, ordered E. coli then S. aureus."""
    if values.ndim != 2 or values.shape[1] != 5 or values.shape[0] == 0:
        raise ValueError("Expected a nonempty N by 5 MIC matrix")
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Every target MIC must be finite and positive")
    return np.column_stack((values[:, :3].max(axis=1), values[:, 3:].max(axis=1)))


def stch_scores(losses: np.ndarray, mu: float) -> np.ndarray:
    """Compute equally weighted two-objective STCH; lower is better."""
    if not np.isfinite(mu) or mu <= 0:
        raise ValueError("mu must be finite and positive")
    return mu * logsumexp(losses / (2 * mu), axis=1)


def main() -> None:
    """Validate saved predictions and export compact rankings without overwriting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results_16670/03_apex/predictions.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results_16670/04_stch")
    parser.add_argument("--expected-count", type=int, default=0)
    parser.add_argument("--count", type=int, help="Optional top N; default exports all ranked candidates")
    parser.add_argument("--mu", type=float, default=0.05)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    source = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    missing = {"sequence", *MIC_COLUMNS} - set(source.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if source.empty or (args.expected_count and len(source) != args.expected_count):
        raise ValueError(f"Expected {args.expected_count} candidates, found {len(source)}")
    if args.count is not None and not 1 <= args.count <= len(source):
        raise ValueError("count must be between 1 and the input count")
    if source.sequence.duplicated().any() or any(
        not seq or set(seq) - AMINO_ACIDS for seq in source.sequence
    ):
        raise ValueError("Expected unique, nonempty canonical uppercase sequences")
    values = source[MIC_COLUMNS].to_numpy(dtype=float)
    objectives = species_objectives(values)
    logs = np.log10(objectives)
    lower, upper = float(logs.min()), float(logs.max())
    losses = (logs - lower) / (upper - lower) if upper > lower else np.zeros_like(logs)
    scores = stch_scores(losses, args.mu)
    order = np.argsort(scores, kind="stable")
    ranked = pd.DataFrame({
        "sequence": source.sequence,
        "STCH_score": scores,
        "E_coli_worst_MIC_uM": objectives[:, 0],
        "S_aureus_worst_MIC_uM": objectives[:, 1],
    })
    for i, strain in enumerate(STRAINS):
        ranked[f"{strain} MIC (uM)"] = values[:, i]
    ranked = ranked.iloc[order].copy()
    ranked.insert(0, "STCH_rank", np.arange(1, len(source) + 1))
    selected = ranked.head(args.count) if args.count is not None else None
    sensitivity = []
    main_top = set(order[:min(20, len(source))])
    for mu in sorted({0.02, 0.05, 0.10, args.mu}):
        alternate = np.argsort(stch_scores(losses, mu), kind="stable")
        sensitivity.append({
            "mu": mu, "top_n": len(main_top),
            "overlap_with_main": len(main_top & set(alternate[:len(main_top)])),
            "best_sequence": source.sequence.iloc[alternate[0]],
        })
    args.output.mkdir(parents=True, exist_ok=False)
    ranked.to_csv(args.output / "all_ranked.csv", index=False, encoding="utf-8-sig")
    if selected is not None:
        stem = f"selected_{args.count}"
        selected.to_csv(args.output / f"{stem}.csv", index=False, encoding="utf-8-sig")
        with (args.output / f"{stem}.fasta").open("x", encoding="utf-8") as handle:
            for row in selected.itertuples(index=False):
                handle.write(f">EC_SA_rank_{row.STCH_rank}\n{row.sequence}\n")
    metadata = {
        "status": "complete", "input": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_count": len(source), "exported_count": len(ranked) if selected is None else len(selected),
        "requested_count": args.count, "strains": STRAINS,
        "objectives": ["max E. coli MIC (3 strains)", "max S. aureus MIC (2 strains, including MRSA)"],
        "weights": [0.5, 0.5], "mu": args.mu, "ideal_reference": [0, 0],
        "log10_lower": lower, "log10_upper": upper,
        "normalization": "One shared range fitted on all N*2 species objectives, fixed across mu and selections; constant range -> zero losses",
        "formula": "mu * logsumexp(0.5 * normalized_log10_species_MIC / mu)",
        "selection": "top N if specified; otherwise all candidates sorted by STCH; no Pareto filtering",
        "ties": "stable input order", "sensitivity": sensitivity,
        "excluded_from_scoring": "HC50, other species, diversity, previous rankings",
        "interpretation": "Predicted MIC in uM; neither an experimental result nor a guaranteed synthesis shortlist",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Ranked {len(ranked)} candidates: {args.output / 'all_ranked.csv'}")


if __name__ == "__main__":
    main()
