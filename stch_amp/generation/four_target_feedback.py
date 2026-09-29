"""Opt-in four-target feedback preflight; never changes production configuration.

Replays frozen internal predictions to test quotas before spending training budget.
This is a selection experiment, not evidence of improved generation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .candidate_selection import _DiversityIndex

ROOT = Path(__file__).resolve().parents[2]
SPECIES = ("Staphylococcus aureus", "Escherichia coli", "Pseudomonas aeruginosa")
MIC_COLUMNS = tuple("robust_log10_MIC_" + name for name in SPECIES)


def composition_audit(sequences: pd.Series) -> dict:
    """Keep the production aggregate composition limits as hard pilot checks."""
    if sequences.empty:
        return {"composition_limits_passed": False}
    lengths = sequences.str.len()
    rkw = sequences.str.count("[RKW]") / lengths
    trp = sequences.str.count("W") / lengths
    density = (sequences.str.count("[KR]") - sequences.str.count("[DE]")) / lengths
    values = {
        "rkw_fraction": float((rkw * lengths).sum() / lengths.sum()),
        "trp_fraction": float((trp * lengths).sum() / lengths.sum()),
        "median_charge_density": float(density.median()),
        "rkw_tail_fraction": float((rkw > .45 + 1e-12).mean()),
        "trp_tail_fraction": float((trp > .10 + 1e-12).mean()),
    }
    values["composition_limits_passed"] = all(
        values[key] <= limit + 1e-12 for key, limit in (
            ("rkw_fraction", .30), ("trp_fraction", .05),
            ("median_charge_density", .22), ("rkw_tail_fraction", .10), ("trp_tail_fraction", .10)))
    return values


@dataclass(frozen=True)
class FeedbackQuota:
    """Pilot quotas; original 1000 generated + 1000 UniRef total is unchanged."""
    elite: int = 200
    pareto: int = 600
    historical: int = 200
    uniref: int = 1000
    identity_threshold: float = 0.65

    def __post_init__(self) -> None:
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 0
               for n in (self.elite, self.pareto, self.historical, self.uniref)):
            raise ValueError("Quotas must be nonnegative integers")
        if not 0 < self.identity_threshold <= 1:
            raise ValueError("Identity threshold must be in (0,1]")


def four_target_distances(frame: pd.DataFrame) -> np.ndarray:
    """Internal log-ratios: log10(MIC/10) x3 and log10(100/HC50)."""
    values = np.column_stack((frame[list(MIC_COLUMNS)].to_numpy(float) - 1,
                              2 - frame.robust_log10_hc50.to_numpy(float)))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite four-target internal predictions")
    return values


def pareto_order(values: np.ndarray, sequences: list[str]) -> list[int]:
    """Exact nondominated layers; worst-target then mean log-ratio tie-breaks."""
    remaining = sorted(range(len(values)), key=lambda i: (values[i].max(), values[i].mean(), sequences[i]))
    result = []
    while remaining:
        front, later = [], []
        for index in remaining:
            previous = values[front]
            dominated = len(front) and np.any(np.all(previous <= values[index], axis=1)
                                               & np.any(previous < values[index], axis=1))
            (later if dominated else front).append(index)
        result.extend(front)
        remaining = later
    return result


def select_four_target_feedback(
    current: pd.DataFrame, history: pd.DataFrame, *, quota: FeedbackQuota = FeedbackQuota(),
) -> tuple[pd.DataFrame, dict]:
    """Lock roles without external scores, duplicated peptides, or quota relaxation.

    High-performance gate generalizes the existing near-window rule to all four
    endpoints: all near, at least one strict; it does NOT mean all four strict.
    Missing history at initialization is explicitly filled by current Pareto
    candidates. Later history shortages are reported, never silently filled.
    """
    sources = [current.assign(feedback_source="current"), history.assign(feedback_source="history")]
    data = pd.concat(sources, ignore_index=True).drop_duplicates("sequence", keep="first").reset_index(drop=True)
    if not data.sequence.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]{1,40}").all():
        raise ValueError("Invalid candidate sequence")
    distance = four_target_distances(data)
    uncertainty = data.broad_log10_mic_uncertainty.to_numpy(float)
    mic_ood = data.mic_ood_penalty.to_numpy(float)
    hc_ood = data.hc50_ood_penalty.to_numpy(float)
    reliable = (np.isfinite(uncertainty) & (uncertainty >= 0) & (uncertainty <= .35)
                & np.isfinite(mic_ood) & (mic_ood >= 0) & (mic_ood <= .25)
                & np.isfinite(hc_ood) & (hc_ood >= 0) & (hc_ood <= .25))
    if not data.basic_feasible.isin([True, False]).all():
        raise ValueError("basic_feasible must be boolean")
    eligible = data.basic_feasible.to_numpy(bool) & reliable & (distance[:, 3] <= .30)
    elite = eligible & np.all(distance <= [.25, .25, .25, .30], axis=1) & np.any(distance <= 0, axis=1)
    current_mask = data.feedback_source.eq("current").to_numpy()
    diversity = _DiversityIndex(quota.identity_threshold)
    chosen, roles = [], []
    taken = set()

    def take(indices: list[int], count: int, role: str) -> int:
        accepted = 0
        for i in indices:
            if accepted >= count:
                break
            seq = data.sequence.iloc[i]
            if i in taken or not diversity.accepts(seq):
                continue
            chosen.append(i)
            roles.append(role)
            taken.add(i)
            diversity.add(seq)
            accepted += 1
        return accepted

    balanced = sorted(np.flatnonzero(elite & current_mask),
                      key=lambda i: (distance[i].max(), distance[i].mean(), data.sequence.iloc[i]))
    elite_count = take(balanced, quota.elite, "balanced_elite")
    historical_indices = np.flatnonzero(eligible & ~current_mask)
    historical_order = pareto_order(distance[historical_indices], data.sequence.iloc[historical_indices].tolist())
    history_count = take(historical_indices[historical_order].tolist(), quota.historical, "historical")
    bootstrap = history.empty
    current_indices = np.flatnonzero(eligible & current_mask)
    current_order = pareto_order(distance[current_indices], data.sequence.iloc[current_indices].tolist())
    pareto_target = quota.pareto + (quota.historical if bootstrap else 0)
    pareto_count = take(current_indices[current_order].tolist(), pareto_target, "pareto")
    selected = data.iloc[chosen].copy()
    selected["feedback_role"] = roles
    selected["four_target_worst_log_ratio"] = distance[chosen].max(axis=1) if chosen else []
    metrics = {
        "current_pool_count": len(current), "history_pool_count": len(history),
        "elite_eligible_before_diversity": int((elite & current_mask).sum()),
        "elite_selected": elite_count, "elite_target": quota.elite,
        "pareto_selected": pareto_count, "pareto_target": pareto_target,
        "historical_selected": history_count, "historical_target": 0 if bootstrap else quota.historical,
        "bootstrap_no_history": bootstrap, "uniref_target": quota.uniref,
        "ready_for_training": elite_count == quota.elite and pareto_count == pareto_target
                              and (bootstrap or history_count == quota.historical),
        "external_scores_used": False,
    }
    metrics["quotas_filled"] = metrics["ready_for_training"]
    metrics.update(composition_audit(selected.sequence))
    metrics["ready_for_training"] = metrics["quotas_filled"] and metrics["composition_limits_passed"]
    return selected, metrics


def run_preflight(output: Path, cycles: list[int]) -> None:
    """Replay real experiment00 pools; never silently launch incomplete training."""
    if output.exists():
        raise FileExistsError("Use a new pilot output directory")
    output.mkdir(parents=True)
    source_root = ROOT / "outputs/experiment_00/intermediate/cycles"
    protocol = {
        "stage": "offline_selection_preflight_only", "cycles": cycles,
        "quotas": FeedbackQuota().__dict__, "mic_target_um": 10, "hc50_target_um": 100,
        "near_log10_margins": [.25, .25, .25, .30],
        "proposal_cap_for_future_live_trial": 30000,
        "shortfall_action": "do not train; no relaxed thresholds or recycled quota slots",
        "predictions": "cached frozen internal experiment00 predictions; no fresh predictor invocation",
        "formal_config_modified": False, "inputs_sha256": {},
    }
    summaries = []
    for cycle in cycles:
        path = source_root / f"cycle_{cycle:03d}/basic_candidates.csv"
        current = pd.read_csv(path)
        protocol["inputs_sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        history_frames = []
        for previous in range(cycle):
            old_path = source_root / f"cycle_{previous:03d}/update_candidates.csv"
            old = pd.read_csv(old_path)
            old["source_cycle"] = previous
            history_frames.append(old)
            protocol["inputs_sha256"][str(old_path.relative_to(ROOT))] = hashlib.sha256(old_path.read_bytes()).hexdigest()
        history = pd.concat(history_frames, ignore_index=True).drop_duplicates("sequence") if history_frames else current.head(0)
        selected, metrics = select_four_target_feedback(current, history)
        selected.to_csv(output / f"cycle_{cycle:03d}_feedback.csv", index=False)
        summaries.append({"cycle": cycle, **metrics})
        print(f"Iteration {cycle}: elite {metrics['elite_selected']}/200; ready={metrics['ready_for_training']}", flush=True)
    pd.DataFrame(summaries).to_csv(output / "preflight_summary.csv", index=False)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/four_target_feedback_pilot")
    parser.add_argument("--cycles", type=int, nargs="+", default=[0, 6, 12])
    args = parser.parse_args()
    if not args.cycles or min(args.cycles) < 0:
        parser.error("cycles must be nonnegative")
    run_preflight(args.output, args.cycles)


if __name__ == "__main__":
    main()
