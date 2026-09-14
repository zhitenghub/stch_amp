from __future__ import annotations

from collections import Counter

import numpy as np


def max_run_fraction(seq: str) -> float:
    if not seq:
        return 0.0
    longest = 1
    current = 1
    for prev, aa in zip(seq, seq[1:]):
        if aa == prev:
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    return longest / len(seq)


def dominant_aa_fraction(seq: str) -> float:
    if not seq:
        return 0.0
    return max(Counter(seq).values()) / len(seq)


def normalized_sequence_entropy(seq: str) -> float:
    """Return composition entropy on [0, 1], adjusted for sequence length."""
    if len(seq) <= 1:
        return 0.0
    probabilities = np.asarray(list(Counter(seq).values()), dtype=np.float64) / len(seq)
    entropy = -float(np.sum(probabilities * np.log(probabilities)))
    max_entropy = np.log(min(len(seq), 20))
    return entropy / float(max_entropy) if max_entropy > 0.0 else 0.0


def max_kmer_fraction(seq: str, k: int = 2) -> float:
    if len(seq) < k or k < 1:
        return 0.0
    counts = Counter(seq[index : index + k] for index in range(len(seq) - k + 1))
    return max(counts.values()) / (len(seq) - k + 1)


def low_complexity_penalty(seq: str) -> float:
    """Penalize low-diversity and highly repetitive candidate sequences."""
    if not seq:
        return 1.0

    entropy = normalized_sequence_entropy(seq)
    unique_score = min(1.0, len(set(seq)) / min(len(seq), 8))
    dominant = dominant_aa_fraction(seq)
    run = max_run_fraction(seq)
    dipeptide_dominance = max_kmer_fraction(seq, k=2)

    entropy_risk = np.clip((0.62 - entropy) / 0.32, 0.0, 1.0)
    unique_risk = np.clip((0.55 - unique_score) / 0.35, 0.0, 1.0)
    dominant_risk = np.clip((dominant - 0.38) / 0.32, 0.0, 1.0)
    run_risk = np.clip((run - 0.25) / 0.35, 0.0, 1.0)
    dipeptide_risk = np.clip((dipeptide_dominance - 0.24) / 0.36, 0.0, 1.0)

    composition_risk = (
        0.55 * unique_risk
        + 0.25 * dipeptide_risk
        + 0.10 * dominant_risk
        + 0.10 * run_risk
    )
    return float(np.clip(max(float(entropy_risk), float(composition_risk)), 0.0, 1.0))
