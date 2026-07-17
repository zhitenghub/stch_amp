from __future__ import annotations

from collections import Counter

import numpy as np

from .fasta_utils import AMINO_ACIDS


HYDROPHOBIC = set("AILMFWYV")
AROMATIC = set("FWY")
BASIC = set("KRH")
ACIDIC = set("DE")

KYTE_DOOLITTLE = {
    "A": 1.8,
    "C": 2.5,
    "D": -3.5,
    "E": -3.5,
    "F": 2.8,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "K": -3.9,
    "L": 3.8,
    "M": 1.9,
    "N": -3.5,
    "P": -1.6,
    "Q": -3.5,
    "R": -4.5,
    "S": -0.8,
    "T": -0.7,
    "V": 4.2,
    "W": -0.9,
    "Y": -1.3,
}


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def net_charge(seq: str) -> float:
    counts = Counter(seq)
    return float(counts["K"] + counts["R"] + 0.1 * counts["H"] - counts["D"] - counts["E"])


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
    max_entropy = np.log(min(len(seq), len(AMINO_ACIDS)))
    return safe_divide(entropy, float(max_entropy))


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


def descriptors(seq: str) -> np.ndarray:
    length = len(seq)
    if length == 0:
        return np.zeros(11, dtype=np.float32)

    charge = net_charge(seq)
    gravy = float(np.mean([KYTE_DOOLITTLE[aa] for aa in seq]))
    hydrophobic = safe_divide(sum(aa in HYDROPHOBIC for aa in seq), length)
    aromatic = safe_divide(sum(aa in AROMATIC for aa in seq), length)
    basic = safe_divide(sum(aa in BASIC for aa in seq), length)
    acidic = safe_divide(sum(aa in ACIDIC for aa in seq), length)
    cysteine = safe_divide(seq.count("C"), length)
    proline = safe_divide(seq.count("P"), length)

    return np.array(
        [
            length / 60.0,
            charge / max(length, 1),
            charge / 10.0,
            hydrophobic,
            aromatic,
            basic,
            acidic,
            cysteine,
            proline,
            gravy / 5.0,
            max(max_run_fraction(seq), dominant_aa_fraction(seq)),
        ],
        dtype=np.float32,
    )


def kmer_vector(seq: str, k: int = 2) -> np.ndarray:
    if k not in (1, 2):
        raise ValueError("Only 1-mer and 2-mer features are supported.")

    features: list[float] = []
    aa_index = {aa: index for index, aa in enumerate(AMINO_ACIDS)}

    mono = np.zeros(len(AMINO_ACIDS), dtype=np.float32)
    for aa in seq:
        mono[aa_index[aa]] += 1.0
    mono /= max(len(seq), 1)
    features.extend(mono.tolist())

    if k == 2:
        di = np.zeros(len(AMINO_ACIDS) * len(AMINO_ACIDS), dtype=np.float32)
        for left, right in zip(seq, seq[1:]):
            di[aa_index[left] * len(AMINO_ACIDS) + aa_index[right]] += 1.0
        di /= max(len(seq) - 1, 1)
        features.extend(di.tolist())

    features.extend(descriptors(seq).tolist())
    return np.asarray(features, dtype=np.float32)


def feature_matrix(sequences: list[str], k: int = 2) -> np.ndarray:
    if not sequences:
        return np.empty((0, 20 + (400 if k == 2 else 0) + 11), dtype=np.float32)
    return np.stack([kmer_vector(seq, k=k) for seq in sequences]).astype(np.float32)


def physicochemical_score(seq: str, min_length: int, max_length: int) -> float:
    length = len(seq)
    charge = net_charge(seq)
    hydrophobic = safe_divide(sum(aa in HYDROPHOBIC for aa in seq), max(length, 1))
    repeat_fraction = max(max_run_fraction(seq), dominant_aa_fraction(seq))

    if length < min_length:
        length_score = max(0.0, length / max(min_length, 1))
    elif length > max_length:
        length_score = max(0.0, 1.0 - (length - max_length) / max(max_length, 1))
    else:
        length_score = 1.0

    if charge <= 0:
        charge_score = 0.15
    elif charge < 2:
        charge_score = 0.45 + 0.25 * charge
    elif charge <= 8:
        charge_score = 1.0
    else:
        charge_score = max(0.25, 1.0 - (charge - 8.0) / 10.0)

    if hydrophobic < 0.25:
        hydrophobic_score = hydrophobic / 0.25
    elif hydrophobic <= 0.65:
        hydrophobic_score = 1.0
    else:
        hydrophobic_score = max(0.2, 1.0 - (hydrophobic - 0.65) / 0.25)

    repeat_score = max(0.0, 1.0 - max(0.0, repeat_fraction - 0.28) / 0.35)
    complexity_score = 1.0 - low_complexity_penalty(seq)
    return float(
        np.mean([length_score, charge_score, hydrophobic_score, repeat_score, complexity_score])
    )


def toxicity_proxy(seq: str) -> float:
    length = len(seq)
    if length == 0:
        return 1.0
    hydrophobic = safe_divide(sum(aa in HYDROPHOBIC for aa in seq), length)
    charge_density = net_charge(seq) / length
    repeat_fraction = max(max_run_fraction(seq), dominant_aa_fraction(seq))
    complexity_risk = low_complexity_penalty(seq)

    hydrophobic_risk = max(0.0, hydrophobic - 0.55) / 0.35
    charge_risk = max(0.0, charge_density - 0.30) / 0.4
    repeat_risk = max(0.0, repeat_fraction - 0.35) / 0.4
    length_risk = max(0.0, length - 50) / 30.0
    joint_risk = min(
        max(0.0, hydrophobic - 0.45) / 0.35,
        max(0.0, charge_density - 0.20) / 0.35,
    )
    weighted_risk = (
        0.22 * hydrophobic_risk
        + 0.22 * charge_risk
        + 0.18 * repeat_risk
        + 0.25 * joint_risk
        + 0.08 * length_risk
        + 0.20 * complexity_risk
    )
    return float(np.clip(max(weighted_risk, 0.55 * complexity_risk), 0.0, 1.0))
