"""Dependency-free physicochemical descriptors for canonical peptides.

Average molecular mass includes one water molecule and assumes an unmodified
linear peptide. Charge and pI use one fixed Henderson-Hasselbalch pKa set.
Hydrophobicity uses the Eisenberg consensus scale; hydrophobic moment assumes
an alpha helix with a 100-degree residue angle.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass

from amp_iterative_gen.versions.baseline.amp_iterative_gen.sequence.sequence_constraints import CANONICAL_AMINO_ACIDS


_AVERAGE_RESIDUE_MASS = {
    "A": 71.0788,
    "C": 103.1388,
    "D": 115.0886,
    "E": 129.1155,
    "F": 147.1766,
    "G": 57.0519,
    "H": 137.1411,
    "I": 113.1594,
    "K": 128.1741,
    "L": 113.1594,
    "M": 131.1926,
    "N": 114.1038,
    "P": 97.1167,
    "Q": 128.1307,
    "R": 156.1875,
    "S": 87.0782,
    "T": 101.1051,
    "V": 99.1326,
    "W": 186.2132,
    "Y": 163.1760,
}
_WATER_MASS = 18.01528
_EISENBERG = {
    "A": 0.62,
    "C": 0.29,
    "D": -0.90,
    "E": -0.74,
    "F": 1.19,
    "G": 0.48,
    "H": -0.40,
    "I": 1.38,
    "K": -1.50,
    "L": 1.06,
    "M": 0.64,
    "N": -0.78,
    "P": 0.12,
    "Q": -0.85,
    "R": -2.53,
    "S": -0.18,
    "T": -0.05,
    "V": 1.08,
    "W": 0.81,
    "Y": 0.26,
}
_POSITIVE_PKA = {"N_term": 7.50, "H": 5.98, "K": 10.00, "R": 12.00}
_NEGATIVE_PKA = {"C_term": 3.55, "C": 9.00, "D": 4.05, "E": 4.45, "Y": 10.00}


@dataclass(frozen=True)
class PeptideProperties:
    """Physicochemical descriptors for one unmodified linear peptide."""

    length: int
    molecular_weight_da: float
    charge_ph7: float
    isoelectric_point: float
    hydrophobicity_eisenberg: float
    hydrophobic_moment_eisenberg: float

    def to_dict(self) -> dict[str, float | int]:
        """Return descriptors using stable output column names."""

        return asdict(self)


def _normalize_and_validate(sequence: str) -> str:
    if not isinstance(sequence, str):
        raise TypeError("sequence must be a string.")
    normalized = sequence.strip().upper()
    if not normalized:
        raise ValueError("sequence must not be empty.")
    invalid = sorted(set(normalized).difference(CANONICAL_AMINO_ACIDS))
    if invalid:
        raise ValueError(
            "sequence contains non-canonical residues: " + "".join(invalid)
        )
    return normalized


def peptide_charge(sequence: str, ph: float) -> float:
    """Estimate peptide net charge at one finite pH."""

    normalized = _normalize_and_validate(sequence)
    if not math.isfinite(ph):
        raise ValueError("ph must be finite.")
    counts = Counter(normalized)
    positive = 1.0 / (1.0 + 10.0 ** (ph - _POSITIVE_PKA["N_term"]))
    for residue in ("H", "K", "R"):
        positive += counts[residue] / (
            1.0 + 10.0 ** (ph - _POSITIVE_PKA[residue])
        )
    negative = 1.0 / (1.0 + 10.0 ** (_NEGATIVE_PKA["C_term"] - ph))
    for residue in ("C", "D", "E", "Y"):
        negative += counts[residue] / (
            1.0 + 10.0 ** (_NEGATIVE_PKA[residue] - ph)
        )
    return float(positive - negative)


def isoelectric_point(sequence: str) -> float:
    """Estimate pI by bisection of the same charge model used at pH 7."""

    normalized = _normalize_and_validate(sequence)
    low = 0.0
    high = 14.0
    for _ in range(80):
        midpoint = (low + high) / 2.0
        if peptide_charge(normalized, midpoint) > 0.0:
            low = midpoint
        else:
            high = midpoint
    return float((low + high) / 2.0)


def calculate_properties(sequence: str) -> PeptideProperties:
    """Calculate the standard comparison descriptors for one peptide."""

    normalized = _normalize_and_validate(sequence)
    length = len(normalized)
    molecular_weight = _WATER_MASS + sum(
        _AVERAGE_RESIDUE_MASS[residue] for residue in normalized
    )
    hydrophobicity = sum(_EISENBERG[residue] for residue in normalized) / length
    residue_angle = math.radians(100.0)
    cosine = sum(
        _EISENBERG[residue] * math.cos(index * residue_angle)
        for index, residue in enumerate(normalized)
    )
    sine = sum(
        _EISENBERG[residue] * math.sin(index * residue_angle)
        for index, residue in enumerate(normalized)
    )
    hydrophobic_moment = math.hypot(cosine, sine) / length
    return PeptideProperties(
        length=length,
        molecular_weight_da=float(molecular_weight),
        charge_ph7=peptide_charge(normalized, 7.0),
        isoelectric_point=isoelectric_point(normalized),
        hydrophobicity_eisenberg=float(hydrophobicity),
        hydrophobic_moment_eisenberg=float(hydrophobic_moment),
    )


__all__ = [
    "PeptideProperties",
    "calculate_properties",
    "isoelectric_point",
    "peptide_charge",
]
