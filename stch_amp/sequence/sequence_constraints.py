"""Conservative sequence constraints used by the discrete AMP search.

The MIC/HC50 models remain the property predictors. These checks only reject
syntactically invalid, pathologically repetitive, or physically extreme
sequences before model inference.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np


CANONICAL_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
HYDROPHOBIC_AMINO_ACIDS = frozenset("AILMFWYV")
POSITIVE_AMINO_ACIDS = frozenset("KR")
NEGATIVE_AMINO_ACIDS = frozenset("DE")


@dataclass(frozen=True)
class ConstraintConfig:
    """Configurable hard constraints for generated linear AMP sequences."""

    min_length: int = 1
    max_length: int = 40
    alphabet: str = CANONICAL_AMINO_ACIDS
    min_unique_residues: int = 6
    max_dominant_fraction: float = 0.40
    max_run_length: int = 3
    min_normalized_entropy: float = 0.55
    max_dipeptide_fraction: float = 0.35
    min_hydrophobic_fraction: float = 0.15
    max_hydrophobic_fraction: float = 0.75
    min_net_charge: float = -2.0
    max_net_charge: float = 8.0
    repair_rounds: int = 12
    max_rkw_fraction: float = 1.0
    max_trp_fraction: float = 1.0
    max_charge_density: float = 1.0

    def __post_init__(self) -> None:
        for name in ("max_rkw_fraction", "max_trp_fraction", "max_charge_density"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1].")
        if self.min_length <= 0 or self.max_length < self.min_length:
            raise ValueError("Constraint lengths must satisfy 0 < min_length <= max_length.")
        if not self.alphabet or len(set(self.alphabet)) != len(self.alphabet):
            raise ValueError("Constraint alphabet must contain unique residues.")
        if not set(self.alphabet).issubset(CANONICAL_AMINO_ACIDS):
            raise ValueError("Constraint alphabet must contain only canonical amino acids.")
        if self.min_unique_residues <= 0:
            raise ValueError("min_unique_residues must be positive.")
        if self.min_unique_residues > min(self.max_length, len(self.alphabet)):
            raise ValueError("min_unique_residues cannot be reached with this alphabet.")
        if not 0.0 <= self.max_dominant_fraction <= 1.0:
            raise ValueError("max_dominant_fraction must be in [0, 1].")
        if self.max_run_length <= 0:
            raise ValueError("max_run_length must be positive.")
        if not 0.0 <= self.min_normalized_entropy <= 1.0:
            raise ValueError("min_normalized_entropy must be in [0, 1].")
        if not 0.0 <= self.max_dipeptide_fraction <= 1.0:
            raise ValueError("max_dipeptide_fraction must be in [0, 1].")
        if not (
            0.0
            <= self.min_hydrophobic_fraction
            <= self.max_hydrophobic_fraction
            <= 1.0
        ):
            raise ValueError("Invalid hydrophobic-fraction bounds.")
        if self.max_net_charge < self.min_net_charge:
            raise ValueError("Invalid net-charge bounds.")
        if self.repair_rounds <= 0:
            raise ValueError("repair_rounds must be positive.")


@dataclass(frozen=True)
class SequenceConstraintEvaluation:
    """Detailed hard-constraint evaluation for one sequence."""

    sequence: str
    feasible: bool
    violation: float
    reasons: tuple[str, ...]
    metrics: dict[str, Any] = field(compare=False)


def _normalized_sequence(sequence: str) -> str:
    if not isinstance(sequence, str):
        raise TypeError(f"sequence must be a string, got {type(sequence).__name__}.")
    return sequence.strip().upper()


def _max_run_length(sequence: str) -> int:
    if not sequence:
        return 0
    longest = current = 1
    for left, right in zip(sequence, sequence[1:]):
        current = current + 1 if left == right else 1
        longest = max(longest, current)
    return longest


def _normalized_entropy(sequence: str, alphabet_size: int) -> float:
    if len(sequence) <= 1:
        return 0.0
    counts = np.asarray(list(Counter(sequence).values()), dtype=np.float64)
    probabilities = counts / counts.sum()
    entropy = -float(np.sum(probabilities * np.log(probabilities)))
    maximum = float(np.log(min(len(sequence), alphabet_size)))
    return entropy / maximum if maximum > 0.0 else 0.0


def _max_dipeptide_fraction(sequence: str) -> float:
    if len(sequence) < 2:
        return 0.0
    counts = Counter(sequence[index : index + 2] for index in range(len(sequence) - 1))
    return max(counts.values()) / (len(sequence) - 1)


def net_charge(sequence: str) -> float:
    """Estimate peptide charge as K + R + 0.1H - D - E."""

    counts = Counter(_normalized_sequence(sequence))
    return float(
        counts["K"]
        + counts["R"]
        + 0.1 * counts["H"]
        - counts["D"]
        - counts["E"]
    )


def evaluate_sequence(
    sequence: str, config: ConstraintConfig | None = None
) -> SequenceConstraintEvaluation:
    """Evaluate canonicality, length, complexity, repeats, and broad chemistry.

    ``violation`` is a non-negative normalized sum. It is zero exactly when
    all configured constraints pass.
    """

    config = config or ConstraintConfig()
    normalized = _normalized_sequence(sequence)
    alphabet = frozenset(config.alphabet)
    invalid = [residue for residue in normalized if residue not in alphabet]
    canonical = "".join(residue for residue in normalized if residue in alphabet)
    length = len(normalized)
    canonical_length = len(canonical)
    counts = Counter(canonical)

    unique_residues = len(counts)
    dominant_fraction = (
        max(counts.values()) / canonical_length if canonical_length else 1.0
    )
    max_run = _max_run_length(canonical)
    entropy = _normalized_entropy(canonical, len(config.alphabet))
    dipeptide_fraction = _max_dipeptide_fraction(canonical)
    hydrophobic_fraction = (
        sum(residue in HYDROPHOBIC_AMINO_ACIDS for residue in canonical)
        / canonical_length
        if canonical_length
        else 0.0
    )
    charge = net_charge(canonical)
    composition = composition_limits_metrics(canonical)

    reasons: list[str] = []
    components: list[float] = []
    for name, maximum in (
        ("rkw_fraction", config.max_rkw_fraction),
        ("trp_fraction", config.max_trp_fraction),
        ("charge_density", config.max_charge_density),
    ):
        if composition[name] > maximum + 1e-12:
            reasons.append(name + "_above_maximum")
            components.append(composition[name] - maximum)

    if invalid:
        reasons.append("non_canonical_residues:" + "".join(sorted(set(invalid))))
        components.append(len(invalid) / max(length, 1))
    if length < config.min_length:
        reasons.append("length_below_minimum")
        components.append((config.min_length - length) / config.min_length)
    if length > config.max_length:
        reasons.append("length_above_maximum")
        components.append((length - config.max_length) / config.max_length)
    required_unique_residues = min(
        config.min_unique_residues,
        canonical_length,
    )
    if unique_residues < required_unique_residues:
        reasons.append("too_few_unique_residues")
        components.append(
            (required_unique_residues - unique_residues)
            / max(required_unique_residues, 1)
        )
    if dominant_fraction > config.max_dominant_fraction:
        reasons.append("dominant_residue_fraction")
        components.append(
            (dominant_fraction - config.max_dominant_fraction)
            / max(1.0 - config.max_dominant_fraction, 1e-12)
        )
    if max_run > config.max_run_length:
        reasons.append("homopolymer_run")
        components.append((max_run - config.max_run_length) / max(length, 1))
    if entropy < config.min_normalized_entropy:
        reasons.append("low_composition_entropy")
        components.append(
            (config.min_normalized_entropy - entropy)
            / max(config.min_normalized_entropy, 1e-12)
        )
    if dipeptide_fraction > config.max_dipeptide_fraction:
        reasons.append("repeated_dipeptide")
        components.append(
            (dipeptide_fraction - config.max_dipeptide_fraction)
            / max(1.0 - config.max_dipeptide_fraction, 1e-12)
        )
    if hydrophobic_fraction < config.min_hydrophobic_fraction:
        reasons.append("hydrophobic_fraction_below_minimum")
        components.append(
            (config.min_hydrophobic_fraction - hydrophobic_fraction)
            / max(config.min_hydrophobic_fraction, 1e-12)
        )
    if hydrophobic_fraction > config.max_hydrophobic_fraction:
        reasons.append("hydrophobic_fraction_above_maximum")
        components.append(
            (hydrophobic_fraction - config.max_hydrophobic_fraction)
            / max(1.0 - config.max_hydrophobic_fraction, 1e-12)
        )
    if charge < config.min_net_charge:
        reasons.append("net_charge_below_minimum")
        components.append(
            (config.min_net_charge - charge) / max(abs(config.min_net_charge), 1.0)
        )
    if charge > config.max_net_charge:
        reasons.append("net_charge_above_maximum")
        components.append(
            (charge - config.max_net_charge) / max(abs(config.max_net_charge), 1.0)
        )

    violation = float(np.sum(components, dtype=np.float64))
    metrics: dict[str, Any] = {
        "length": length,
        "invalid_residue_count": len(invalid),
        "unique_residues": unique_residues,
        "dominant_fraction": float(dominant_fraction),
        "max_run_length": max_run,
        "normalized_entropy": float(entropy),
        "max_dipeptide_fraction": float(dipeptide_fraction),
        "hydrophobic_fraction": float(hydrophobic_fraction),
        "net_charge": float(charge),
        **composition,
    }
    return SequenceConstraintEvaluation(
        sequence=normalized,
        feasible=not reasons,
        violation=violation,
        reasons=tuple(reasons),
        metrics=metrics,
    )


def composition_limits_metrics(sequence: str) -> dict[str, float]:
    """Composition fractions; density is (K+R-D-E)/L, excluding histidine."""
    length = max(len(sequence), 1)
    return {
        "rkw_fraction": sum(sequence.count(aa) for aa in "RKW") / length,
        "trp_fraction": sequence.count("W") / length,
        "charge_density": (sum(sequence.count(aa) for aa in "KR")
                           - sum(sequence.count(aa) for aa in "DE")) / length,
    }


def _replacement_residue(
    sequence: list[str],
    index: int,
    alphabet: tuple[str, ...],
    rng: np.random.Generator,
    preferred: tuple[str, ...] | None = None,
) -> str:
    candidates = preferred or alphabet
    forbidden = {sequence[index]}
    if index > 0:
        forbidden.add(sequence[index - 1])
    if index + 1 < len(sequence):
        forbidden.add(sequence[index + 1])
    allowed = [residue for residue in candidates if residue not in forbidden]
    if not allowed:
        allowed = [residue for residue in alphabet if residue != sequence[index]]
    return str(rng.choice(allowed))


def repair_sequence(
    sequence: str,
    config: ConstraintConfig | None = None,
    rng: np.random.Generator | None = None,
) -> str:
    """Repair syntax, repeats, complexity, and extreme chemistry.

    Repair is stochastic but deterministic for a supplied NumPy generator.  A
    caller must still inspect :func:`evaluate_sequence`; an unusual input may
    remain infeasible when conservative repair cannot satisfy every rule.
    Length is never changed: out-of-domain sequences remain infeasible and
    must be rejected or resampled by the caller.
    """

    config = config or ConstraintConfig()
    rng = rng or np.random.default_rng()
    alphabet = tuple(config.alphabet)
    alphabet_set = frozenset(alphabet)
    residues = [
        residue
        for residue in _normalized_sequence(sequence)
        if residue in alphabet_set
    ]

    if not config.min_length <= len(residues) <= config.max_length:
        return "".join(residues)

    hydrophobic = tuple(
        residue for residue in alphabet if residue in HYDROPHOBIC_AMINO_ACIDS
    )
    polar = tuple(
        residue
        for residue in alphabet
        if residue not in HYDROPHOBIC_AMINO_ACIDS
        and residue not in POSITIVE_AMINO_ACIDS
        and residue not in NEGATIVE_AMINO_ACIDS
    )
    positive = tuple(residue for residue in alphabet if residue in "KR")

    for _ in range(config.repair_rounds):
        current = evaluate_sequence("".join(residues), config)
        if current.feasible:
            return current.sequence

        # Break homopolymers before composition adjustments.
        run = 1
        for index in range(1, len(residues)):
            run = run + 1 if residues[index] == residues[index - 1] else 1
            if run > config.max_run_length:
                residues[index] = _replacement_residue(
                    residues, index, alphabet, rng
                )
                run = 1

        counts = Counter(residues)
        required_unique_residues = min(
            config.min_unique_residues,
            len(residues),
        )
        while len(counts) < required_unique_residues:
            absent = [residue for residue in alphabet if residue not in counts]
            dominant = max(counts, key=counts.get)
            positions = [
                index for index, residue in enumerate(residues) if residue == dominant
            ]
            index = int(rng.choice(positions))
            residues[index] = str(rng.choice(absent))
            counts = Counter(residues)

        # Reduce excessive single-residue dominance and increase entropy.
        for _inner in range(len(residues)):
            counts = Counter(residues)
            dominant, count = counts.most_common(1)[0]
            dominant_fraction = count / len(residues)
            entropy = _normalized_entropy("".join(residues), len(alphabet))
            if (
                dominant_fraction <= config.max_dominant_fraction
                and entropy >= config.min_normalized_entropy
            ):
                break
            positions = [
                index for index, residue in enumerate(residues) if residue == dominant
            ]
            index = int(rng.choice(positions))
            least_used = tuple(
                residue
                for residue in alphabet
                if counts.get(residue, 0) == min(counts.get(aa, 0) for aa in alphabet)
            )
            residues[index] = _replacement_residue(
                residues, index, alphabet, rng, least_used
            )

        # Correct broad hydrophobicity only at the violated side.
        current = evaluate_sequence("".join(residues), config)
        hydro_fraction = float(current.metrics["hydrophobic_fraction"])
        if hydro_fraction < config.min_hydrophobic_fraction and hydrophobic:
            candidates = [
                index
                for index, residue in enumerate(residues)
                if residue not in HYDROPHOBIC_AMINO_ACIDS
            ]
            if candidates:
                index = int(rng.choice(candidates))
                residues[index] = _replacement_residue(
                    residues, index, alphabet, rng, hydrophobic
                )
        elif hydro_fraction > config.max_hydrophobic_fraction and polar:
            candidates = [
                index
                for index, residue in enumerate(residues)
                if residue in HYDROPHOBIC_AMINO_ACIDS
            ]
            if candidates:
                index = int(rng.choice(candidates))
                residues[index] = _replacement_residue(
                    residues, index, alphabet, rng, polar
                )

        # Correct only clearly extreme charge; MIC remains a model objective
        # rather than a hand-written positive-charge requirement.
        current = evaluate_sequence("".join(residues), config)
        charge = float(current.metrics["net_charge"])
        if charge > config.max_net_charge and polar:
            candidates = [
                index for index, residue in enumerate(residues) if residue in "KRH"
            ]
            if candidates:
                index = int(rng.choice(candidates))
                residues[index] = _replacement_residue(
                    residues, index, alphabet, rng, polar
                )
        elif charge < config.min_net_charge and positive:
            candidates = [
                index for index, residue in enumerate(residues) if residue in "DE"
            ] or list(range(len(residues)))
            index = int(rng.choice(candidates))
            residues[index] = _replacement_residue(
                residues, index, alphabet, rng, positive
            )

        # Break a dominant repeated dipeptide with one local substitution.
        current_sequence = "".join(residues)
        if _max_dipeptide_fraction(current_sequence) > config.max_dipeptide_fraction:
            pairs = Counter(
                current_sequence[index : index + 2]
                for index in range(len(current_sequence) - 1)
            )
            repeated = pairs.most_common(1)[0][0]
            positions = [
                index + 1
                for index in range(len(current_sequence) - 1)
                if current_sequence[index : index + 2] == repeated
            ]
            index = int(rng.choice(positions))
            residues[index] = _replacement_residue(residues, index, alphabet, rng)

    return "".join(residues)


def random_feasible_sequence(
    config: ConstraintConfig | None = None,
    rng: np.random.Generator | None = None,
    *,
    max_attempts: int = 1000,
) -> str:
    """Draw a uniformly composed sequence satisfying all basic constraints."""

    config = config or ConstraintConfig()
    rng = rng or np.random.default_rng()
    alphabet = np.asarray(tuple(config.alphabet))
    for _ in range(max_attempts):
        length = int(rng.integers(config.min_length, config.max_length + 1))
        sequence = "".join(rng.choice(alphabet, size=length).tolist())
        if evaluate_sequence(sequence, config).feasible:
            return sequence
    raise RuntimeError(
        f"Could not sample a feasible sequence in {max_attempts} attempts; "
        "review ConstraintConfig."
    )


__all__ = [
    "CANONICAL_AMINO_ACIDS",
    "ConstraintConfig",
    "SequenceConstraintEvaluation",
    "evaluate_sequence",
    "net_charge",
    "random_feasible_sequence",
    "repair_sequence",
]
