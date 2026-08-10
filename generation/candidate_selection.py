"""Select reliable and diverse candidates across Tchebycheff preferences."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Integral
from typing import Mapping, Sequence

import numpy as np

from ..sequence.fasta_utils import AMINO_ACIDS
from ..vae.tchebycheff import TchebycheffConfig
from .candidate_quality import CandidateQualityConfig, candidate_quality_mask


def _positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    if int(value) < 1:
        raise ValueError(f"{name} must be positive.")


@dataclass(frozen=True)
class CandidateGenerationConfig:
    """Batch and selection limits for one outer VAE cycle."""

    proposal_batch_size: int = 2048
    guidance_batch_size: int = 128
    min_proposals_before_stop: int = 4096
    target_selected: int = 1000
    max_proposals: int = 20_000
    diversity_identity_threshold: float = 0.80
    composition_signature_size: int = 2
    composition_pool_factor: int = 4
    seed: int = 2025

    def __post_init__(self) -> None:
        for name in (
            "proposal_batch_size",
            "guidance_batch_size",
            "min_proposals_before_stop",
            "target_selected",
            "max_proposals",
        ):
            _positive_integer(name, getattr(self, name))
        if self.max_proposals < self.target_selected:
            raise ValueError("max_proposals must be at least target_selected.")
        if self.min_proposals_before_stop > self.max_proposals:
            raise ValueError(
                "min_proposals_before_stop cannot exceed max_proposals."
            )
        threshold = float(self.diversity_identity_threshold)
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "diversity_identity_threshold must be finite and in [0, 1]."
            )
        if (
            isinstance(self.composition_signature_size, bool)
            or not isinstance(self.composition_signature_size, Integral)
        ):
            raise TypeError("composition_signature_size must be an integer.")
        if not 0 <= self.composition_signature_size <= len(AMINO_ACIDS):
            raise ValueError(
                "composition_signature_size must be in [0, 20]."
            )
        _positive_integer(
            "composition_pool_factor",
            self.composition_pool_factor,
        )
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral):
            raise TypeError("seed must be an integer.")
        if int(self.seed) < 0:
            raise ValueError("seed must be non-negative.")


@dataclass(frozen=True)
class CandidateSelection:
    """Selected unique candidates and diagnostics for one outer cycle."""

    sequences: tuple[str, ...]
    objectives: np.ndarray
    records: tuple[dict[str, object], ...]
    preference_indices: np.ndarray
    scores: np.ndarray
    metrics: dict[str, object]

    def __post_init__(self) -> None:
        count = len(self.sequences)
        objectives = np.asarray(self.objectives, dtype=np.float64).copy()
        preferences = np.asarray(self.preference_indices, dtype=np.int32).copy()
        scores = np.asarray(self.scores, dtype=np.float64).copy()
        if objectives.shape != (count, 2):
            raise ValueError("objectives must have shape [N, 2].")
        if preferences.shape != (count,) or scores.shape != (count,):
            raise ValueError("preference_indices and scores must align with sequences.")
        if len(self.records) != count:
            raise ValueError("records must align with sequences.")
        if len(set(self.sequences)) != count:
            raise ValueError("selected sequences must be unique.")
        if not np.all(np.isfinite(objectives)) or not np.all(np.isfinite(scores)):
            raise ValueError("selected objective values and scores must be finite.")
        objectives.setflags(write=False)
        preferences.setflags(write=False)
        scores.setflags(write=False)
        object.__setattr__(self, "objectives", objectives)
        object.__setattr__(self, "preference_indices", preferences)
        object.__setattr__(self, "scores", scores)


class CandidatePool:
    """Keep the best occurrence of each decoded sequence."""

    def __init__(self) -> None:
        self._items: dict[
            str,
            tuple[np.ndarray, dict[str, object], int, float],
        ] = {}

    def __len__(self) -> int:
        return len(self._items)

    def add(
        self,
        sequences: Sequence[str],
        objectives: np.ndarray,
        records: Sequence[Mapping[str, object]],
        preference_indices: Sequence[int] | np.ndarray,
        tchebycheff: TchebycheffConfig,
    ) -> None:
        values = np.asarray(objectives, dtype=np.float64)
        preferences = np.asarray(preference_indices, dtype=np.int32)
        if values.shape != (len(sequences), 2):
            raise ValueError("objectives must have shape [N, 2].")
        if preferences.shape != (len(sequences),):
            raise ValueError("preference_indices must align with sequences.")
        if len(records) != len(sequences):
            raise ValueError("records must align with sequences.")
        vectors = np.asarray(tchebycheff.preference_vectors, dtype=np.float64)
        ideal = np.asarray(tchebycheff.ideal_point, dtype=np.float64)
        if np.any(preferences < 0) or np.any(preferences >= len(vectors)):
            raise ValueError("preference index is outside configured vectors.")
        scaled = vectors[preferences] * (values - ideal)
        temperature = float(tchebycheff.smooth_temperature)
        maxima = np.max(scaled / temperature, axis=1, keepdims=True)
        scores = temperature * (
            maxima[:, 0]
            + np.log(np.sum(np.exp(scaled / temperature - maxima), axis=1))
        )
        for sequence, objective, record, preference, score in zip(
            sequences,
            values,
            records,
            preferences,
            scores,
        ):
            normalized = str(sequence).strip().upper()
            if not normalized:
                continue
            if normalized not in self._items:
                annotated = dict(record)
                annotated["tchebycheff_preference_index"] = int(preference)
                annotated["tchebycheff_score"] = float(score)
                self._items[normalized] = (
                    np.asarray(objective, dtype=np.float64).copy(),
                    annotated,
                    int(preference),
                    float(score),
                )

    def arrays(
        self,
    ) -> tuple[
        tuple[str, ...],
        np.ndarray,
        tuple[dict[str, object], ...],
        np.ndarray,
        np.ndarray,
    ]:
        sequences = tuple(self._items)
        if not sequences:
            return (
                (),
                np.empty((0, 2), dtype=np.float64),
                (),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float64),
            )
        return (
            sequences,
            np.asarray(
                [self._items[sequence][0] for sequence in sequences],
                dtype=np.float64,
            ),
            tuple(self._items[sequence][1] for sequence in sequences),
            np.asarray(
                [self._items[sequence][2] for sequence in sequences],
                dtype=np.int32,
            ),
            np.asarray(
                [self._items[sequence][3] for sequence in sequences],
                dtype=np.float64,
            ),
        )


class CandidateArchive(CandidatePool):
    """Cross-cycle collection of selected unique candidates."""

    def add_selection(self, selection: CandidateSelection) -> None:
        if not selection.sequences:
            return
        for index, sequence in enumerate(selection.sequences):
            objective = selection.objectives[index]
            record = dict(selection.records[index])
            preference = int(selection.preference_indices[index])
            score = float(selection.scores[index])
            if sequence not in self._items:
                self._items[sequence] = (
                    np.asarray(objective, dtype=np.float64).copy(),
                    record,
                    preference,
                    score,
                )


def _edit_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, left_value in enumerate(left, start=1):
        current = [row]
        for column, right_value in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_value != right_value),
                )
            )
        previous = current
    return previous[-1]


def _identity(left: str, right: str) -> float:
    width = max(len(left), len(right), 1)
    return 1.0 - _edit_distance(left, right) / width


@dataclass
class _BKNode:
    sequence: str
    children: dict[int, "_BKNode"]

    def __init__(self, sequence: str) -> None:
        self.sequence = sequence
        self.children = {}


class _DiversityIndex:
    """Small BK-tree for edit-distance diversity queries."""

    def __init__(self, identity_threshold: float) -> None:
        self.identity_threshold = float(identity_threshold)
        self.root: _BKNode | None = None
        self.maximum_length = 0

    def add(self, sequence: str) -> None:
        self.maximum_length = max(self.maximum_length, len(sequence))
        if self.root is None:
            self.root = _BKNode(sequence)
            return
        node = self.root
        while True:
            distance = _edit_distance(sequence, node.sequence)
            child = node.children.get(distance)
            if child is None:
                node.children[distance] = _BKNode(sequence)
                return
            node = child

    def accepts(self, sequence: str) -> bool:
        if self.root is None:
            return True
        radius = int(
            math.ceil(
                (1.0 - self.identity_threshold)
                * max(len(sequence), self.maximum_length)
            )
        )
        pending = [self.root]
        while pending:
            node = pending.pop()
            distance = _edit_distance(sequence, node.sequence)
            if (
                distance <= radius
                and _identity(sequence, node.sequence) >= self.identity_threshold
            ):
                return False
            lower = distance - radius
            upper = distance + radius
            pending.extend(
                child
                for edge, child in node.children.items()
                if lower <= edge <= upper
            )
        return True


def _composition_signature(sequence: str, size: int) -> tuple[str, ...]:
    """Return the most abundant residue types with deterministic tie-breaking."""

    if size == 0:
        return ()
    counts = {residue: sequence.count(residue) for residue in AMINO_ACIDS}
    ranked = sorted(
        (residue for residue, count in counts.items() if count > 0),
        key=lambda residue: (-counts[residue], residue),
    )
    return tuple(ranked[:size])


def _composition_matrix(sequences: Sequence[str]) -> np.ndarray:
    """Return per-sequence residue fractions with shape ``[N, 20]``."""

    matrix = np.zeros((len(sequences), len(AMINO_ACIDS)), dtype=np.float64)
    residue_indices = {
        residue: index for index, residue in enumerate(AMINO_ACIDS)
    }
    for row, sequence in enumerate(sequences):
        if not sequence:
            raise ValueError("An empty sequence has no amino-acid composition.")
        for residue in sequence:
            try:
                column = residue_indices[residue]
            except KeyError as exc:
                raise ValueError(
                    f"Sequence contains non-standard residue {residue!r}."
                ) from exc
            matrix[row, column] += 1.0
        matrix[row] /= len(sequence)
    return matrix


def _minimum_composition_distances(
    candidates: np.ndarray,
    references: np.ndarray,
) -> np.ndarray:
    """Return minimum total-variation distance to reference compositions."""

    if not len(references):
        return np.full(len(candidates), np.inf, dtype=np.float64)
    minimum = np.full(len(candidates), np.inf, dtype=np.float64)
    block_size = 128
    for start in range(0, len(references), block_size):
        block = references[start : start + block_size]
        distances = 0.5 * np.sum(
            np.abs(candidates[:, None, :] - block[None, :, :]),
            axis=2,
        )
        minimum = np.minimum(minimum, np.min(distances, axis=1))
    return minimum


def _composition_diverse_order(
    ordered_indices: np.ndarray,
    sequences: Sequence[str],
    *,
    shortlist_size: int,
    reference_sequences: Sequence[str],
) -> np.ndarray:
    """Apply deterministic max-min selection to a high-quality shortlist."""

    ordered = np.asarray(ordered_indices, dtype=np.int32)
    if len(ordered) < 2:
        return ordered
    head_size = min(len(ordered), max(1, int(shortlist_size)))
    head = ordered[:head_size]
    tail = ordered[head_size:]
    head_sequences = [sequences[int(index)] for index in head]
    compositions = _composition_matrix(head_sequences)
    references = _composition_matrix(reference_sequences)
    minimum_distances = _minimum_composition_distances(
        compositions,
        references,
    )
    available = np.ones(head_size, dtype=bool)
    diverse_positions: list[int] = []
    while len(diverse_positions) < head_size:
        if not diverse_positions and not len(references):
            position = 0
        else:
            ranked_distances = minimum_distances.copy()
            ranked_distances[~available] = -np.inf
            position = int(np.argmax(ranked_distances))
        diverse_positions.append(position)
        available[position] = False
        distances = 0.5 * np.sum(
            np.abs(compositions - compositions[position]),
            axis=1,
        )
        minimum_distances = np.minimum(minimum_distances, distances)
    diverse_head = head[np.asarray(diverse_positions, dtype=np.int32)]
    return np.concatenate(
        [diverse_head, tail]
    )


def _identity_filtered_shortlist(
    ordered_indices: np.ndarray,
    sequences: Sequence[str],
    *,
    identity_threshold: float,
    shortlist_size: int,
    reference_sequences: Sequence[str],
) -> np.ndarray:
    """Build a high-quality shortlist without near-duplicate representatives."""

    diversity = _DiversityIndex(identity_threshold)
    for sequence in reference_sequences:
        diversity.add(sequence)
    ordered = np.asarray(ordered_indices, dtype=np.int32)
    kept: list[int] = []
    stop = 0
    for stop, index in enumerate(ordered, start=1):
        value = int(index)
        sequence = sequences[value]
        if not diversity.accepts(sequence):
            continue
        kept.append(value)
        diversity.add(sequence)
        if len(kept) >= shortlist_size:
            break
    return np.concatenate(
        [
            np.asarray(kept, dtype=np.int32),
            ordered[stop:],
        ]
    )


def sequence_composition_metrics(
    sequences: Sequence[str],
) -> dict[str, object]:
    """Summarize aggregate amino-acid usage for a sequence collection."""

    if not sequences:
        return {
            "amino_acid_fractions": {
                residue: 0.0 for residue in AMINO_ACIDS
            },
            "top_six_residues": [],
            "top_six_residue_fraction": 0.0,
            "normalized_amino_acid_entropy": 0.0,
            "effective_amino_acid_count": 0.0,
        }
    compositions = _composition_matrix(sequences)
    lengths = np.asarray([len(sequence) for sequence in sequences])
    weighted = np.average(compositions, axis=0, weights=lengths)
    nonzero = weighted[weighted > 0.0]
    entropy = -float(np.sum(nonzero * np.log(nonzero)))
    ranked = sorted(
        (
            index
            for index in range(len(AMINO_ACIDS))
            if weighted[index] > 0.0
        ),
        key=lambda index: (-weighted[index], AMINO_ACIDS[index]),
    )
    top_six = ranked[:6]
    return {
        "amino_acid_fractions": {
            residue: float(weighted[index])
            for index, residue in enumerate(AMINO_ACIDS)
        },
        "top_six_residues": [AMINO_ACIDS[index] for index in top_six],
        "top_six_residue_fraction": float(np.sum(weighted[top_six])),
        "normalized_amino_acid_entropy": (
            entropy / math.log(len(AMINO_ACIDS))
        ),
        "effective_amino_acid_count": math.exp(entropy),
    }


def select_candidates(
    pool: CandidatePool,
    *,
    quality_config: CandidateQualityConfig,
    generation_config: CandidateGenerationConfig,
    preference_count: int,
    diversity_reference_sequences: Sequence[str] = (),
) -> CandidateSelection:
    """Select quality candidates evenly across configured preference vectors."""

    _positive_integer("preference_count", preference_count)
    sequences, objectives, records, preferences, scores = pool.arrays()
    if not sequences:
        composition_metrics = sequence_composition_metrics(())
        return CandidateSelection(
            (),
            objectives,
            (),
            preferences,
            scores,
            {
                "pool_size": 0,
                "quality_count": 0,
                "strict_quality_count": 0,
                "selected_count": 0,
                "target_selected": generation_config.target_selected,
                "target_reached": False,
                "selected_by_preference": [0] * preference_count,
                "selected_strict_quality_count": 0,
                "composition_signature_size": (
                    generation_config.composition_signature_size
                ),
                "composition_pool_factor": (
                    generation_config.composition_pool_factor
                ),
                "eligible_composition_signature_count": 0,
                "selected_composition_signature_count": 0,
                "selected_composition_signature_fraction": 0.0,
                "diversity_reference_count": len(
                    tuple(dict.fromkeys(diversity_reference_sequences))
                ),
                "composition_reference_signature_count": 0,
                **{
                    f"selected_{name}": value
                    for name, value in composition_metrics.items()
                },
            },
        )
    feasible = np.asarray(
        [
            bool(
                record.get(
                    "basic_feasible",
                    float(record.get("constraint_violation", 1.0)) <= 1e-12,
                )
            )
            for record in records
        ],
        dtype=bool,
    )
    quality = np.zeros(len(sequences), dtype=bool)
    strict_quality = np.zeros(len(sequences), dtype=bool)
    if np.any(feasible):
        feasible_records = tuple(
            record for index, record in enumerate(records) if feasible[index]
        )
        quality[feasible] = candidate_quality_mask(
            objectives[feasible],
            feasible_records,
            quality_config,
        )
        strict_quality[feasible] = candidate_quality_mask(
            objectives[feasible],
            feasible_records,
            replace(
                quality_config,
                near_log10_mic_margin=0.0,
                near_log10_hc50_margin=0.0,
            ),
        )
    eligible = np.flatnonzero(quality)
    quota = math.ceil(generation_config.target_selected / preference_count)
    selected_indices: list[int] = []
    selected_sequences: list[str] = []
    selected_set: set[int] = set()
    diversity = _DiversityIndex(
        generation_config.diversity_identity_threshold
    )
    reference_sequences = tuple(
        dict.fromkeys(
            str(sequence).strip().upper()
            for sequence in diversity_reference_sequences
            if str(sequence).strip()
        )
    )
    for sequence in reference_sequences:
        diversity.add(sequence)

    def try_add(index: int) -> bool:
        if index in selected_set:
            return False
        sequence = sequences[index]
        if not diversity.accepts(sequence):
            return False
        selected_indices.append(index)
        selected_sequences.append(sequence)
        selected_set.add(index)
        diversity.add(sequence)
        return True

    ordered_by_preference: list[np.ndarray] = []
    for preference in range(preference_count):
        candidates = eligible[preferences[eligible] == preference]
        ordered_tiers: list[np.ndarray] = []
        accepted = 0
        for tier_mask in (strict_quality, ~strict_quality):
            tier = candidates[tier_mask[candidates]]
            tier = tier[np.argsort(scores[tier], kind="mergesort")]
            shortlist_size = (
                quota * generation_config.composition_pool_factor
            )
            tier = _identity_filtered_shortlist(
                tier,
                sequences,
                identity_threshold=(
                    generation_config.diversity_identity_threshold
                ),
                shortlist_size=shortlist_size,
                reference_sequences=(
                    *reference_sequences,
                    *selected_sequences,
                ),
            )
            ordered = _composition_diverse_order(
                tier,
                sequences,
                shortlist_size=shortlist_size,
                reference_sequences=(
                    *reference_sequences,
                    *selected_sequences,
                ),
            )
            ordered_tiers.append(ordered)
            if accepted >= quota:
                continue
            for index in ordered:
                if try_add(int(index)):
                    accepted += 1
                    if accepted >= quota:
                        break
        ordered_by_preference.append(np.concatenate(ordered_tiers))

    if len(selected_indices) < generation_config.target_selected:
        cursors = [0] * preference_count
        while len(selected_indices) < generation_config.target_selected:
            progressed = False
            for preference, ordered in enumerate(ordered_by_preference):
                while cursors[preference] < len(ordered):
                    index = int(ordered[cursors[preference]])
                    cursors[preference] += 1
                    if try_add(index):
                        progressed = True
                        break
                if len(selected_indices) >= generation_config.target_selected:
                    break
            if not progressed:
                break

    selected_indices = selected_indices[: generation_config.target_selected]
    selected_sequences = selected_sequences[: generation_config.target_selected]
    selected = np.asarray(selected_indices, dtype=np.int32)
    selected_preferences = preferences[selected]
    counts = [
        int(np.count_nonzero(selected_preferences == preference))
        for preference in range(preference_count)
    ]
    signature_size = generation_config.composition_signature_size
    if signature_size == 0:
        eligible_signatures: set[tuple[str, ...]] = set()
        selected_signatures: set[tuple[str, ...]] = set()
        reference_signatures: set[tuple[str, ...]] = set()
    else:
        eligible_signatures = {
            _composition_signature(sequences[int(index)], signature_size)
            for index in eligible
        }
        selected_signatures = {
            _composition_signature(sequence, signature_size)
            for sequence in selected_sequences
        }
        reference_signatures = {
            _composition_signature(sequence, signature_size)
            for sequence in reference_sequences
        }
    composition_metrics = sequence_composition_metrics(selected_sequences)
    metrics = {
        "pool_size": len(sequences),
        "feasible_count": int(np.count_nonzero(feasible)),
        "quality_count": int(np.count_nonzero(quality)),
        "strict_quality_count": int(np.count_nonzero(strict_quality)),
        "selected_count": len(selected_indices),
        "target_selected": generation_config.target_selected,
        "target_reached": len(selected_indices) >= generation_config.target_selected,
        "selected_by_preference": counts,
        "selected_strict_quality_count": int(
            np.count_nonzero(strict_quality[selected])
        ),
        "composition_signature_size": signature_size,
        "composition_pool_factor": generation_config.composition_pool_factor,
        "eligible_composition_signature_count": len(eligible_signatures),
        "selected_composition_signature_count": len(selected_signatures),
        "selected_composition_signature_fraction": (
            len(selected_signatures) / max(len(selected_indices), 1)
        ),
        "diversity_identity_threshold": (
            generation_config.diversity_identity_threshold
        ),
        "diversity_reference_count": len(reference_sequences),
        "composition_reference_signature_count": len(reference_signatures),
        **{
            f"selected_{name}": value
            for name, value in composition_metrics.items()
        },
    }
    return CandidateSelection(
        tuple(sequences[index] for index in selected_indices),
        objectives[selected],
        tuple(records[index] for index in selected_indices),
        selected_preferences,
        scores[selected],
        metrics,
    )


__all__ = [
    "CandidateArchive",
    "CandidateGenerationConfig",
    "CandidatePool",
    "CandidateSelection",
    "sequence_composition_metrics",
    "select_candidates",
]
