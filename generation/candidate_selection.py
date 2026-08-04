"""Select reliable and diverse candidates across Tchebycheff preferences."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import Mapping, Sequence

import numpy as np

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
    target_selected: int = 1000
    max_proposals: int = 20_000
    diversity_identity_threshold: float = 0.80
    seed: int = 2025

    def __post_init__(self) -> None:
        for name in (
            "proposal_batch_size",
            "guidance_batch_size",
            "target_selected",
            "max_proposals",
        ):
            _positive_integer(name, getattr(self, name))
        if self.max_proposals < self.target_selected:
            raise ValueError("max_proposals must be at least target_selected.")
        threshold = float(self.diversity_identity_threshold)
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "diversity_identity_threshold must be finite and in [0, 1]."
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
        return CandidateSelection(
            (),
            objectives,
            (),
            preferences,
            scores,
            {
                "pool_size": 0,
                "quality_count": 0,
                "selected_count": 0,
                "target_selected": generation_config.target_selected,
                "target_reached": False,
                "selected_by_preference": [0] * preference_count,
                "diversity_reference_count": len(
                    tuple(dict.fromkeys(diversity_reference_sequences))
                ),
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
    if np.any(feasible):
        feasible_records = tuple(
            record for index, record in enumerate(records) if feasible[index]
        )
        quality[feasible] = candidate_quality_mask(
            objectives[feasible],
            feasible_records,
            quality_config,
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
        ordered = candidates[np.argsort(scores[candidates], kind="mergesort")]
        ordered_by_preference.append(ordered)
        accepted = 0
        for index in ordered:
            if try_add(int(index)):
                accepted += 1
                if accepted >= quota:
                    break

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
    selected = np.asarray(selected_indices, dtype=np.int32)
    selected_preferences = preferences[selected]
    counts = [
        int(np.count_nonzero(selected_preferences == preference))
        for preference in range(preference_count)
    ]
    metrics = {
        "pool_size": len(sequences),
        "feasible_count": int(np.count_nonzero(feasible)),
        "quality_count": int(np.count_nonzero(quality)),
        "selected_count": len(selected_indices),
        "target_selected": generation_config.target_selected,
        "target_reached": len(selected_indices) >= generation_config.target_selected,
        "selected_by_preference": counts,
        "diversity_identity_threshold": (
            generation_config.diversity_identity_threshold
        ),
        "diversity_reference_count": len(reference_sequences),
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
    "select_candidates",
]
