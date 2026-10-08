"""Select reliable and diverse candidates across Tchebycheff preferences."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Integral
from time import perf_counter
from typing import Mapping, Sequence

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.cluster.vq import kmeans2, vq
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from ..sequence.fasta_utils import AMINO_ACIDS
from ..sequence.sequence_constraints import (
    HYDROPHOBIC_AMINO_ACIDS,
    ConstraintConfig,
    evaluate_sequence,
    net_charge,
    composition_limits_metrics,
)
from ..vae.tchebycheff import TchebycheffConfig
from .candidate_quality import (
    CandidateQualityConfig,
    candidate_quality_mask,
    mic_uncertainty_quality_mask,
    ood_quality_mask,
)


COMPOSITION_CLUSTER_FEATURE_NAMES = (
    *tuple(AMINO_ACIDS),
    "normalized_length",
    "normalized_net_charge",
    "hydrophobic_fraction",
)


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
    high_performance_feedback_count: int = 0
    historical_feedback_count: int = 0
    species_resolved_high_performance: bool = False
    min_feasible_before_selection: int = 1
    feedback_selection_interval_batches: int = 1
    max_proposals: int = 20_000
    diversity_identity_threshold: float = 0.80
    composition_signature_size: int = 2
    composition_pool_factor: int = 4
    composition_cluster_count: int = 0
    composition_reference_path: str | None = None
    seed: int = 2025
    feedback_composition_limits: bool = False
    recent_feedback_cycles: int = 3
    feedback_max_rkw_fraction: float = 0.30
    feedback_max_trp_fraction: float = 0.05
    feedback_max_median_charge_density: float = 0.22
    feedback_rkw_tail_threshold: float = 0.45
    feedback_trp_tail_threshold: float = 0.10
    feedback_max_tail_fraction: float = 0.10
    feedback_solver_time_limit: float = 30.0
    prefer_short_sequences: bool = False
    preferred_max_length: int = 35
    decoder_rng_mode: str = "shared"

    def __post_init__(self) -> None:
        _positive_integer("recent_feedback_cycles", self.recent_feedback_cycles)
        for name in (
            "feedback_max_rkw_fraction", "feedback_max_trp_fraction",
            "feedback_max_median_charge_density", "feedback_rkw_tail_threshold",
            "feedback_trp_tail_threshold", "feedback_max_tail_fraction",
        ):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1].")
        if not math.isfinite(self.feedback_solver_time_limit) or self.feedback_solver_time_limit <= 0:
            raise ValueError("feedback_solver_time_limit must be positive and finite.")
        if not isinstance(self.prefer_short_sequences, bool):
            raise TypeError("prefer_short_sequences must be boolean.")
        if self.decoder_rng_mode not in {"shared", "per_row"}:
            raise ValueError("decoder_rng_mode must be shared or per_row.")
        _positive_integer("preferred_max_length", self.preferred_max_length)
        for name in (
            "proposal_batch_size",
            "guidance_batch_size",
            "target_selected",
            "min_feasible_before_selection",
            "feedback_selection_interval_batches",
            "max_proposals",
        ):
            _positive_integer(name, getattr(self, name))
        if (
            isinstance(self.high_performance_feedback_count, bool)
            or not isinstance(self.high_performance_feedback_count, Integral)
            or not 0 <= self.high_performance_feedback_count <= self.target_selected
        ):
            raise ValueError(
                "high_performance_feedback_count must be in [0, target_selected]."
            )
        if not isinstance(self.species_resolved_high_performance, bool):
            raise TypeError("species_resolved_high_performance must be boolean.")
        if (
            isinstance(self.historical_feedback_count, bool)
            or not isinstance(self.historical_feedback_count, Integral)
            or not 0 <= self.historical_feedback_count < self.target_selected
        ):
            raise ValueError("historical_feedback_count must be in [0, target_selected).")
        if self.historical_feedback_count and (
            not self.species_resolved_high_performance
            or self.high_performance_feedback_count > self.target_selected - self.historical_feedback_count
        ):
            raise ValueError("Historical feedback requires species quotas fitting the current share.")
        if self.species_resolved_high_performance and (
            not self.feedback_composition_limits
            or self.high_performance_feedback_count < 1
        ):
            raise ValueError(
                "Species-resolved high-performance quotas require constrained "
                "feedback and a positive high-performance target."
            )
        if (
            isinstance(self.min_proposals_before_stop, bool)
            or not isinstance(self.min_proposals_before_stop, Integral)
            or self.min_proposals_before_stop < 0
        ):
            raise ValueError("min_proposals_before_stop must be a non-negative integer.")
        if self.min_feasible_before_selection > self.max_proposals:
            raise ValueError("min_feasible_before_selection exceeds max_proposals.")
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
        if (
            isinstance(self.composition_cluster_count, bool)
            or not isinstance(self.composition_cluster_count, Integral)
        ):
            raise TypeError("composition_cluster_count must be an integer.")
        if int(self.composition_cluster_count) < 0:
            raise ValueError(
                "composition_cluster_count must be non-negative."
            )
        if self.composition_reference_path is not None and (
            not isinstance(self.composition_reference_path, str)
            or not self.composition_reference_path.strip()
        ):
            raise ValueError(
                "composition_reference_path must be a non-empty string "
                "when provided."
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
        ranking_values = values.copy()
        corrected = np.zeros(len(sequences), dtype=bool)
        for index, record in enumerate(records):
            has_mic = "rank_corrected_F1" in record
            has_hc50 = "rank_corrected_F2" in record
            if has_mic != has_hc50:
                raise ValueError("Corrected ranking requires both objectives.")
            if has_mic:
                ranking_values[index] = (
                    float(record["rank_corrected_F1"]),
                    float(record["rank_corrected_F2"]),
                )
                corrected[index] = True
        if not np.all(np.isfinite(ranking_values)):
            raise ValueError("Corrected ranking objectives must be finite.")
        scaled = vectors[preferences] * (ranking_values - ideal)
        temperature = float(tchebycheff.smooth_temperature)
        maxima = np.max(scaled / temperature, axis=1, keepdims=True)
        scores = temperature * (
            maxima[:, 0]
            + np.log(np.sum(np.exp(scaled / temperature - maxima), axis=1))
        )
        raw_scaled = vectors[preferences] * (values - ideal)
        raw_maxima = np.max(raw_scaled / temperature, axis=1, keepdims=True)
        raw_scores = temperature * (
            raw_maxima[:, 0]
            + np.log(np.sum(np.exp(raw_scaled / temperature - raw_maxima), axis=1))
        )
        for index, (sequence, objective, record, preference, score) in enumerate(zip(
            sequences,
            values,
            records,
            preferences,
            scores,
        )):
            normalized = str(sequence).strip().upper()
            if not normalized:
                continue
            if normalized not in self._items:
                annotated = dict(record)
                if corrected[index]:
                    annotated["internal_tchebycheff_score"] = float(raw_scores[index])
                    annotated["tchebycheff_score_source"] = "rank_corrected"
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

    def length_subset(
        self,
        minimum_length: int,
        maximum_length: int,
    ) -> "CandidatePool":
        """Return an independent pool restricted to one sequence-length band."""

        _positive_integer("minimum_length", minimum_length)
        _positive_integer("maximum_length", maximum_length)
        if maximum_length < minimum_length:
            raise ValueError("maximum_length must be at least minimum_length.")
        subset = CandidatePool()
        subset._items = {
            sequence: item
            for sequence, item in self._items.items()
            if minimum_length <= len(sequence) <= maximum_length
        }
        return subset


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
    # BK-tree traversal requires the exact metric, not a cutoff approximation.
    return Levenshtein.distance(left, right)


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
                and 1.0 - distance / max(len(sequence), len(node.sequence), 1)
                >= self.identity_threshold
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


def _composition_feature_matrix(
    sequences: Sequence[str],
    constraints: ConstraintConfig,
) -> np.ndarray:
    """Return fixed composition and physicochemical clustering features."""

    compositions = _composition_matrix(sequences)
    length_span = constraints.max_length - constraints.min_length
    charge_span = constraints.max_net_charge - constraints.min_net_charge
    if length_span <= 0:
        raise ValueError("Composition clustering requires a length range.")
    if charge_span <= 0.0:
        raise ValueError("Composition clustering requires a charge range.")
    lengths = np.asarray(
        [len(sequence) for sequence in sequences],
        dtype=np.float64,
    )
    charges = np.asarray(
        [net_charge(sequence) for sequence in sequences],
        dtype=np.float64,
    )
    hydrophobic = np.asarray(
        [
            sum(
                residue in HYDROPHOBIC_AMINO_ACIDS
                for residue in sequence
            )
            / len(sequence)
            for sequence in sequences
        ],
        dtype=np.float64,
    )
    normalized_lengths = (
        lengths - constraints.min_length
    ) / length_span
    normalized_charges = (
        charges - constraints.min_net_charge
    ) / charge_span
    return np.column_stack(
        [
            compositions,
            normalized_lengths,
            normalized_charges,
            hydrophobic,
        ]
    )


def _basic_feasible_mask(
    records: Sequence[Mapping[str, object]],
) -> np.ndarray:
    """Return the basic sequence-constraint mask used before property gates."""

    return np.asarray(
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


def _candidate_quality_masks(
    objectives: np.ndarray,
    records: Sequence[Mapping[str, object]],
    quality_config: CandidateQualityConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return basic-feasible, near-quality, and strict-quality masks."""

    feasible = _basic_feasible_mask(records)
    quality = np.zeros(len(records), dtype=bool)
    strict_quality = np.zeros(len(records), dtype=bool)
    if not np.any(feasible):
        return feasible, quality, strict_quality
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
    return feasible, quality, strict_quality


def fit_composition_cluster_reference(
    sequences: Sequence[str],
    *,
    cluster_count: int,
    constraints: ConstraintConfig,
    seed: int,
) -> np.ndarray:
    """Fit deterministic composition centroids from reference AMP sequences."""

    if isinstance(cluster_count, bool) or not isinstance(
        cluster_count,
        Integral,
    ):
        raise TypeError("cluster_count must be an integer.")
    if cluster_count < 0:
        raise ValueError("cluster_count must be non-negative.")
    if cluster_count == 0:
        return np.empty(
            (0, len(COMPOSITION_CLUSTER_FEATURE_NAMES)),
            dtype=np.float64,
        )
    reference_sequences = list(
        dict.fromkeys(str(sequence).strip().upper() for sequence in sequences)
    )
    if not reference_sequences:
        raise ValueError(
            "Cannot fit composition clusters without a reference sequence."
        )
    alphabet = frozenset(AMINO_ACIDS)
    if any(
        not sequence or not set(sequence).issubset(alphabet)
        for sequence in reference_sequences
    ):
        raise ValueError(
            "Composition cluster references must contain only non-empty "
            "canonical sequences."
        )
    features = _composition_feature_matrix(reference_sequences, constraints)
    unique_count = len(np.unique(features, axis=0))
    effective_count = min(int(cluster_count), len(features), unique_count)
    if effective_count == 1:
        return np.mean(features, axis=0, keepdims=True)
    centroids, _ = kmeans2(
        features,
        effective_count,
        iter=20,
        minit="++",
        missing="raise",
        seed=int(seed),
    )
    result = np.asarray(centroids, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise RuntimeError("Composition cluster fitting produced non-finite centroids.")
    return result


def _validated_composition_cluster_reference(
    centroids: np.ndarray | None,
    *,
    maximum_cluster_count: int,
) -> np.ndarray:
    """Validate optional fixed centroids and return a read-only copy."""

    feature_count = len(COMPOSITION_CLUSTER_FEATURE_NAMES)
    if centroids is None:
        return np.empty((0, feature_count), dtype=np.float64)
    values = np.asarray(centroids, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != feature_count:
        raise ValueError(
            "Composition cluster centroids must have shape "
            f"[N, {feature_count}]."
        )
    if len(values) > maximum_cluster_count:
        raise ValueError(
            "Composition cluster reference exceeds the configured cluster count."
        )
    if len(values) and maximum_cluster_count == 0:
        raise ValueError(
            "Composition cluster centroids require a positive configured count."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("Composition cluster centroids must be finite.")
    result = values.copy()
    result.setflags(write=False)
    return result


def _composition_cluster_labels(
    sequences: Sequence[str],
    eligible_indices: np.ndarray,
    *,
    centroids: np.ndarray,
    constraints: ConstraintConfig,
) -> np.ndarray:
    """Assign eligible candidates to fixed reference centroids."""

    labels = np.full(len(sequences), -1, dtype=np.int32)
    eligible = np.asarray(eligible_indices, dtype=np.int32)
    if not len(centroids) or not len(eligible):
        return labels
    eligible_sequences = [sequences[int(index)] for index in eligible]
    features = _composition_feature_matrix(
        eligible_sequences,
        constraints,
    )
    eligible_labels, _ = vq(features, centroids)
    labels[eligible] = np.asarray(eligible_labels, dtype=np.int32)
    return labels


def _cluster_round_robin_order(
    ordered_indices: np.ndarray,
    cluster_labels: np.ndarray,
    *,
    shortlist_size: int,
) -> np.ndarray:
    """Interleave clusters while preserving score order within each cluster."""

    ordered = np.asarray(ordered_indices, dtype=np.int32)
    if len(ordered) < 2:
        return ordered
    head_size = min(len(ordered), max(1, int(shortlist_size)))
    head = ordered[:head_size]
    tail = ordered[head_size:]
    cluster_order = tuple(
        dict.fromkeys(int(cluster_labels[int(index)]) for index in head)
    )
    if cluster_order == (-1,):
        return ordered
    buckets = {
        cluster: [
            int(index)
            for index in head
            if int(cluster_labels[int(index)]) == cluster
        ]
        for cluster in cluster_order
    }
    cursors = {cluster: 0 for cluster in cluster_order}
    interleaved: list[int] = []
    while len(interleaved) < len(head):
        progressed = False
        for cluster in cluster_order:
            cursor = cursors[cluster]
            bucket = buckets[cluster]
            if cursor >= len(bucket):
                continue
            interleaved.append(bucket[cursor])
            cursors[cluster] = cursor + 1
            progressed = True
        if not progressed:
            raise RuntimeError("Unable to interleave composition clusters.")
    return np.concatenate(
        [
            np.asarray(interleaved, dtype=np.int32),
            tail,
        ]
    )


def _quality_diversity_cluster_order(
    candidate_indices: np.ndarray,
    cluster_labels: np.ndarray,
    strict_quality: np.ndarray,
    scores: np.ndarray,
) -> np.ndarray:
    """Interleave fixed clusters, ranking strict candidates within each one."""

    candidates = np.asarray(candidate_indices, dtype=np.int32)
    if len(candidates) < 2:
        return candidates
    cluster_order = sorted(
        set(int(cluster_labels[int(index)]) for index in candidates)
    )
    buckets: dict[int, np.ndarray] = {}
    for cluster in cluster_order:
        bucket = candidates[cluster_labels[candidates] == cluster]
        bucket = bucket[np.argsort(scores[bucket], kind="mergesort")]
        buckets[cluster] = np.concatenate(
            [
                bucket[strict_quality[bucket]],
                bucket[~strict_quality[bucket]],
            ]
        )
    cursors = {cluster: 0 for cluster in cluster_order}
    interleaved: list[int] = []
    while len(interleaved) < len(candidates):
        progressed = False
        for cluster in cluster_order:
            cursor = cursors[cluster]
            bucket = buckets[cluster]
            if cursor >= len(bucket):
                continue
            interleaved.append(int(bucket[cursor]))
            cursors[cluster] = cursor + 1
            progressed = True
        if not progressed:
            raise RuntimeError("Unable to interleave feedback composition clusters.")
    return np.asarray(interleaved, dtype=np.int32)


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
    constraint_config: ConstraintConfig | None = None,
    composition_cluster_centroids: np.ndarray | None = None,
    cluster_coverage_across_quality_tiers: bool = False,
    feedback_ranking: bool = False,
    cluster_cap_fraction: float = 1.0,
) -> CandidateSelection:
    """Select across preferences; feedback uses hard rules and STCH order.

    Final selection retains property gates and composition coverage. Feedback
    applies the cluster cap while selecting, so skipped entries can be replaced.
    """

    _positive_integer("preference_count", preference_count)
    cluster_centroids = _validated_composition_cluster_reference(
        composition_cluster_centroids,
        maximum_cluster_count=generation_config.composition_cluster_count,
    )
    cluster_reference_active = bool(len(cluster_centroids))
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
                "composition_cluster_count": (
                    generation_config.composition_cluster_count
                ),
                "composition_cluster_reference_active": (
                    cluster_reference_active
                ),
                "composition_reference_cluster_count": len(
                    cluster_centroids
                ),
                "eligible_cluster_count": 0,
                "eligible_cluster_counts": [],
                "eligible_largest_cluster_fraction": 0.0,
                "selected_cluster_counts": [],
                "selected_largest_cluster_fraction": 0.0,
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
    feasible, quality, strict_quality = _candidate_quality_masks(
        objectives,
        records,
        quality_config,
    )
    if feedback_ranking:
        feasible &= np.asarray([
            evaluate_sequence(sequence, constraint_config).feasible
            for sequence in sequences
        ], dtype=bool)
        quality = feasible.copy()
    eligible = np.flatnonzero(quality)
    cluster_labels = _composition_cluster_labels(
        sequences,
        eligible,
        centroids=cluster_centroids,
        constraints=constraint_config or ConstraintConfig(),
    )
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

    cluster_counts = [0] * len(cluster_centroids)
    cluster_cap = math.ceil(generation_config.target_selected * cluster_cap_fraction)

    def try_add(index: int) -> bool:
        if index in selected_set:
            return False
        cluster = int(cluster_labels[index])
        if feedback_ranking and cluster >= 0 and cluster_counts[cluster] >= cluster_cap:
            return False
        sequence = sequences[index]
        if not diversity.accepts(sequence):
            return False
        selected_indices.append(index)
        selected_sequences.append(sequence)
        selected_set.add(index)
        diversity.add(sequence)
        if cluster >= 0:
            cluster_counts[cluster] += 1
        return True

    ordered_by_preference: list[np.ndarray] = []
    for preference in range(preference_count):
        candidates = eligible[preferences[eligible] == preference]
        if feedback_ranking:
            ordered = candidates[np.argsort(scores[candidates], kind="stable")]
            accepted = 0
            for index in ordered:
                if try_add(int(index)):
                    accepted += 1
                    if accepted >= quota:
                        break
            ordered_by_preference.append(ordered)
            continue
        if cluster_reference_active and cluster_coverage_across_quality_tiers:
            ordered = _quality_diversity_cluster_order(
                candidates,
                cluster_labels,
                strict_quality,
                scores,
            )
            accepted = 0
            for index in ordered:
                if try_add(int(index)):
                    accepted += 1
                    if accepted >= quota:
                        break
            ordered_by_preference.append(ordered)
            continue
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
            if cluster_reference_active:
                ordered = _cluster_round_robin_order(
                    tier,
                    cluster_labels,
                    shortlist_size=shortlist_size,
                )
            else:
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
    reference_clusters = list(range(len(cluster_centroids)))
    eligible_cluster_counts = [
        int(np.count_nonzero(cluster_labels[eligible] == cluster))
        for cluster in reference_clusters
    ]
    eligible_clusters = [
        cluster
        for cluster, count in zip(
            reference_clusters,
            eligible_cluster_counts,
        )
        if count > 0
    ]
    selected_cluster_counts = [
        int(np.count_nonzero(cluster_labels[selected] == cluster))
        for cluster in reference_clusters
    ]
    eligible_largest_cluster_fraction = (
        max(eligible_cluster_counts) / len(eligible)
        if len(eligible) and eligible_cluster_counts
        else 0.0
    )
    largest_cluster_fraction = (
        max(selected_cluster_counts) / len(selected)
        if len(selected) and selected_cluster_counts
        else 0.0
    )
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
        "composition_cluster_count": (
            generation_config.composition_cluster_count
        ),
        "composition_cluster_reference_active": cluster_reference_active,
        "composition_reference_cluster_count": len(cluster_centroids),
        "eligible_cluster_count": len(eligible_clusters),
        "eligible_cluster_counts": eligible_cluster_counts,
        "eligible_largest_cluster_fraction": (
            eligible_largest_cluster_fraction
        ),
        "selected_cluster_counts": selected_cluster_counts,
        "selected_largest_cluster_fraction": largest_cluster_fraction,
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


def _feedback_mic_values(record: Mapping[str, object]) -> np.ndarray:
    """Read runtime species predictions or their exported CSV representation."""
    species = (
        "Staphylococcus aureus", "Escherichia coli", "Pseudomonas aeruginosa",
    )
    try:
        if "robust_log10_mic_by_species" in record:
            predictions = record["robust_log10_mic_by_species"]
            if not isinstance(predictions, Mapping):
                raise TypeError("Species predictions must be a mapping.")
            values = [float(predictions[name]) for name in species]
        else:
            values = [float(record["robust_log10_MIC_" + name]) for name in species]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Feedback requires robust MIC predictions for all three species "
            "in robust_log10_mic_by_species or exported robust_log10_MIC_* fields."
        ) from exc
    return np.asarray(values, dtype=np.float64)


def _species_resolved_high_performance_mask(
    records: Sequence[Mapping[str, object]],
    quality_config: CandidateQualityConfig,
) -> np.ndarray:
    """Require all three MICs <= 10 and HC50 >= 100 uM (robust)."""
    mask = np.zeros(len(records), dtype=bool)
    uncertainty = mic_uncertainty_quality_mask(records, quality_config)
    support = ood_quality_mask(records, quality_config)
    for index, record in enumerate(records):
        mic = _feedback_mic_values(record)
        if not uncertainty[index] or not support[index]:
            continue
        try:
            hc50 = float(record["robust_log10_hc50"])
        except (KeyError, TypeError, ValueError):
            continue
        mask[index] = bool(
            np.all(np.isfinite(mic))
            and np.isfinite(hc50)
            and np.all(mic <= math.log10(10.0))
            and hc50 >= math.log10(100.0)
        )
    return mask


def _four_target_feedback_scores(
    records: Sequence[Mapping[str, object]],
    quality_config: CandidateQualityConfig,
) -> np.ndarray:
    """Rank reliable candidates by worst robust target gap, then overall gap."""
    uncertainty = mic_uncertainty_quality_mask(records, quality_config)
    support = ood_quality_mask(records, quality_config)
    result = np.full(len(records), np.inf, dtype=np.float64)
    for index, record in enumerate(records):
        mic = _feedback_mic_values(record)
        if not uncertainty[index] or not support[index]:
            continue
        try:
            values = np.asarray(list(mic - 1.0)
                                + [2.0 - float(record["robust_log10_hc50"])])
        except (KeyError, TypeError, ValueError):
            continue
        if np.all(np.isfinite(values)):
            result[index] = float(np.max(values) + 0.05 * np.mean(values))
    return result


def merge_feedback_pools(
    current: CandidatePool, history: CandidatePool, *, cycle: int,
    excluded_sequences: set[str],
) -> CandidatePool:
    """Combine this run's earlier candidates and current proposals without duplicates."""
    combined = CandidateArchive()
    # A rediscovered sequence remains historical, never counts in both quotas.
    for source, pool in (("historical", history), ("current", current)):
        sequences, objectives, records, preferences, scores = pool.arrays()
        indices = np.asarray([
            i for i, sequence in enumerate(sequences) if sequence not in excluded_sequences
        ], dtype=np.int32)
        annotated = []
        for i in indices:
            source_cycle = int(records[i]["source_cycle"]) if source == "historical" else cycle
            if source == "historical" and source_cycle >= cycle:
                raise ValueError("Historical feedback must originate in an earlier cycle.")
            annotated.append({**records[i], "feedback_source": source, "source_cycle": source_cycle})
        combined.add_selection(CandidateSelection(
            tuple(sequences[i] for i in indices), objectives[indices], tuple(annotated),
            preferences[indices], scores[indices], {},
        ))
    return combined


def _select_composition_constrained_feedback(
    pool: CandidatePool, *, config: CandidateGenerationConfig,
    quality_config: CandidateQualityConfig, preference_count: int,
    constraints: ConstraintConfig,
    centroids: np.ndarray, cluster_cap_fraction: float,
    references: Sequence[str],
    proposal_budget_exhausted: bool = False,
) -> CandidateSelection:
    """Minimize total STCH with exact quotas and whole-set composition bounds.

    In mixed feedback mode, diversity conflicts are added to the solver as
    pairwise cuts until the selected set is valid. A time-limited feasible
    solution is usable only after all constraints are checked again. Failure
    to find a solution is not proof that no feasible selection exists.
    At the proposal cap, the species-resolved quota may decrease to the number
    supported by a feasible full feedback set; all other bounds stay enforced.
    """
    sequences, objectives, records, preferences, scores = pool.arrays()
    target = config.target_selected
    if target % preference_count:
        raise ValueError("Feedback target must be divisible by preference count.")
    diversity = _DiversityIndex(config.diversity_identity_threshold)
    for sequence in references:
        diversity.add(sequence)
    eligible = []
    ranking_scores = (
        _four_target_feedback_scores(records, quality_config)
        if config.species_resolved_high_performance
        else scores
    )
    if config.species_resolved_high_performance:
        high_performance_mask = _species_resolved_high_performance_mask(records, quality_config)
    else:
        _, high_performance_mask, _ = _candidate_quality_masks(objectives, records, quality_config)
    history_mode = config.historical_feedback_count > 0
    historical_mask = np.asarray([
        record.get("feedback_source") == "historical" for record in records
    ], dtype=bool)
    if history_mode and any(record.get("feedback_source") not in {"current", "historical"} for record in records):
        raise ValueError("Mixed feedback requires explicit current/historical source labels.")
    # Raw counts are upper bounds: avoid expensive full-history diversity
    # searches before the cap when either strict source quota is impossible.
    raw_quotas_possible = (
        np.count_nonzero(high_performance_mask & ~historical_mask) >= config.high_performance_feedback_count
        and np.count_nonzero(high_performance_mask & historical_mask) >= config.historical_feedback_count
    )
    order = (
        () if history_mode and not proposal_budget_exhausted and not raw_quotas_possible
        else np.argsort(ranking_scores, kind="stable")
    )
    for index in order:
        sequence = sequences[index]
        if (not records[index].get("basic_feasible", False)
                or not np.all(np.isfinite(objectives[index]))
                or not np.isfinite(scores[index])
                or not np.isfinite(ranking_scores[index])
                or not evaluate_sequence(sequence, constraints).feasible
                or (not history_mode and not diversity.accepts(sequence))):
            continue
        eligible.append(int(index))
        if not history_mode:
            diversity.add(sequence)
    indices = np.asarray(eligible, dtype=np.int32)
    high_performance = high_performance_mask[indices]
    historical = historical_mask[indices]
    current_high = high_performance & ~historical
    historical_high = high_performance & historical
    if history_mode:
        high_performance = current_high
    high_performance_target = config.high_performance_feedback_count
    allow_shortfall = (
        proposal_budget_exhausted and config.species_resolved_high_performance
    )
    metrics: dict[str, object] = {
        "pool_size": len(sequences), "quality_count": len(indices),
        "target_selected": target, "target_reached": False,
        "selected_count": 0, "selected_by_preference": [0] * preference_count,
        "selection_method": (
            "constrained_four_target_minimax"
            if config.species_resolved_high_performance
            else "constrained_total_stch"
        ),
        "solver_status": "insufficient_candidates",
        "diversity_reference_count": len(references),
        "high_performance_target": high_performance_target,
        "high_performance_effective_target": high_performance_target,
        "high_performance_quota_adapted": False,
        "proposal_budget_exhausted": proposal_budget_exhausted,
        "high_performance_rule": (
            "all_three_mic_le_10_hc50_ge_100"
            if config.species_resolved_high_performance
            else "original_broad_mic_hc50"
        ),
        "high_performance_eligible_count": int(np.count_nonzero(high_performance)),
        "high_performance_selected_count": 0,
    }
    kept = np.empty(0, dtype=np.int32)
    if len(indices) >= target and (
        not high_performance_target
        or np.count_nonzero(high_performance) >= high_performance_target
        or allow_shortfall
    ):
        chosen_sequences = [sequences[i] for i in indices]
        lengths = np.asarray([len(s) for s in chosen_sequences], dtype=float)
        composition = [composition_limits_metrics(s) for s in chosen_sequences]
        rkw = np.asarray([row["rkw_fraction"] for row in composition])
        trp = np.asarray([row["trp_fraction"] for row in composition])
        density = np.asarray([row["charge_density"] for row in composition])
        rows, lower, upper = [], [], []

        def bound(values: np.ndarray, lo: float, hi: float) -> None:
            rows.append(values)
            lower.append(lo)
            upper.append(hi)

        for preference in range(preference_count):
            bound((preferences[indices] == preference).astype(float),
                  target // preference_count, target // preference_count)
        if high_performance_target:
            bound(
                high_performance.astype(float),
                high_performance_target,
                np.inf,
            )
        history_row = len(rows)
        if history_mode:
            bound(historical.astype(float), config.historical_feedback_count, config.historical_feedback_count)
            bound(historical_high.astype(float), config.historical_feedback_count, np.inf)
        bound(lengths * (rkw - config.feedback_max_rkw_fraction), -np.inf, 0)
        bound(lengths * (trp - config.feedback_max_trp_fraction), -np.inf, 0)
        # More than half at/below the limit guarantees the usual even-N median.
        bound((density <= config.feedback_max_median_charge_density + 1e-12).astype(float),
              target // 2 + 1, np.inf)
        tail_cap = math.floor(target * config.feedback_max_tail_fraction)
        bound((rkw > config.feedback_rkw_tail_threshold + 1e-12).astype(float), 0, tail_cap)
        bound((trp > config.feedback_trp_tail_threshold + 1e-12).astype(float), 0, tail_cap)
        labels = _composition_cluster_labels(
            chosen_sequences, np.arange(len(indices)), centroids=centroids,
            constraints=constraints,
        )
        for cluster in range(len(centroids)):
            bound((labels == cluster).astype(float), 0, math.ceil(target * cluster_cap_fraction))
        matrix = np.asarray(rows)

        if config.prefer_short_sequences:
            short_mask = np.asarray(
                [len(sequences[index]) <= config.preferred_max_length for index in indices],
                dtype=float,
            )
            long_penalty = (
                max(float(np.max(np.abs(ranking_scores[indices]))), 1.0)
                * (target + 1.0)
            )
            ranking_cost = ranking_scores[indices] + (1.0 - short_mask) * long_penalty
        else:
            short_mask = np.asarray(
                [len(sequences[index]) <= config.preferred_max_length for index in indices],
                dtype=float,
            )
            ranking_cost = ranking_scores[indices]

        def solve(cost: np.ndarray, *, prefix: str = "") -> np.ndarray | None:
            started = perf_counter()
            allowed = np.ones(len(indices))
            conflict_pairs: set[tuple[int, int]] = set()
            while True:
                remaining = config.feedback_solver_time_limit - (perf_counter() - started)
                if remaining <= 0:
                    metrics[f"{prefix}solver_status"] = 1
                    metrics[f"{prefix}solver_message"] = "Time limit during selected-set diversity refinement."
                    return None
                solver_constraints = [LinearConstraint(matrix, lower, upper)]
                if conflict_pairs:
                    pairs = np.asarray(sorted(conflict_pairs), dtype=np.int32)
                    conflict_matrix = coo_matrix(
                        (np.ones(pairs.size),
                         (np.repeat(np.arange(len(pairs)), 2), pairs.ravel())),
                        shape=(len(pairs), len(indices)),
                    ).tocsc()
                    solver_constraints.append(LinearConstraint(conflict_matrix, 0, 1))
                result = milp(
                    cost, integrality=np.ones(len(indices)), bounds=Bounds(0, allowed),
                    constraints=solver_constraints,
                    options={"time_limit": remaining},
                )
                metrics[f"{prefix}solver_status"] = int(result.status)
                metrics[f"{prefix}solver_message"] = str(result.message)
                if result.x is None:
                    return None
                rounded = np.rint(result.x)
                actual = matrix @ rounded
                valid = (np.all(np.abs(result.x - rounded) < 1e-5)
                         and np.all((rounded == 0) | (rounded == 1))
                         and np.all(rounded <= allowed)
                         and all(rounded[left] + rounded[right] <= 1
                                 for left, right in conflict_pairs)
                         and np.all(actual >= np.asarray(lower) - 1e-8)
                         and np.all(actual <= np.asarray(upper) + 1e-8))
                if not valid:
                    return None
                if not history_mode:
                    return rounded
                # Add only discovered conflicts. Either candidate remains usable
                # with a different partner, preserving feasible quota combinations.
                selected_diversity = _DiversityIndex(config.diversity_identity_threshold)
                reference_diversity = _DiversityIndex(config.diversity_identity_threshold)
                for reference in references:
                    selected_diversity.add(reference)
                    reference_diversity.add(reference)
                retained = []
                conflicts = 0
                for position in np.flatnonzero(rounded):
                    sequence = sequences[indices[position]]
                    if selected_diversity.accepts(sequence):
                        selected_diversity.add(sequence)
                        retained.append(int(position))
                    else:
                        conflicts += 1
                        if not reference_diversity.accepts(sequence):
                            # References are fixed, so this exclusion is unconditional.
                            allowed[position] = 0
                            continue
                        for previous in retained:
                            if _identity(sequence, sequences[indices[previous]]) >= config.diversity_identity_threshold:
                                conflict_pairs.add((previous, int(position)))
                                break
                if not conflicts:
                    return rounded
                key = prefix + "diversity_conflicts_removed"
                metrics[key] = int(metrics.get(key, 0)) + conflicts

        binary = None
        if np.count_nonzero(high_performance) >= high_performance_target:
            binary = solve(ranking_cost)
        if binary is None and allow_shortfall and history_mode:
            # At the proposal cap: retain as much history as feasible, then
            # reserve current and historical high performers, finally rank.
            lower[preference_count] = 0
            lower[history_row] = 0
            lower[history_row + 1] = 0
            reserved = None
            for name, mask, row, quota in (
                ("history", historical, history_row, config.historical_feedback_count),
                ("current_high", current_high, preference_count, high_performance_target),
                ("historical_high", historical_high, history_row + 1, config.historical_feedback_count),
            ):
                candidate = solve(-mask.astype(float), prefix=name + "_")
                if candidate is None:
                    # Preserve a verified solution if a later MILP times out.
                    candidate = reserved
                if candidate is None:
                    break
                reserved = candidate
                lower[row] = min(quota, int(np.count_nonzero(mask[reserved == 1])))
            if reserved is not None:
                metrics["high_performance_effective_target"] = int(lower[preference_count])
                metrics["high_performance_quota_adapted"] = lower[preference_count] < high_performance_target
                binary = solve(ranking_cost)
                if binary is None:
                    binary = reserved
                    metrics["solution_source"] = "verified_history_quota_reservation"
        elif binary is None and allow_shortfall:
            # The quota row follows the exact preference counts. First find a
            # full feasible set retaining as many high performers as possible.
            # A time-limited incumbent is usable, but is not a proven maximum.
            lower[preference_count] = 0
            reserved = solve(-high_performance.astype(float), prefix="quota_")
            metrics["high_performance_reservation_optimal"] = bool(
                reserved is not None and metrics["quota_solver_status"] == 0
            )
            if reserved is not None:
                effective_target = min(
                    high_performance_target,
                    int(np.count_nonzero(high_performance[reserved == 1])),
                )
                lower[preference_count] = effective_target
                metrics["high_performance_effective_target"] = effective_target
                metrics["high_performance_quota_adapted"] = (
                    effective_target < high_performance_target
                )
                binary = solve(ranking_cost)
                if binary is None:
                    # Retain the verified full set if ranking times out without
                    # an incumbent; it already satisfies the effective quota.
                    binary = reserved
                    metrics["ranking_solver_status"] = metrics["solver_status"]
                    metrics["ranking_solver_message"] = metrics["solver_message"]
                    metrics["solver_status"] = metrics["quota_solver_status"]
                    metrics["solver_message"] = metrics["quota_solver_message"]
                    metrics["solution_source"] = "high_performance_reservation"
            else:
                metrics["solver_status"] = metrics["quota_solver_status"]
                metrics["solver_message"] = metrics["quota_solver_message"]
        if binary is not None:
            kept = indices[binary == 1]
    elif (
        len(indices) >= target
        and high_performance_target
        and np.count_nonzero(high_performance) < high_performance_target
    ):
        metrics["solver_status"] = "insufficient_high_performance_candidates"
    selected_sequences = tuple(sequences[i] for i in kept)
    metrics.update({
        "selected_count": len(kept), "target_reached": len(kept) == target,
        "selected_by_preference": [int(np.sum(preferences[kept] == p)) for p in range(preference_count)],
        "composition_limits_satisfied": len(kept) == target,
        "high_performance_selected_count": int(
            np.count_nonzero(high_performance_mask[kept] & (~historical_mask[kept] if history_mode else True))
        ),
        "short_length_preference_enabled": config.prefer_short_sequences,
        "preferred_max_length": config.preferred_max_length,
        "selected_short_length_count": int(
            np.count_nonzero(
                np.asarray([len(sequences[index]) <= config.preferred_max_length for index in kept])
            )
        ),
        **sequence_composition_metrics(selected_sequences),
    })
    metrics["high_performance_shortfall"] = max(
        0, high_performance_target - metrics["high_performance_selected_count"]
    )
    if selected_sequences:
        total_length = sum(map(len, selected_sequences))
        metrics["feedback_rkw_fraction"] = sum(sum(s.count(a) for a in "RKW") for s in selected_sequences) / total_length
        metrics["feedback_trp_fraction"] = sum(s.count("W") for s in selected_sequences) / total_length
        metrics["feedback_median_charge_density"] = float(np.median([
            composition_limits_metrics(s)["charge_density"] for s in selected_sequences
        ]))
        selected_composition = [composition_limits_metrics(s) for s in selected_sequences]
        metrics["feedback_rkw_tail_count"] = sum(
            row["rkw_fraction"] > config.feedback_rkw_tail_threshold + 1e-12
            for row in selected_composition
        )
        metrics["feedback_trp_tail_count"] = sum(
            row["trp_fraction"] > config.feedback_trp_tail_threshold + 1e-12
            for row in selected_composition
        )
        metrics["feedback_cluster_counts"] = [
            int(np.sum(labels[binary == 1] == cluster)) for cluster in range(len(centroids))
        ]
    roles: dict[int, str] = {}
    if history_mode:
        current_reserved = 0
        for index in kept:
            if historical_mask[index]:
                roles[index] = "historical_high_performance" if high_performance_mask[index] else "historical_ranked"
            elif high_performance_mask[index] and current_reserved < high_performance_target:
                roles[index] = "current_high_performance"
                current_reserved += 1
            else:
                roles[index] = "current_ranked"
        role_counts = {role: sum(value == role for value in roles.values()) for role in (
            "current_high_performance", "current_ranked", "historical_high_performance", "historical_ranked",
        )}
        history_count = int(np.count_nonzero(historical_mask[kept]))
        metrics.update({
            "selection_method": "current_and_historical_four_target_feedback",
            "feedback_role_counts": role_counts,
            "historical_feedback_target": config.historical_feedback_count,
            "historical_feedback_selected_count": history_count,
            "historical_high_performance_selected_count": role_counts["historical_high_performance"],
            "historical_shortfall_reassigned_to_current": config.historical_feedback_count - history_count,
            "uniref_training_count": 0,
        })
    selected_records = tuple(
        {
            **records[index],
            "feedback_selection_role": roles[index] if history_mode else (
                "high_performance"
                if high_performance_mask[index]
                else (
                    "ranked_four_target"
                    if config.species_resolved_high_performance
                    else "stch"
                )
            ),
            "feedback_is_high_performance": bool(high_performance_mask[index]),
            **({"feedback_four_target_score": float(ranking_scores[index])}
               if config.species_resolved_high_performance else {}),
        }
        for index in kept
    )
    return CandidateSelection(
        selected_sequences,
        objectives[kept],
        selected_records,
        preferences[kept],
        scores[kept],
        metrics,
    )


def _normalized_feedback_length_bands(
    length_bands: Sequence[Sequence[int | float]],
) -> tuple[tuple[int, int, float], ...]:
    """Validate and normalize feedback length-band targets."""

    normalized: list[tuple[int, int, float]] = []
    previous_maximum = 0
    total_fraction = 0.0
    for value in length_bands:
        if len(value) != 3:
            raise ValueError(
                "Each feedback length band must contain minimum, maximum, "
                "and target fraction."
            )
        minimum, maximum, fraction = value
        if (
            isinstance(minimum, bool)
            or not isinstance(minimum, Integral)
            or isinstance(maximum, bool)
            or not isinstance(maximum, Integral)
        ):
            raise TypeError("Feedback length limits must be integers.")
        minimum = int(minimum)
        maximum = int(maximum)
        fraction = float(fraction)
        if minimum <= previous_maximum or maximum < minimum:
            raise ValueError(
                "Feedback length bands must be ordered, non-overlapping, "
                "and non-empty."
            )
        if not math.isfinite(fraction) or fraction <= 0.0:
            raise ValueError(
                "Feedback length-band fractions must be positive and finite."
            )
        normalized.append((minimum, maximum, fraction))
        previous_maximum = maximum
        total_fraction += fraction
    if not normalized:
        raise ValueError("At least one feedback length band is required.")
    if not math.isclose(total_fraction, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Feedback length-band fractions must sum to one.")
    return tuple(normalized)


def _feedback_band_targets(
    target_count: int,
    length_bands: Sequence[tuple[int, int, float]],
) -> tuple[int, ...]:
    """Allocate an exact integer target by largest fractional remainder."""

    _positive_integer("target_count", target_count)
    raw_targets = [target_count * fraction for _, _, fraction in length_bands]
    targets = [int(math.floor(value)) for value in raw_targets]
    remainder = target_count - sum(targets)
    order = sorted(
        range(len(length_bands)),
        key=lambda index: (-(raw_targets[index] - targets[index]), index),
    )
    for index in order[:remainder]:
        targets[index] += 1
    return tuple(targets)


def select_feedback_candidates(
    pool: CandidatePool,
    *,
    quality_config: CandidateQualityConfig,
    generation_config: CandidateGenerationConfig,
    preference_count: int,
    length_bands: Sequence[Sequence[int | float]] = (),
    diversity_reference_sequences: Sequence[str] = (),
    constraint_config: ConstraintConfig | None = None,
    composition_cluster_centroids: np.ndarray | None = None,
    cluster_cap_fraction: float = 1.0,
    rank_by_stch: bool = False,
    proposal_budget_exhausted: bool = False,
) -> CandidateSelection:
    """Select feedback candidates with a global cluster cap.

    STCH mode ranks all hard-feasible candidates without property gates.
    Empty length_bands impose no length quotas. Explicit bands in legacy mode
    are supported for reproducing older experiments.
    Exhausting the proposal budget permits a smaller species-resolved
    high-performance quota, but never a smaller total feedback set.
    """

    constraints = constraint_config or ConstraintConfig()
    bands = (
        _normalized_feedback_length_bands(length_bands)
        if length_bands
        else ((constraints.min_length, constraints.max_length, 1.0),)
    )
    cluster_cap_fraction = float(cluster_cap_fraction)
    if (
        not math.isfinite(cluster_cap_fraction)
        or not 0.0 < cluster_cap_fraction <= 1.0
    ):
        raise ValueError("cluster_cap_fraction must be finite and in (0, 1].")
    centroids = _validated_composition_cluster_reference(
        composition_cluster_centroids,
        maximum_cluster_count=generation_config.composition_cluster_count,
    )
    if cluster_cap_fraction < 1.0 and not len(centroids):
        raise ValueError(
            "A feedback cluster cap requires fixed composition centroids."
        )
    if rank_by_stch:
        if length_bands:
            raise ValueError("STCH feedback ranking does not use length quotas.")
        if generation_config.feedback_composition_limits:
            return _select_composition_constrained_feedback(
                pool, config=generation_config, quality_config=quality_config,
                preference_count=preference_count,
                constraints=constraints, centroids=centroids,
                cluster_cap_fraction=cluster_cap_fraction,
                references=diversity_reference_sequences,
                proposal_budget_exhausted=proposal_budget_exhausted,
            )
        selection = select_candidates(
            pool,
            quality_config=quality_config,
            generation_config=generation_config,
            preference_count=preference_count,
            diversity_reference_sequences=diversity_reference_sequences,
            constraint_config=constraints,
            composition_cluster_centroids=centroids,
            feedback_ranking=True,
            cluster_cap_fraction=cluster_cap_fraction,
        )
        sequences, _, records, _, _ = pool.arrays()
        eligible_sequences = [
            sequence for sequence, record in zip(sequences, records)
            if _basic_feasible_mask((record,))[0]
            and evaluate_sequence(sequence, constraints).feasible
        ]
        metrics = {
            **selection.metrics,
            "feedback_ranking": "stch",
            "feedback_length_quotas_enabled": False,
            "feedback_length_target": {},
            "feedback_cluster_cap_fraction": cluster_cap_fraction,
            "feedback_cluster_cap_count": math.ceil(
                generation_config.target_selected * cluster_cap_fraction
            ),
            "feedback_count_after_cap": len(selection.sequences),
            "feedback_length_distribution": {
                str(length): sum(len(sequence) == length for sequence in selection.sequences)
                for length in sorted({len(sequence) for sequence in selection.sequences})
            },
            "feedback_eligible_length_distribution": {
                str(length): sum(len(sequence) == length for sequence in eligible_sequences)
                for length in sorted({len(sequence) for sequence in eligible_sequences})
            },
        }
        return replace(selection, metrics=metrics)
    targets = _feedback_band_targets(
        generation_config.target_selected,
        bands,
    )
    references = list(
        dict.fromkeys(
            str(sequence).strip().upper()
            for sequence in diversity_reference_sequences
            if str(sequence).strip()
        )
    )
    selections: list[CandidateSelection] = []
    for (minimum, maximum, _), target in zip(bands, targets):
        if target == 0:
            continue
        selection = select_candidates(
            pool.length_subset(minimum, maximum),
            quality_config=quality_config,
            generation_config=replace(
                generation_config,
                target_selected=target,
            ),
            preference_count=preference_count,
            diversity_reference_sequences=references,
            constraint_config=constraint_config,
            composition_cluster_centroids=composition_cluster_centroids,
            cluster_coverage_across_quality_tiers=True,
        )
        selections.append(selection)
        references.extend(selection.sequences)

    selected_count = sum(len(selection.sequences) for selection in selections)
    shortfall = generation_config.target_selected - selected_count
    if shortfall > 0:
        allowed_pool = pool.length_subset(bands[0][0], bands[-1][1])
        backfill = select_candidates(
            allowed_pool,
            quality_config=quality_config,
            generation_config=replace(
                generation_config,
                target_selected=shortfall,
            ),
            preference_count=preference_count,
            diversity_reference_sequences=references,
            constraint_config=constraint_config,
            composition_cluster_centroids=composition_cluster_centroids,
            cluster_coverage_across_quality_tiers=True,
        )
        selections.append(backfill)

    selected_sequences = tuple(
        sequence
        for selection in selections
        for sequence in selection.sequences
    )
    if len(set(selected_sequences)) != len(selected_sequences):
        raise RuntimeError("Feedback selection produced duplicate sequences.")
    if selections:
        selected_objectives = np.concatenate(
            [selection.objectives for selection in selections],
            axis=0,
        )
        selected_preferences = np.concatenate(
            [selection.preference_indices for selection in selections]
        )
        selected_scores = np.concatenate(
            [selection.scores for selection in selections]
        )
    else:
        selected_objectives = np.empty((0, 2), dtype=np.float64)
        selected_preferences = np.empty(0, dtype=np.int32)
        selected_scores = np.empty(0, dtype=np.float64)

    def band_label(sequence: str) -> str:
        for minimum, maximum, _ in bands:
            if minimum <= len(sequence) <= maximum:
                return f"{minimum}-{maximum}"
        raise RuntimeError("Selected feedback sequence is outside configured bands.")

    selected_records = tuple(
        {
            **record,
            "feedback_length_band": band_label(sequence),
        }
        for selection in selections
        for sequence, record in zip(selection.sequences, selection.records)
    )
    labels = [f"{minimum}-{maximum}" for minimum, maximum, _ in bands]
    target_by_band = dict(zip(labels, targets))
    cluster_cap_count = int(
        math.ceil(
            generation_config.target_selected * cluster_cap_fraction
        )
    )
    cluster_cap_count_by_band = {
        label: int(math.ceil(target_by_band[label] * cluster_cap_fraction))
        for label in labels
    }
    cluster_labels_before_cap = _composition_cluster_labels(
        selected_sequences,
        np.arange(len(selected_sequences), dtype=np.int32),
        centroids=centroids,
        constraints=constraint_config or ConstraintConfig(),
    )
    cluster_counts_before_cap = [
        int(np.count_nonzero(cluster_labels_before_cap == cluster))
        for cluster in range(len(centroids))
    ]
    kept_positions: list[int] = []
    running_cluster_counts = [0] * len(centroids)
    running_band_cluster_counts = {
        (label, cluster): 0
        for label in labels
        for cluster in range(len(centroids))
    }
    for position, cluster in enumerate(cluster_labels_before_cap):
        cluster_index = int(cluster)
        label = band_label(selected_sequences[position])
        if (
            cluster_index >= 0
            and (
                running_cluster_counts[cluster_index] >= cluster_cap_count
                or running_band_cluster_counts[(label, cluster_index)]
                >= cluster_cap_count_by_band[label]
            )
        ):
            continue
        kept_positions.append(position)
        if cluster_index >= 0:
            running_cluster_counts[cluster_index] += 1
            running_band_cluster_counts[(label, cluster_index)] += 1
    kept = np.asarray(kept_positions, dtype=np.int32)
    removed_by_cluster_cap = len(selected_sequences) - len(kept)
    selected_sequences = tuple(selected_sequences[int(index)] for index in kept)
    selected_objectives = selected_objectives[kept]
    selected_preferences = selected_preferences[kept]
    selected_scores = selected_scores[kept]
    selected_records = tuple(selected_records[int(index)] for index in kept)

    sequences, objectives, records, _, _ = pool.arrays()
    feasible, quality, strict_quality = _candidate_quality_masks(
        objectives,
        records,
        quality_config,
    )
    within_bands = np.asarray(
        [
            any(minimum <= len(sequence) <= maximum for minimum, maximum, _ in bands)
            for sequence in sequences
        ],
        dtype=bool,
    )
    selected_lookup = {sequence: index for index, sequence in enumerate(sequences)}
    selected_indices = np.asarray(
        [selected_lookup[sequence] for sequence in selected_sequences],
        dtype=np.int32,
    )
    selected_cluster_labels = _composition_cluster_labels(
        selected_sequences,
        np.arange(len(selected_sequences), dtype=np.int32),
        centroids=centroids,
        constraints=constraint_config or ConstraintConfig(),
    )
    eligible = np.flatnonzero(quality & within_bands)
    eligible_cluster_labels = _composition_cluster_labels(
        sequences,
        eligible,
        centroids=centroids,
        constraints=constraint_config or ConstraintConfig(),
    )
    cluster_indices = range(len(centroids))
    selected_cluster_counts = [
        int(np.count_nonzero(selected_cluster_labels == cluster))
        for cluster in cluster_indices
    ]
    eligible_cluster_counts = [
        int(np.count_nonzero(eligible_cluster_labels[eligible] == cluster))
        for cluster in cluster_indices
    ]
    actual_by_band = {
        label: sum(
            band_label(sequence) == label for sequence in selected_sequences
        )
        for label in labels
    }
    missing_by_band = {
        label: max(0, target_by_band[label] - actual_by_band[label])
        for label in labels
    }
    composition_metrics = sequence_composition_metrics(selected_sequences)
    amino_acid_fractions = composition_metrics["amino_acid_fractions"]
    ryw_fraction = sum(
        float(amino_acid_fractions[residue]) for residue in "RYW"
    )
    selected_strict_count = int(
        np.count_nonzero(strict_quality[selected_indices])
    )
    selected_by_preference = [
        int(np.count_nonzero(selected_preferences == preference))
        for preference in range(preference_count)
    ]
    metrics: dict[str, object] = {
        "pool_size": len(sequences),
        "feasible_count": int(np.count_nonzero(feasible)),
        "quality_count": int(np.count_nonzero(quality & within_bands)),
        "strict_quality_count": int(
            np.count_nonzero(strict_quality & within_bands)
        ),
        "selected_count": len(selected_sequences),
        "target_selected": generation_config.target_selected,
        "target_reached": (
            len(selected_sequences) >= generation_config.target_selected
        ),
        "selected_by_preference": selected_by_preference,
        "selected_strict_quality_count": selected_strict_count,
        "feedback_length_quotas_enabled": bool(length_bands),
        "feedback_length_distribution": {
            str(length): sum(len(sequence) == length for sequence in selected_sequences)
            for length in sorted({len(sequence) for sequence in selected_sequences})
        },
        "feedback_eligible_length_distribution": {
            str(length): sum(len(sequences[index]) == length for index in eligible)
            for length in sorted({len(sequences[index]) for index in eligible})
        },
        "feedback_length_target": target_by_band if length_bands else {},
        "feedback_length_actual": actual_by_band,
        "feedback_missing_length_bands": missing_by_band if length_bands else {},
        "feedback_outside_length_bands_quality_count": int(
            np.count_nonzero(quality & ~within_bands)
        ),
        "feedback_eligible_cluster_counts": eligible_cluster_counts,
        "feedback_cluster_counts": selected_cluster_counts,
        "feedback_cluster_counts_before_cap": cluster_counts_before_cap,
        "feedback_cluster_cap_fraction": cluster_cap_fraction,
        "feedback_cluster_cap_count": cluster_cap_count,
        "feedback_cluster_cap_count_by_length_band": (
            cluster_cap_count_by_band if length_bands else {}
        ),
        "feedback_cluster_cap_removed_count": removed_by_cluster_cap,
        "feedback_count_after_cap": len(selected_sequences),
        "feedback_largest_cluster_fraction": (
            max(selected_cluster_counts) / len(selected_sequences)
            if selected_cluster_counts and selected_sequences
            else 0.0
        ),
        "feedback_actual_largest_cluster_fraction": (
            max(selected_cluster_counts) / len(selected_sequences)
            if selected_cluster_counts and selected_sequences
            else 0.0
        ),
        "feedback_missing_clusters": [
            cluster
            for cluster, count in enumerate(selected_cluster_counts)
            if count == 0
        ],
        "feedback_strict_count": selected_strict_count,
        "feedback_near_threshold_count": (
            len(selected_sequences) - selected_strict_count
        ),
        "feedback_ryw_fraction": ryw_fraction,
        "composition_cluster_reference_active": bool(len(centroids)),
        "composition_reference_cluster_count": len(centroids),
        "diversity_reference_count": len(
            tuple(dict.fromkeys(diversity_reference_sequences))
        ),
        **{
            f"selected_{name}": value
            for name, value in composition_metrics.items()
        },
    }
    return CandidateSelection(
        selected_sequences,
        selected_objectives,
        selected_records,
        selected_preferences,
        selected_scores,
        metrics,
    )


__all__ = [
    "CandidateArchive",
    "CandidateGenerationConfig",
    "CandidatePool",
    "CandidateSelection",
    "fit_composition_cluster_reference",
    "select_feedback_candidates",
    "sequence_composition_metrics",
    "select_candidates",
]
