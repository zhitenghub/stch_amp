"""Select reliable and diverse candidates across Tchebycheff preferences."""

from __future__ import annotations

import math
from dataclasses import dataclass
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
    fixed_candidate_count: int | None = None
    high_performance_feedback_count: int = 0
    historical_feedback_count: int = 0
    min_feasible_before_selection: int = 1
    feedback_selection_interval_batches: int = 1
    max_proposals: int = 20_000
    diversity_identity_threshold: float = 0.80
    composition_cluster_count: int = 0
    composition_reference_path: str | None = None
    seed: int = 2025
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
        if self.fixed_candidate_count is not None:
            _positive_integer("fixed_candidate_count", self.fixed_candidate_count)
            if self.fixed_candidate_count < self.target_selected:
                raise ValueError("fixed_candidate_count must cover target_selected.")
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
        if (
            isinstance(self.historical_feedback_count, bool)
            or not isinstance(self.historical_feedback_count, Integral)
            or not 0 <= self.historical_feedback_count < self.target_selected
        ):
            raise ValueError("historical_feedback_count must be in [0, target_selected).")
        if self.historical_feedback_count and (
            self.high_performance_feedback_count > self.target_selected - self.historical_feedback_count
        ):
            raise ValueError("Historical feedback requires species quotas fitting the current share.")
        if (
            isinstance(self.min_proposals_before_stop, bool)
            or not isinstance(self.min_proposals_before_stop, Integral)
            or self.min_proposals_before_stop < 0
        ):
            raise ValueError("min_proposals_before_stop must be a non-negative integer.")
        if self.fixed_candidate_count is None and self.min_feasible_before_selection > self.max_proposals:
            raise ValueError("min_feasible_before_selection exceeds max_proposals.")
        if self.fixed_candidate_count is None and self.max_proposals < self.target_selected:
            raise ValueError("max_proposals must be at least target_selected.")
        if self.fixed_candidate_count is None and self.min_proposals_before_stop > self.max_proposals:
            raise ValueError(
                "min_proposals_before_stop cannot exceed max_proposals."
            )
        threshold = float(self.diversity_identity_threshold)
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "diversity_identity_threshold must be finite and in [0, 1]."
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
        scores += tchebycheff.augmentation_weight * scaled.sum(axis=1)
        raw_scores += tchebycheff.augmentation_weight * raw_scaled.sum(axis=1)
        from .candidate_io import mean_stch_scores
        mean_scores = mean_stch_scores(ranking_values, tchebycheff)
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
                annotated["mean_tchebycheff_score"] = float(mean_scores[index])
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
    """Require all three MICs <= 10 and HC50 > 100 uM (robust)."""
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
            and hc50 > math.log10(100.0)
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
        if record.get("objective_version") == "continuous_mic_v2":
            score = record.get("mean_tchebycheff_score")
            if score is None:
                raise ValueError("Continuous feedback requires its mean STCH score.")
            if uncertainty[index] and support[index] and np.isfinite(float(score)):
                result[index] = float(score)
            continue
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
    """Minimize four-target minimax scores with exact quotas and composition bounds.

    In mixed feedback mode, diversity conflicts are added to the solver as
    pairwise cuts until the selected set is valid. A time-limited feasible
    solution is usable only after all constraints are checked again. Failure
    to find a solution is not proof that no feasible selection exists.
    At the proposal cap, the species-resolved quota may decrease to the number
    supported by a feasible full feedback set; all other bounds stay enforced.
    """
    sequences, objectives, records, preferences, scores = pool.arrays()
    target = config.target_selected
    fixed_mode = config.fixed_candidate_count is not None
    if target % preference_count:
        raise ValueError("Feedback target must be divisible by preference count.")
    diversity = _DiversityIndex(config.diversity_identity_threshold)
    for sequence in references:
        diversity.add(sequence)
    eligible = []
    ranking_scores = scores.copy() if fixed_mode else _four_target_feedback_scores(records, quality_config)
    high_performance_mask = (np.zeros(len(records), dtype=bool) if fixed_mode
                             else _species_resolved_high_performance_mask(records, quality_config))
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
        () if not fixed_mode and history_mode and not proposal_budget_exhausted and not raw_quotas_possible
        else sorted(range(len(sequences)), key=lambda i: (float(ranking_scores[i]), sequences[i]))
    )
    for index in order:
        sequence = sequences[index]
        if (not records[index].get("basic_feasible", False)
                or not np.all(np.isfinite(objectives[index]))
                or not np.isfinite(scores[index])
                or not np.isfinite(ranking_scores[index])
                or not evaluate_sequence(sequence, constraints).feasible
                or (not fixed_mode and not history_mode and not diversity.accepts(sequence))):
            continue
        eligible.append(int(index))
        if not history_mode and not fixed_mode:
            diversity.add(sequence)
    indices = np.asarray(eligible, dtype=np.int32)
    high_performance = high_performance_mask[indices]
    historical = historical_mask[indices]
    current_high = high_performance & ~historical
    historical_high = high_performance & historical
    if history_mode:
        high_performance = current_high
    high_performance_target = 0 if fixed_mode else config.high_performance_feedback_count
    allow_shortfall = proposal_budget_exhausted
    metrics: dict[str, object] = {
        "pool_size": len(sequences), "quality_count": len(indices),
        "target_selected": target, "target_reached": False,
        "selected_count": 0, "selected_by_preference": [0] * preference_count,
        "selection_method": "constrained_four_target_minimax",
        "solver_status": "insufficient_candidates",
        "diversity_reference_count": len(references),
        "high_performance_target": high_performance_target,
        "high_performance_effective_target": high_performance_target,
        "high_performance_quota_adapted": False,
        "proposal_budget_exhausted": proposal_budget_exhausted,
        "high_performance_rule": "all_three_mic_le_10_hc50_ge_100",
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
        if fixed_mode:
            if config.historical_feedback_count % preference_count:
                raise ValueError("Historical feedback must divide evenly across preferences.")
            bound(historical.astype(float), 0, config.historical_feedback_count)
            for preference in range(preference_count):
                bound((historical & (preferences[indices] == preference)).astype(float),
                      0, config.historical_feedback_count // preference_count)
        elif history_mode:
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
                if not history_mode and not fixed_mode:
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
        if fixed_mode:
            reserved = solve(-historical.astype(float), prefix="history_")
            metrics["solver_status"] = metrics["history_solver_status"]
            metrics["solver_message"] = metrics["history_solver_message"]
            if reserved is not None:
                history_count = int(np.count_nonzero(historical[reserved == 1]))
                history_upper_bound = sum(min(config.historical_feedback_count // preference_count,
                    int(np.count_nonzero(historical & (preferences[indices] == p))))
                    for p in range(preference_count))
                # A timeout is not evidence that a historical quota is impossible.
                if metrics["history_solver_status"] == 0 or history_count == history_upper_bound:
                    lower[history_row] = upper[history_row] = history_count
                    binary = solve(ranking_cost)
                    if binary is None:
                        binary = reserved
                        metrics["solution_source"] = "verified_history_reservation"
                else:
                    metrics["solver_status"] = "historical_quota_unresolved"
        elif np.count_nonzero(high_performance) >= high_performance_target:
            binary = solve(ranking_cost)
        if not fixed_mode and binary is None and allow_shortfall and history_mode:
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
        elif not fixed_mode and binary is None and allow_shortfall:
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
    if fixed_mode:
        metrics.update(
            selection_method="grouped_stch_feedback",
            historical_feedback_target=config.historical_feedback_count,
            historical_feedback_selected_count=int(np.count_nonzero(historical_mask[kept])),
            historical_shortfall_reassigned_to_current=(config.historical_feedback_count
                - int(np.count_nonzero(historical_mask[kept]))),
            historical_by_preference=[int(np.sum(historical_mask[kept] & (preferences[kept] == p)))
                                      for p in range(preference_count)],
            current_by_preference=[int(np.sum(~historical_mask[kept] & (preferences[kept] == p)))
                                   for p in range(preference_count)],
        )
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
    if history_mode and not fixed_mode:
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
            "feedback_selection_role": ("historical_ranked" if historical_mask[index] else "current_ranked") if fixed_mode else roles[index] if history_mode else (
                "high_performance"
                if high_performance_mask[index]
                else "ranked_four_target"
            ),
            "feedback_is_high_performance": bool(high_performance_mask[index]),
            "feedback_four_target_score": float(ranking_scores[index]),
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


def select_feedback_candidates(
    pool: CandidatePool,
    *,
    quality_config: CandidateQualityConfig,
    generation_config: CandidateGenerationConfig,
    preference_count: int,
    diversity_reference_sequences: Sequence[str] = (),
    constraint_config: ConstraintConfig | None = None,
    composition_cluster_centroids: np.ndarray | None = None,
    cluster_cap_fraction: float = 1.0,
    proposal_budget_exhausted: bool = False,
) -> CandidateSelection:
    """Select formal STCH feedback with quotas, diversity and composition bounds."""

    constraints = constraint_config or ConstraintConfig()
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
    return _select_composition_constrained_feedback(
        pool, config=generation_config, quality_config=quality_config,
        preference_count=preference_count,
        constraints=constraints, centroids=centroids,
        cluster_cap_fraction=cluster_cap_fraction,
        references=diversity_reference_sequences,
        proposal_budget_exhausted=proposal_budget_exhausted,
    )


__all__ = [
    "CandidateArchive",
    "CandidateGenerationConfig",
    "CandidatePool",
    "CandidateSelection",
    "fit_composition_cluster_reference",
    "select_feedback_candidates",
    "sequence_composition_metrics",
]
