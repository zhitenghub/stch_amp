"""Track cross-cycle progress and decide when iterative generation should stop."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Sequence

import numpy as np

from .nsga2_search import fast_non_dominated_sort


JsonMetric = bool | int | float | str | None


def _require_integer(name: str, value: int, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    if int(value) < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")


def _require_fraction(name: str, value: float) -> None:
    if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1].")


@dataclass(frozen=True)
class IterationStopConfig:
    """Conditions used to stop the outer VAE/NSGA-II iteration."""

    min_cycles: int = 3
    max_cycles: int = 10
    patience: int = 3
    monitor_sample_count: int = 256
    monitor_seed: int = 31
    min_monitor_target_fraction_gain: float = 0.01
    min_archive_hypervolume_gain: float = 0.01
    min_final_candidates: int = 12

    def __post_init__(self) -> None:
        _require_integer("min_cycles", self.min_cycles, minimum=1)
        _require_integer("max_cycles", self.max_cycles, minimum=1)
        if self.max_cycles < self.min_cycles:
            raise ValueError("max_cycles must be greater than or equal to min_cycles.")
        _require_integer("patience", self.patience, minimum=1)
        _require_integer(
            "monitor_sample_count", self.monitor_sample_count, minimum=1
        )
        _require_integer("monitor_seed", self.monitor_seed, minimum=0)
        _require_fraction(
            "min_monitor_target_fraction_gain",
            self.min_monitor_target_fraction_gain,
        )
        if (
            not math.isfinite(float(self.min_archive_hypervolume_gain))
            or self.min_archive_hypervolume_gain < 0.0
        ):
            raise ValueError(
                "min_archive_hypervolume_gain must be finite and non-negative."
            )
        _require_integer("min_final_candidates", self.min_final_candidates, minimum=1)


def _validated_objectives(
    objectives: np.ndarray,
    expected_count: int,
) -> np.ndarray:
    values = np.asarray(objectives, dtype=np.float64)
    if values.shape != (expected_count, 2):
        raise ValueError("objectives must have shape [N, 2].")
    if not np.all(np.isfinite(values)):
        raise ValueError("objectives contain a non-finite value.")
    values = values.copy()
    values.setflags(write=False)
    return values


@dataclass(frozen=True)
class CandidateArchive:
    """Unique broad elites retained from feasible minimization Pareto fronts."""

    sequences: tuple[str, ...]
    objectives: np.ndarray
    records: tuple[Any, ...]

    def __post_init__(self) -> None:
        sequences = tuple(self.sequences)
        records = tuple(self.records)
        if any(not isinstance(sequence, str) or not sequence for sequence in sequences):
            raise ValueError("sequences must contain non-empty strings.")
        if len(set(sequences)) != len(sequences):
            raise ValueError("sequences must be unique.")
        if len(records) != len(sequences):
            raise ValueError("records must have one value per sequence.")
        values = _validated_objectives(self.objectives, len(sequences))
        object.__setattr__(self, "sequences", sequences)
        object.__setattr__(self, "objectives", values)
        object.__setattr__(self, "records", records)

    @classmethod
    def empty(cls) -> CandidateArchive:
        """Return an archive with no candidates."""

        return cls((), np.empty((0, 2), dtype=np.float64), ())

    def merge(
        self,
        sequences: Sequence[str],
        objectives: np.ndarray,
        records: Sequence[Any],
    ) -> CandidateArchive:
        """Merge already-selected feasible elites into the archive.

        The first occurrence of a duplicate sequence is retained. Existing archive
        entries therefore take precedence over repeated entries from a new cycle.
        """

        new_sequences = tuple(sequences)
        new_records = tuple(records)
        if any(
            not isinstance(sequence, str) or not sequence
            for sequence in new_sequences
        ):
            raise ValueError("sequences must contain non-empty strings.")
        if len(new_records) != len(new_sequences):
            raise ValueError("records must have one value per sequence.")
        new_objectives = _validated_objectives(objectives, len(new_sequences))

        candidates: dict[str, tuple[np.ndarray, Any]] = {}
        for sequence, values, record in zip(
            self.sequences,
            self.objectives,
            self.records,
        ):
            candidates[sequence] = (values, record)
        for sequence, values, record in zip(
            new_sequences,
            new_objectives,
            new_records,
        ):
            candidates.setdefault(sequence, (values, record))

        if not candidates:
            return CandidateArchive.empty()

        ordered_sequences = tuple(sorted(candidates))
        combined_objectives = np.asarray(
            [candidates[sequence][0] for sequence in ordered_sequences],
            dtype=np.float64,
        )
        first_front = fast_non_dominated_sort(combined_objectives)[0]
        selected_indices = sorted(
            (int(index) for index in first_front),
            key=lambda index: ordered_sequences[index],
        )
        selected_sequences = tuple(
            ordered_sequences[index] for index in selected_indices
        )
        selected_objectives = combined_objectives[selected_indices]
        selected_records = tuple(
            candidates[ordered_sequences[index]][1] for index in selected_indices
        )
        return CandidateArchive(
            selected_sequences,
            selected_objectives,
            selected_records,
        )


def empty_candidate_archive() -> CandidateArchive:
    """Return an empty cross-cycle candidate archive."""

    return CandidateArchive.empty()


def merge_candidate_archive(
    archive: CandidateArchive,
    sequences: Sequence[str],
    objectives: np.ndarray,
    records: Sequence[Any],
) -> CandidateArchive:
    """Function form of :meth:`CandidateArchive.merge`."""

    if not isinstance(archive, CandidateArchive):
        raise TypeError("archive must be a CandidateArchive.")
    return archive.merge(sequences, objectives, records)


def _shared_hypervolumes(
    previous: CandidateArchive,
    current: CandidateArchive,
) -> tuple[float, float]:
    try:
        from pymoo.indicators.hv import HV
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency failure
        raise ModuleNotFoundError(
            "pymoo is required to compare candidate archive hypervolumes."
        ) from exc

    combined = np.concatenate([previous.objectives, current.objectives], axis=0)
    lower = combined.min(axis=0)
    span = combined.max(axis=0) - lower
    span = np.where(span > 1e-12, span, 1.0)
    normalized_previous = (previous.objectives - lower) / span
    normalized_current = (current.objectives - lower) / span
    reference = ((combined - lower) / span).max(axis=0) + 0.10
    indicator = HV(ref_point=reference)
    return (
        float(indicator(normalized_previous)),
        float(indicator(normalized_current)),
    )


def relative_archive_hypervolume_gain(
    previous: CandidateArchive,
    current: CandidateArchive,
) -> float:
    """Return relative hypervolume gain using one shared normalization.

    The special cases are defined explicitly so the first non-empty archive has
    gain ``1.0`` and two empty archives have gain ``0.0``.
    """

    if not isinstance(previous, CandidateArchive) or not isinstance(
        current, CandidateArchive
    ):
        raise TypeError("previous and current must be CandidateArchive instances.")
    if not previous.sequences:
        return 1.0 if current.sequences else 0.0
    if not current.sequences:
        return -1.0

    previous_hv, current_hv = _shared_hypervolumes(previous, current)
    if previous_hv > 1e-12:
        return float((current_hv - previous_hv) / previous_hv)
    return 1.0 if current_hv > 1e-12 else 0.0


@dataclass(frozen=True)
class IterationStopDecision:
    """Decision made after one completed outer iteration cycle."""

    should_stop: bool
    reason: str | None
    stagnant_count: int
    metrics: dict[str, JsonMetric]


def assess_iteration_stop(
    *,
    completed_cycles: int,
    previous_monitor_target_fraction: float | None,
    current_monitor_target_fraction: float,
    archive_hypervolume_gain: float,
    final_candidate_count: int,
    vae_updated: bool,
    previous_stagnant_count: int,
    updated_vae_has_been_evaluated: bool = False,
    config: IterationStopConfig | None = None,
) -> IterationStopDecision:
    """Update stagnation state and decide whether outer iteration should stop."""

    config = config or IterationStopConfig()
    _require_integer("completed_cycles", completed_cycles, minimum=1)
    _require_fraction(
        "current_monitor_target_fraction",
        current_monitor_target_fraction,
    )
    if previous_monitor_target_fraction is not None:
        _require_fraction(
            "previous_monitor_target_fraction",
            previous_monitor_target_fraction,
        )
    if not math.isfinite(float(archive_hypervolume_gain)):
        raise ValueError("archive_hypervolume_gain must be finite.")
    _require_integer("final_candidate_count", final_candidate_count, minimum=0)
    _require_integer(
        "previous_stagnant_count", previous_stagnant_count, minimum=0
    )
    if not isinstance(vae_updated, bool):
        raise TypeError("vae_updated must be a bool.")
    if not isinstance(updated_vae_has_been_evaluated, bool):
        raise TypeError("updated_vae_has_been_evaluated must be a bool.")

    monitor_gain = (
        None
        if previous_monitor_target_fraction is None
        else float(
            current_monitor_target_fraction
            - previous_monitor_target_fraction
        )
    )
    monitor_improved = bool(
        monitor_gain is not None
        and monitor_gain + 1e-12
        >= config.min_monitor_target_fraction_gain
    )
    archive_improved = bool(
        archive_hypervolume_gain + 1e-12
        >= config.min_archive_hypervolume_gain
    )
    cycle_stagnant = bool(
        updated_vae_has_been_evaluated
        and monitor_gain is not None
        and not monitor_improved
        and not archive_improved
    )
    stagnant_count = int(previous_stagnant_count) + 1 if cycle_stagnant else 0

    reached_maximum = completed_cycles >= config.max_cycles
    enough_cycles = completed_cycles >= config.min_cycles
    enough_candidates = final_candidate_count >= config.min_final_candidates
    converged = bool(
        enough_cycles
        and enough_candidates
        and stagnant_count >= config.patience
    )
    if reached_maximum:
        reason = (
            "max_cycles_reached"
            if updated_vae_has_been_evaluated
            else "max_cycles_reached_without_vae_update"
        )
    elif converged:
        reason = "converged"
    else:
        reason = None

    metrics: dict[str, JsonMetric] = {
        "completed_cycles": int(completed_cycles),
        "previous_monitor_target_fraction": (
            None
            if previous_monitor_target_fraction is None
            else float(previous_monitor_target_fraction)
        ),
        "current_monitor_target_fraction": float(
            current_monitor_target_fraction
        ),
        "monitor_target_fraction_gain": monitor_gain,
        "archive_hypervolume_gain": float(archive_hypervolume_gain),
        "monitor_improved": monitor_improved,
        "archive_improved": archive_improved,
        "vae_updated": vae_updated,
        "updated_vae_has_been_evaluated": updated_vae_has_been_evaluated,
        "cycle_stagnant": cycle_stagnant,
        "stagnant_count": stagnant_count,
        "final_candidate_count": int(final_candidate_count),
        "enough_final_candidates": enough_candidates,
        "minimum_cycles_reached": enough_cycles,
        "maximum_cycles_reached": reached_maximum,
    }
    return IterationStopDecision(reason is not None, reason, stagnant_count, metrics)


def can_update_vae(
    completed_cycles: int,
    config: IterationStopConfig | None = None,
) -> bool:
    """Return whether a VAE update can be used by a later allowed cycle."""

    config = config or IterationStopConfig()
    _require_integer("completed_cycles", completed_cycles, minimum=1)
    return completed_cycles < config.max_cycles


__all__ = [
    "CandidateArchive",
    "IterationStopConfig",
    "IterationStopDecision",
    "assess_iteration_stop",
    "can_update_vae",
    "empty_candidate_archive",
    "merge_candidate_archive",
    "relative_archive_hypervolume_gain",
]
