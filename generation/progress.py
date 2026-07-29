"""Decide when the outer VAE iteration has stopped improving."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral


def _integer(name: str, value: int, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    if int(value) < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")


def _fraction(name: str, value: float) -> None:
    if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1].")


@dataclass(frozen=True)
class IterationStopConfig:
    """Stopping settings based on fixed decoder samples."""

    min_cycles: int = 3
    max_cycles: int = 15
    patience: int = 3
    monitor_sample_count: int = 256
    monitor_seed: int = 31
    min_target_fraction_gain: float = 0.01
    min_tchebycheff_score_gain: float = 0.01
    min_final_candidates: int = 1

    def __post_init__(self) -> None:
        _integer("min_cycles", self.min_cycles, minimum=1)
        _integer("max_cycles", self.max_cycles, minimum=1)
        if self.max_cycles < self.min_cycles:
            raise ValueError("max_cycles must be at least min_cycles.")
        _integer("patience", self.patience, minimum=1)
        _integer("monitor_sample_count", self.monitor_sample_count, minimum=1)
        _integer("monitor_seed", self.monitor_seed, minimum=0)
        _integer("min_final_candidates", self.min_final_candidates, minimum=1)
        _fraction("min_target_fraction_gain", self.min_target_fraction_gain)
        value = float(self.min_tchebycheff_score_gain)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                "min_tchebycheff_score_gain must be finite and non-negative."
            )


@dataclass(frozen=True)
class IterationStopDecision:
    should_stop: bool
    reason: str | None
    stagnant_count: int
    metrics: dict[str, object]


def assess_iteration_stop(
    *,
    completed_cycles: int,
    previous_target_fraction: float | None,
    current_target_fraction: float,
    previous_tchebycheff_score: float | None,
    current_tchebycheff_score: float,
    final_candidate_count: int,
    previous_stagnant_count: int,
    updated_vae_has_been_evaluated: bool,
    config: IterationStopConfig,
) -> IterationStopDecision:
    """Update patience after evaluating a fixed latent monitor sample."""

    _integer("completed_cycles", completed_cycles, minimum=1)
    _fraction("current_target_fraction", current_target_fraction)
    if previous_target_fraction is not None:
        _fraction("previous_target_fraction", previous_target_fraction)
    if not math.isfinite(float(current_tchebycheff_score)):
        raise ValueError("current_tchebycheff_score must be finite.")
    if previous_tchebycheff_score is not None and not math.isfinite(
        float(previous_tchebycheff_score)
    ):
        raise ValueError("previous_tchebycheff_score must be finite.")
    _integer("final_candidate_count", final_candidate_count, minimum=0)
    _integer("previous_stagnant_count", previous_stagnant_count, minimum=0)

    target_gain = (
        None
        if previous_target_fraction is None
        else current_target_fraction - previous_target_fraction
    )
    score_gain = (
        None
        if previous_tchebycheff_score is None
        else previous_tchebycheff_score - current_tchebycheff_score
    )
    target_improved = bool(
        target_gain is not None
        and target_gain + 1e-12 >= config.min_target_fraction_gain
    )
    score_improved = bool(
        score_gain is not None
        and score_gain + 1e-12 >= config.min_tchebycheff_score_gain
    )
    stagnant = bool(
        updated_vae_has_been_evaluated
        and target_gain is not None
        and score_gain is not None
        and not target_improved
        and not score_improved
    )
    stagnant_count = previous_stagnant_count + 1 if stagnant else 0
    maximum_reached = completed_cycles >= config.max_cycles
    converged = bool(
        completed_cycles >= config.min_cycles
        and final_candidate_count >= config.min_final_candidates
        and stagnant_count >= config.patience
    )
    reason = (
        "max_cycles_reached"
        if maximum_reached
        else "converged"
        if converged
        else None
    )
    return IterationStopDecision(
        reason is not None,
        reason,
        stagnant_count,
        {
            "completed_cycles": completed_cycles,
            "current_target_fraction": current_target_fraction,
            "target_fraction_gain": target_gain,
            "current_tchebycheff_score": current_tchebycheff_score,
            "tchebycheff_score_gain": score_gain,
            "target_fraction_improved": target_improved,
            "tchebycheff_score_improved": score_improved,
            "cycle_stagnant": stagnant,
            "stagnant_count": stagnant_count,
            "final_candidate_count": final_candidate_count,
            "minimum_cycles_reached": completed_cycles >= config.min_cycles,
            "maximum_cycles_reached": maximum_reached,
        },
    )


__all__ = [
    "IterationStopConfig",
    "IterationStopDecision",
    "assess_iteration_stop",
]
