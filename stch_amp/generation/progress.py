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


@dataclass(frozen=True)
class IterationStopConfig:
    """Stopping settings based on fixed-sample property loss."""

    min_cycles: int = 3
    max_cycles: int = 20
    patience: int = 3
    monitor_sample_count: int = 1024
    monitor_seed: int = 31
    min_tchebycheff_loss_decrease: float = 0.002
    min_final_candidates: int = 1
    monitor_mode: str = "legacy"
    monitor_queue_path: str | None = None

    def __post_init__(self) -> None:
        if self.monitor_mode not in {"legacy", "whole_batch"}:
            raise ValueError("monitor_mode must be legacy or whole_batch.")
        _integer("min_cycles", self.min_cycles, minimum=1)
        _integer("max_cycles", self.max_cycles, minimum=1)
        if self.max_cycles < self.min_cycles:
            raise ValueError("max_cycles must be at least min_cycles.")
        _integer("patience", self.patience, minimum=1)
        _integer("monitor_sample_count", self.monitor_sample_count, minimum=1)
        _integer("monitor_seed", self.monitor_seed, minimum=0)
        _integer("min_final_candidates", self.min_final_candidates, minimum=1)
        value = float(self.min_tchebycheff_loss_decrease)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                "min_tchebycheff_loss_decrease must be finite and non-negative."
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
    previous_tchebycheff_loss: float | None,
    current_tchebycheff_loss: float,
    final_candidate_count: int,
    previous_stagnant_count: int,
    config: IterationStopConfig,
    effective_update_count: int | None = None,
) -> IterationStopDecision:
    """Update patience after evaluating a fixed latent monitor sample."""

    _integer("completed_cycles", completed_cycles, minimum=1)
    if effective_update_count is not None:
        _integer("effective_update_count", effective_update_count, minimum=0)
    if not math.isfinite(float(current_tchebycheff_loss)):
        raise ValueError("current_tchebycheff_loss must be finite.")
    if previous_tchebycheff_loss is not None and not math.isfinite(
        float(previous_tchebycheff_loss)
    ):
        raise ValueError("previous_tchebycheff_loss must be finite.")
    _integer("final_candidate_count", final_candidate_count, minimum=0)
    _integer("previous_stagnant_count", previous_stagnant_count, minimum=0)

    loss_decrease = (
        None
        if previous_tchebycheff_loss is None
        else previous_tchebycheff_loss - current_tchebycheff_loss
    )
    loss_improved = bool(
        loss_decrease is not None
        and loss_decrease + 1e-12
        >= config.min_tchebycheff_loss_decrease
    )
    stagnant = bool(
        loss_decrease is not None
        and not loss_improved
    )
    stagnant_count = previous_stagnant_count + 1 if stagnant else 0
    maximum_reached = completed_cycles >= config.max_cycles
    converged = bool(
        completed_cycles >= config.min_cycles
        and (effective_update_count is None or effective_update_count >= config.min_cycles - 1)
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
            "effective_update_count": effective_update_count,
            "current_tchebycheff_loss": current_tchebycheff_loss,
            "tchebycheff_loss_decrease": loss_decrease,
            "minimum_tchebycheff_loss_decrease": (
                config.min_tchebycheff_loss_decrease
            ),
            "tchebycheff_loss_improved": loss_improved,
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
