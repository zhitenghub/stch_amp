from __future__ import annotations

import pytest

from stch_amp.generation.progress import (
    IterationStopConfig,
    assess_iteration_stop,
)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"min_cycles": 0}, ValueError),
        ({"max_cycles": 2, "min_cycles": 3}, ValueError),
        ({"patience": 0}, ValueError),
        ({"monitor_sample_count": 0}, ValueError),
        ({"monitor_seed": -1}, ValueError),
        ({"min_tchebycheff_loss_decrease": -0.1}, ValueError),
        ({"min_final_candidates": 0}, ValueError),
        ({"max_cycles": 20.0}, TypeError),
    ],
)
def test_stop_config_rejects_invalid_values(overrides, error):
    with pytest.raises(error):
        IterationStopConfig(**overrides)


def test_stop_config_has_expected_defaults():
    assert IterationStopConfig() == IterationStopConfig(
        min_cycles=3,
        max_cycles=20,
        patience=3,
        monitor_sample_count=1024,
        monitor_seed=31,
        min_tchebycheff_loss_decrease=0.002,
        min_final_candidates=1,
    )


def _decision(
    *,
    completed_cycles: int,
    previous_stagnant_count: int,
    previous_loss: float | None = 0.50,
    current_loss: float = 0.50,
    final_candidate_count: int = 1,
    config: IterationStopConfig | None = None,
):
    return assess_iteration_stop(
        completed_cycles=completed_cycles,
        previous_tchebycheff_loss=previous_loss,
        current_tchebycheff_loss=current_loss,
        final_candidate_count=final_candidate_count,
        previous_stagnant_count=previous_stagnant_count,
        config=config or IterationStopConfig(),
    )


def test_three_stagnant_cycles_are_required_before_normal_stop():
    first = _decision(completed_cycles=2, previous_stagnant_count=0)
    second = _decision(completed_cycles=3, previous_stagnant_count=1)
    third = _decision(completed_cycles=4, previous_stagnant_count=2)

    assert not first.should_stop and first.stagnant_count == 1
    assert not second.should_stop and second.stagnant_count == 2
    assert third.should_stop
    assert third.reason == "converged"
    assert third.stagnant_count == 3


def test_tchebycheff_improvement_resets_stagnant_count():
    decision = _decision(
        completed_cycles=4,
        previous_stagnant_count=2,
        current_loss=0.498,
    )

    assert not decision.should_stop
    assert decision.stagnant_count == 0
    assert not decision.metrics["cycle_stagnant"]


def test_first_monitor_measurement_cannot_be_counted_as_stagnant():
    decision = _decision(
        completed_cycles=1,
        previous_stagnant_count=2,
        previous_loss=None,
    )

    assert not decision.should_stop
    assert decision.stagnant_count == 0


def test_normal_stop_requires_minimum_cycle_and_candidate_counts():
    config = IterationStopConfig(min_final_candidates=2)
    too_early = _decision(
        completed_cycles=2,
        previous_stagnant_count=2,
        final_candidate_count=2,
        config=config,
    )
    too_few_candidates = _decision(
        completed_cycles=4,
        previous_stagnant_count=2,
        final_candidate_count=1,
        config=config,
    )

    assert not too_early.should_stop
    assert not too_few_candidates.should_stop


def test_maximum_cycle_stops_regardless_of_progress_or_candidate_count():
    decision = _decision(
        completed_cycles=20,
        previous_stagnant_count=0,
        current_loss=0.20,
        final_candidate_count=0,
    )

    assert decision.should_stop
    assert decision.reason == "max_cycles_reached"


@pytest.mark.parametrize("updates,expected", [(9, False), (10, True)])
def test_stagnation_waits_for_ten_effective_updates(updates, expected):
    decision = assess_iteration_stop(
        completed_cycles=20, previous_tchebycheff_loss=0.5,
        current_tchebycheff_loss=0.5, final_candidate_count=1000,
        previous_stagnant_count=4, effective_update_count=updates,
        config=IterationStopConfig(min_cycles=11, max_cycles=60, patience=5),
    )
    assert decision.should_stop is expected
