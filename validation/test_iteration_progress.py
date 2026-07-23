from __future__ import annotations

import numpy as np
import pytest

from amp_iterative_gen.nsga2.iteration_progress import (
    CandidateArchive,
    IterationStopConfig,
    assess_iteration_stop,
    can_update_vae,
    empty_candidate_archive,
    relative_archive_hypervolume_gain,
)


def _archive(
    sequences: tuple[str, ...],
    objectives: list[list[float]],
) -> CandidateArchive:
    return CandidateArchive(
        sequences,
        np.asarray(objectives, dtype=float).reshape((-1, 2)),
        tuple({"sequence": sequence} for sequence in sequences),
    )


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"min_cycles": 0}, ValueError),
        ({"max_cycles": 2, "min_cycles": 3}, ValueError),
        ({"patience": 0}, ValueError),
        ({"monitor_sample_count": 0}, ValueError),
        ({"monitor_seed": -1}, ValueError),
        ({"min_monitor_target_fraction_gain": 1.1}, ValueError),
        ({"min_archive_hypervolume_gain": -0.1}, ValueError),
        ({"min_final_candidates": 0}, ValueError),
        ({"max_cycles": 10.0}, TypeError),
    ],
)
def test_stop_config_rejects_invalid_values(overrides, error):
    with pytest.raises(error):
        IterationStopConfig(**overrides)


def test_stop_config_has_expected_defaults():
    assert IterationStopConfig() == IterationStopConfig(
        min_cycles=3,
        max_cycles=10,
        patience=3,
        monitor_sample_count=256,
        monitor_seed=31,
        min_monitor_target_fraction_gain=0.01,
        min_archive_hypervolume_gain=0.01,
        min_final_candidates=12,
    )


def test_archive_merge_deduplicates_and_keeps_only_non_dominated_candidates():
    initial = _archive(("BBBB",), [[1.0, 1.0]])

    merged = initial.merge(
        ("BBBB", "CCCC", "AAAA"),
        np.asarray(
            [
                [0.0, 0.0],  # Duplicate: the prior archive entry wins.
                [2.0, 2.0],  # Dominated by BBBB.
                [0.5, 1.5],  # Trades off against BBBB.
            ]
        ),
        ("duplicate", "dominated", "tradeoff"),
    )

    assert merged.sequences == ("AAAA", "BBBB")
    assert merged.objectives.tolist() == [[0.5, 1.5], [1.0, 1.0]]
    assert merged.records == ("tradeoff", {"sequence": "BBBB"})
    assert not merged.objectives.flags.writeable


def test_empty_archive_and_empty_merge_have_shape_n_by_two():
    archive = empty_candidate_archive()

    merged = archive.merge((), np.empty((0, 2)), ())

    assert merged.sequences == ()
    assert merged.objectives.shape == (0, 2)
    assert merged.records == ()


def test_archive_validates_alignment_uniqueness_and_finite_values():
    with pytest.raises(ValueError, match="unique"):
        _archive(("AAAA", "AAAA"), [[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="one value"):
        CandidateArchive(("AAAA",), np.zeros((1, 2)), ())
    with pytest.raises(ValueError, match="non-finite"):
        _archive(("AAAA",), [[np.nan, 0.0]])


def test_archive_hypervolume_gain_handles_empty_archives():
    empty = CandidateArchive.empty()
    nonempty = _archive(("AAAA",), [[1.0, 1.0]])

    assert relative_archive_hypervolume_gain(empty, empty) == pytest.approx(0.0)
    assert relative_archive_hypervolume_gain(empty, nonempty) == pytest.approx(1.0)


def test_archive_hypervolume_uses_shared_normalization_and_detects_improvement():
    previous = _archive(("OLD",), [[1.0, 1.0]])
    current = _archive(("NEW",), [[0.0, 0.0]])

    assert relative_archive_hypervolume_gain(previous, current) > 0.01
    assert relative_archive_hypervolume_gain(previous, previous) == pytest.approx(
        0.0
    )


def _decision(
    *,
    completed_cycles: int,
    previous_stagnant_count: int,
    previous_monitor: float | None = 0.2,
    current_monitor: float = 0.2,
    archive_gain: float = 0.0,
    final_candidate_count: int = 12,
    vae_updated: bool = False,
    updated_vae_has_been_evaluated: bool = True,
    config: IterationStopConfig | None = None,
):
    return assess_iteration_stop(
        completed_cycles=completed_cycles,
        previous_monitor_target_fraction=previous_monitor,
        current_monitor_target_fraction=current_monitor,
        archive_hypervolume_gain=archive_gain,
        final_candidate_count=final_candidate_count,
        vae_updated=vae_updated,
        updated_vae_has_been_evaluated=updated_vae_has_been_evaluated,
        previous_stagnant_count=previous_stagnant_count,
        config=config,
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


@pytest.mark.parametrize(
    ("current_monitor", "archive_gain"),
    [
        (0.21, 0.0),
        (0.2, 0.01),
    ],
)
def test_measured_improvement_resets_stagnant_count(
    current_monitor,
    archive_gain,
):
    decision = _decision(
        completed_cycles=4,
        previous_stagnant_count=2,
        current_monitor=current_monitor,
        archive_gain=archive_gain,
    )

    assert not decision.should_stop
    assert decision.stagnant_count == 0
    assert not decision.metrics["cycle_stagnant"]


def test_vae_update_does_not_hide_measured_stagnation():
    decision = _decision(
        completed_cycles=4,
        previous_stagnant_count=2,
        vae_updated=True,
    )

    assert decision.should_stop
    assert decision.stagnant_count == 3
    assert decision.metrics["vae_updated"] is True
    assert decision.metrics["cycle_stagnant"] is True


def test_stagnation_is_not_counted_before_first_successful_vae_update():
    decision = _decision(
        completed_cycles=4,
        previous_stagnant_count=2,
        updated_vae_has_been_evaluated=False,
    )

    assert not decision.should_stop
    assert decision.stagnant_count == 0
    assert decision.metrics["cycle_stagnant"] is False


def test_first_monitor_measurement_cannot_be_counted_as_stagnant():
    decision = _decision(
        completed_cycles=1,
        previous_stagnant_count=2,
        previous_monitor=None,
    )

    assert not decision.should_stop
    assert decision.stagnant_count == 0


def test_normal_stop_requires_minimum_cycle_and_candidate_counts():
    too_early = _decision(completed_cycles=2, previous_stagnant_count=2)
    too_few_candidates = _decision(
        completed_cycles=4,
        previous_stagnant_count=2,
        final_candidate_count=11,
    )

    assert not too_early.should_stop
    assert not too_few_candidates.should_stop


def test_maximum_cycle_stops_regardless_of_progress_or_candidate_count():
    decision = _decision(
        completed_cycles=10,
        previous_stagnant_count=0,
        current_monitor=0.4,
        archive_gain=1.0,
        final_candidate_count=0,
        vae_updated=True,
    )

    assert decision.should_stop
    assert decision.reason == "max_cycles_reached"


def test_maximum_cycle_reports_when_vae_was_never_updated():
    decision = _decision(
        completed_cycles=10,
        previous_stagnant_count=0,
        updated_vae_has_been_evaluated=False,
    )

    assert decision.should_stop
    assert decision.reason == "max_cycles_reached_without_vae_update"


def test_vae_cannot_be_updated_on_or_after_last_allowed_cycle():
    config = IterationStopConfig(max_cycles=10)

    assert can_update_vae(9, config)
    assert not can_update_vae(10, config)
    assert not can_update_vae(11, config)
