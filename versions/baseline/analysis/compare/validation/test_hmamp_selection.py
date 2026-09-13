"""Tests for HMAMP post-generation Pareto and knee selection."""

from __future__ import annotations

import numpy as np

from versions.baseline.analysis.compare.methods.hmamp.generator.selection import (
    comparison_order,
    knee_indices,
    pareto_ranks,
)


def test_pareto_ranks_assign_successive_fronts() -> None:
    objectives = np.asarray(
        [[0.0, 3.0], [1.0, 2.0], [2.0, 1.0], [1.5, 2.5], [3.0, 3.0]]
    )

    ranks = pareto_ranks(objectives)

    assert ranks.tolist() == [1, 1, 1, 2, 3]


def test_knee_selection_returns_one_candidate_per_front() -> None:
    objectives = np.asarray(
        [[0.0, 3.0], [1.0, 1.0], [3.0, 0.0], [1.5, 2.5], [2.5, 1.5]]
    )
    ranks = np.asarray([1, 1, 1, 2, 2])

    selected = knee_indices(objectives, ranks, front_count=2)

    assert selected == [1, 3]


def test_comparison_order_prioritizes_front_then_ideal_distance() -> None:
    objectives = np.asarray([[-0.5, 0.1], [-0.9, 0.0], [-1.0, 0.0]])
    ranks = np.asarray([1, 2, 1])

    order = comparison_order(objectives, ranks)

    assert order.tolist() == [2, 0, 1]
