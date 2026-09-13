from __future__ import annotations

import numpy as np
import pytest

from ..evaluation.pareto import (
    equal_size_hypervolume,
    hypervolume_2d,
    nondominated_mask,
)


def test_nondominated_mask_and_hypervolume_for_known_front() -> None:
    objectives = np.asarray(
        [[1.0, 4.0], [2.0, 2.0], [3.0, 3.0], [4.0, 1.0]],
        dtype=np.float64,
    )

    assert nondominated_mask(objectives).tolist() == [True, True, False, True]
    assert hypervolume_2d(objectives, [5.0, 5.0]) == pytest.approx(11.0)


def test_equal_size_hypervolume_is_deterministic() -> None:
    objectives = np.asarray(
        [[0.1, 0.8], [0.3, 0.4], [0.6, 0.2], [0.5, 0.5]],
        dtype=np.float64,
    )

    first = equal_size_hypervolume(
        objectives,
        [1.0, 1.0],
        sample_size=2,
        repeats=20,
        seed=7,
    )
    second = equal_size_hypervolume(
        objectives,
        [1.0, 1.0],
        sample_size=2,
        repeats=20,
        seed=7,
    )
    assert first == second

