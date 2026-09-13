"""Post-hoc two-objective Pareto and hypervolume metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _objective_array(objectives: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    values = np.asarray(objectives, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("objectives must have shape [N, 2].")
    if not np.all(np.isfinite(values)):
        raise ValueError("objectives must contain only finite values.")
    return values


def nondominated_mask(
    objectives: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Return the non-dominated mask for two minimized objectives."""

    values = _objective_array(objectives)
    mask = np.zeros(len(values), dtype=bool)
    if not len(values):
        return mask
    order = np.lexsort((values[:, 1], values[:, 0]))
    best_previous_y = np.inf
    start = 0
    while start < len(order):
        stop = start + 1
        x_value = values[order[start], 0]
        while stop < len(order) and values[order[stop], 0] == x_value:
            stop += 1
        group = order[start:stop]
        group_min_y = float(np.min(values[group, 1]))
        if group_min_y < best_previous_y:
            mask[group[values[group, 1] == group_min_y]] = True
        best_previous_y = min(best_previous_y, group_min_y)
        start = stop
    return mask


def hypervolume_2d(
    objectives: Sequence[Sequence[float]] | np.ndarray,
    reference: Sequence[float],
) -> float:
    """Calculate dominated area for two minimized objectives."""

    values = _objective_array(objectives)
    ref = np.asarray(reference, dtype=np.float64)
    if ref.shape != (2,) or not np.all(np.isfinite(ref)):
        raise ValueError("reference must contain two finite values.")
    inside = np.all(values <= ref[None, :], axis=1)
    eligible = values[inside]
    if not len(eligible):
        return 0.0
    front = eligible[nondominated_mask(eligible)]
    front = np.unique(front, axis=0)
    front = front[np.argsort(front[:, 0], kind="mergesort")]
    area = 0.0
    previous_y = float(ref[1])
    for x_value, y_value in front:
        if y_value >= previous_y:
            continue
        area += (float(ref[0]) - float(x_value)) * (
            previous_y - float(y_value)
        )
        previous_y = float(y_value)
    return float(area)


def equal_size_hypervolume(
    objectives: Sequence[Sequence[float]] | np.ndarray,
    reference: Sequence[float],
    *,
    sample_size: int,
    repeats: int,
    seed: int,
) -> float | None:
    """Return mean HV across deterministic equal-size subsamples."""

    values = _objective_array(objectives)
    if sample_size < 1 or repeats < 1:
        raise ValueError("sample_size and repeats must be positive.")
    if len(values) < sample_size:
        return None
    if len(values) == sample_size:
        return hypervolume_2d(values, reference)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(repeats):
        indices = rng.choice(len(values), size=sample_size, replace=False)
        estimates.append(hypervolume_2d(values[indices], reference))
    return float(np.mean(estimates))


__all__ = ["equal_size_hypervolume", "hypervolume_2d", "nondominated_mask"]

