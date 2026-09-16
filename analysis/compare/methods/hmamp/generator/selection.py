"""Pareto ranking and distance-assisted knee selection for HMAMP outputs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ....evaluation.pareto import nondominated_mask


def pareto_ranks(objectives: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Return one-based nondominated-front ranks for minimized 2D objectives."""

    values = np.asarray(objectives, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("objectives must have shape [N, 2].")
    if not np.all(np.isfinite(values)):
        raise ValueError("objectives must contain only finite values.")
    ranks = np.zeros(len(values), dtype=np.int64)
    remaining = np.arange(len(values), dtype=np.int64)
    rank = 1
    while len(remaining):
        front_mask = nondominated_mask(values[remaining])
        if not np.any(front_mask):
            raise RuntimeError("Nondominated sorting produced an empty front.")
        ranks[remaining[front_mask]] = rank
        remaining = remaining[~front_mask]
        rank += 1
    return ranks


def _knee_index(values: np.ndarray, indices: np.ndarray) -> int:
    if len(indices) <= 2:
        return int(indices[0])
    order = np.argsort(values[indices, 0], kind="mergesort")
    sorted_indices = indices[order]
    points = values[sorted_indices]
    start = points[0]
    stop = points[-1]
    direction = stop - start
    denominator = float(np.linalg.norm(direction))
    if denominator == 0.0:
        return int(sorted_indices[0])
    offsets = points - start
    distances = np.abs(
        direction[0] * offsets[:, 1] - direction[1] * offsets[:, 0]
    ) / denominator
    return int(sorted_indices[int(np.argmax(distances))])


def knee_indices(
    objectives: Sequence[Sequence[float]] | np.ndarray,
    ranks: Sequence[int] | np.ndarray,
    *,
    front_count: int = 10,
) -> list[int]:
    """Select one deterministic distance-assisted knee from each leading front."""

    values = np.asarray(objectives, dtype=np.float64)
    rank_values = np.asarray(ranks, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("objectives must have shape [N, 2].")
    if rank_values.shape != (len(values),):
        raise ValueError("ranks must contain one value per objective row.")
    if front_count < 1:
        raise ValueError("front_count must be positive.")
    selected: list[int] = []
    for rank in range(1, min(front_count, int(rank_values.max(initial=0))) + 1):
        indices = np.flatnonzero(rank_values == rank)
        if len(indices):
            selected.append(_knee_index(values, indices))
    return selected


def comparison_order(
    objectives: Sequence[Sequence[float]] | np.ndarray,
    ranks: Sequence[int] | np.ndarray,
    *,
    ideal_point: tuple[float, float] = (-1.0, 0.0),
) -> np.ndarray:
    """Order all candidates by front rank and distance to HMAMP's ideal point."""

    values = np.asarray(objectives, dtype=np.float64)
    rank_values = np.asarray(ranks, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("objectives must have shape [N, 2].")
    if rank_values.shape != (len(values),):
        raise ValueError("ranks must contain one value per objective row.")
    ideal = np.asarray(ideal_point, dtype=np.float64)
    distances = np.linalg.norm(values - ideal[None, :], axis=1)
    source_order = np.arange(len(values), dtype=np.int64)
    return np.lexsort((source_order, distances, rank_values))


__all__ = ["comparison_order", "knee_indices", "pareto_ranks"]
