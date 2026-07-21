"""Sequence-similarity groups used for leakage-resistant data splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class SimilarityGrouping:
    """Connected components induced by a k-mer Jaccard threshold."""

    labels: np.ndarray
    candidate_pairs: int
    group_count: int
    max_group_size: int

    def __post_init__(self) -> None:
        labels = np.asarray(self.labels, dtype=np.int32).copy()
        if labels.ndim != 1:
            raise ValueError("labels must be a one-dimensional array.")
        labels.setflags(write=False)
        object.__setattr__(self, "labels", labels)


def kmer_signature(sequence: str, size: int) -> frozenset[str]:
    """Return the unique contiguous amino-acid k-mers in one sequence."""

    if size < 1:
        raise ValueError("k-mer size must be positive.")
    if len(sequence) < size:
        return frozenset((sequence,))
    return frozenset(
        sequence[index : index + size]
        for index in range(len(sequence) - size + 1)
    )


def _find(parent: list[int], index: int) -> int:
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def _union(parent: list[int], rank: list[int], left: int, right: int) -> None:
    left_root = _find(parent, left)
    right_root = _find(parent, right)
    if left_root == right_root:
        return
    if rank[left_root] < rank[right_root]:
        left_root, right_root = right_root, left_root
    parent[right_root] = left_root
    if rank[left_root] == rank[right_root]:
        rank[left_root] += 1


def _compact_labels(parent: list[int]) -> np.ndarray:
    root_to_label: dict[int, int] = {}
    labels = np.empty(len(parent), dtype=np.int32)
    for index in range(len(parent)):
        root = _find(parent, index)
        labels[index] = root_to_label.setdefault(root, len(root_to_label))
    return labels


def kmer_jaccard_groups(
    sequences: Sequence[str],
    *,
    kmer_size: int,
    jaccard_threshold: float,
) -> SimilarityGrouping:
    """Group every threshold-similar pair into the same connected component.

    The inverted k-mer index avoids comparing pairs that have zero overlap.  A
    connected-component split is deliberately conservative: if A resembles B
    and B resembles C, all three remain in one data partition even when A and C
    are less similar to each other.
    """

    if kmer_size < 1:
        raise ValueError("kmer_size must be positive.")
    if not 0.0 < jaccard_threshold <= 1.0:
        raise ValueError("jaccard_threshold must be in (0, 1].")
    count = len(sequences)
    if count == 0:
        return SimilarityGrouping(np.empty(0, dtype=np.int32), 0, 0, 0)

    parent = list(range(count))
    rank = [0] * count
    signatures: list[frozenset[str]] = []
    inverted_index: dict[str, list[int]] = {}
    candidate_pairs = 0
    for index, sequence in enumerate(sequences):
        signature = kmer_signature(str(sequence), kmer_size)
        candidates: set[int] = set()
        for kmer in signature:
            candidates.update(inverted_index.get(kmer, ()))
        candidate_pairs += len(candidates)
        for candidate in candidates:
            other = signatures[candidate]
            union_size = len(signature | other)
            similarity = len(signature & other) / max(union_size, 1)
            if similarity >= jaccard_threshold:
                _union(parent, rank, index, candidate)
        signatures.append(signature)
        for kmer in signature:
            inverted_index.setdefault(kmer, []).append(index)

    labels = _compact_labels(parent)
    sizes = np.bincount(labels)
    return SimilarityGrouping(
        labels=labels,
        candidate_pairs=candidate_pairs,
        group_count=int(len(sizes)),
        max_group_size=int(sizes.max(initial=0)),
    )


def merge_group_labels(
    primary_labels: Sequence[int] | np.ndarray,
    secondary_ids: Sequence[str | None],
) -> np.ndarray:
    """Merge primary groups that share one non-empty secondary identifier."""

    labels = np.asarray(primary_labels, dtype=np.int64)
    if labels.ndim != 1 or len(labels) != len(secondary_ids):
        raise ValueError("primary_labels and secondary_ids must align.")
    parent = list(range(len(labels)))
    rank = [0] * len(labels)
    first_by_group: dict[int, int] = {}
    first_by_secondary: dict[str, int] = {}
    for index, (label, secondary) in enumerate(zip(labels, secondary_ids)):
        group_first = first_by_group.setdefault(int(label), index)
        _union(parent, rank, index, group_first)
        if secondary:
            secondary_first = first_by_secondary.setdefault(str(secondary), index)
            _union(parent, rank, index, secondary_first)
    return _compact_labels(parent)


__all__ = [
    "SimilarityGrouping",
    "kmer_jaccard_groups",
    "kmer_signature",
    "merge_group_labels",
]
