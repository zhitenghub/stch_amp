from __future__ import annotations

import numpy as np
import pytest

from amp_iterative_gen.sequence.similarity_groups import (
    kmer_jaccard_groups,
    merge_group_labels,
)


def test_similarity_groups_include_transitive_neighbors():
    grouping = kmer_jaccard_groups(
        ["AAAA", "AAAAC", "AAACC", "VVVV"],
        kmer_size=2,
        jaccard_threshold=0.5,
    )

    assert grouping.labels[0] == grouping.labels[1] == grouping.labels[2]
    assert grouping.labels[3] != grouping.labels[0]
    assert grouping.group_count == 2


def test_latent_origins_merge_otherwise_separate_similarity_groups():
    merged = merge_group_labels(
        np.asarray([0, 1, 2, 3]),
        ["same-z", None, "same-z", None],
    )

    assert merged[0] == merged[2]
    assert merged[1] != merged[0]
    assert merged[3] != merged[0]


@pytest.mark.parametrize(
    ("kmer_size", "threshold"),
    [(0, 0.5), (2, 0.0), (2, 1.1)],
)
def test_similarity_grouping_rejects_invalid_settings(kmer_size, threshold):
    with pytest.raises(ValueError):
        kmer_jaccard_groups(
            ["ACDE", "FGHI"],
            kmer_size=kmer_size,
            jaccard_threshold=threshold,
        )
