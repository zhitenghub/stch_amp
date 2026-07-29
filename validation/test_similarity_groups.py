from __future__ import annotations

import pytest

from amp_iterative_gen.sequence.similarity_groups import (
    kmer_jaccard_groups,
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
