"""Tests for native SoftPrompt-MCLAMP preprocessing and ranking."""

from __future__ import annotations

from versions.baseline.analysis.compare.methods.softprompt_mclamp.generator.pipeline import (
    clean_generated_sequences,
    rank_mcl_scores,
)


def test_clean_generated_sequences_applies_domain_and_uniqueness() -> None:
    rows, screened = clean_generated_sequences(
        ["  ACDEFGHIKL\n", "ACDEFGHIKL", "ACDXFGHIKL", "SHORT"],
        min_length=10,
        max_length=30,
    )

    assert screened == ["ACDEFGHIKL"]
    assert rows[0]["native_screened"] is True
    assert rows[1]["duplicate"] is True
    assert rows[2]["canonical"] is False
    assert rows[3]["length_in_range"] is False


def test_rank_mcl_scores_orders_descending_with_stable_ties() -> None:
    ranked = rank_mcl_scores(
        ["VVVVVVVVVV", "AAAAAAAAAA", "CCCCCCCCCC"],
        [0.8, 0.9, 0.9],
        [[0.1, 0.2, 0.7], [0.3, 0.3, 0.4], [0.2, 0.5, 0.3]],
    )

    assert [row["sequence"] for row in ranked] == [
        "AAAAAAAAAA",
        "CCCCCCCCCC",
        "VVVVVVVVVV",
    ]
    assert [row["native_rank"] for row in ranked] == [1, 2, 3]
