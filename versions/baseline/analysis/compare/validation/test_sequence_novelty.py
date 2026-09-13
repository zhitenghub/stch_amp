"""Tests for reference-relative sequence novelty analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from versions.baseline.analysis.compare.results.sequence_novelty.analysis.run import (
    METHOD_ORDER,
    calculate_kmer_novelty,
    calculate_novelty,
    calculate_pairwise_similarity,
    _load_reference_sequences,
    summarize_novelty,
)


def test_exact_and_nearest_reference_matches_are_reported() -> None:
    candidates = [
        {"method": "OurMethod", "sequence": "ACDE"},
        {"method": "OurMethod", "sequence": "ACDF"},
    ]

    rows = calculate_novelty(
        candidates,
        ["ACDE", "AAAA"],
        batch_size=2,
        workers=1,
    )

    assert rows[0]["exact_reference_match"] is True
    assert rows[0]["nearest_reference_sequence"] == "ACDE"
    assert rows[0]["nearest_edit_distance"] == 0
    assert rows[1]["exact_reference_match"] is False
    assert rows[1]["nearest_reference_sequence"] == "ACDE"
    assert rows[1]["nearest_edit_distance"] == 1
    assert rows[1]["nearest_similarity_pct"] == pytest.approx(75.0)


def test_summary_separates_exact_and_close_nonexact_rates() -> None:
    rows = [
        {
            "method": "OurMethod",
            "sequence": "ACDE",
            "exact_reference_match": True,
            "nearest_similarity_pct": 100.0,
            "nearest_edit_distance": 0,
        }
        for _ in range(2)
    ]
    rows.extend(
        {
            "method": method,
            "sequence": f"{method}A",
            "exact_reference_match": False,
            "nearest_similarity_pct": 50.0,
            "nearest_edit_distance": 4,
        }
        for method in METHOD_ORDER
        if method != "OurMethod"
    )

    summaries = summarize_novelty(rows, close_similarity_pct=90.0)

    our_summary = summaries[0]
    assert our_summary["n_input"] == 2
    assert our_summary["n_unique"] == 1
    assert our_summary["duplicate_rate_pct"] == pytest.approx(50.0)
    assert our_summary["exact_match_rate_pct"] == pytest.approx(100.0)
    assert our_summary["close_nonexact_rate_pct"] == pytest.approx(0.0)


def test_kmer_novelty_reports_generated_fragments_absent_from_reference() -> None:
    candidates = [
        {"method": method, "sequence": "ABCDEF"}
        for method in METHOD_ORDER
    ]

    summaries = calculate_kmer_novelty(
        candidates,
        ["ABCDXY"],
        kmer_lengths=(4,),
    )

    our_summary = summaries[0]
    assert our_summary["n_unique_generated_kmers"] == 3
    assert our_summary["n_novel_generated_kmers"] == 2
    assert our_summary["novel_kmer_rate_pct"] == pytest.approx(66.66666666666667)


def test_pairwise_similarity_uses_reproducible_distinct_internal_pairs() -> None:
    candidates = [
        {"method": method, "sequence": sequence}
        for method in METHOD_ORDER
        for sequence in ("AAAA", "AAAB")
    ]

    values = calculate_pairwise_similarity(
        candidates,
        ["CCCC", "CCCD"],
        pairwise_samples=4,
        random_seed=17,
    )

    assert values["reference internal"] == [75.0, 75.0, 75.0, 75.0]
    assert values["OurMethod: generated internal"] == [75.0, 75.0, 75.0, 75.0]


def test_real_amp_and_dbaasp_references_reuse_physics_configuration(
    tmp_path: Path,
) -> None:
    dbaasp_path = tmp_path / "dbaasp.json"
    dbaasp_path.write_text(
        json.dumps(
            [
                {
                    "sequence": "ACDE",
                    "nterminal": None,
                    "cterminal": None,
                    "bonds": [],
                },
                {
                    "sequence": "WXYZ",
                    "nterminal": "MOD",
                    "cterminal": None,
                    "bonds": [],
                },
            ]
        ),
        encoding="utf-8",
    )
    fasta_path = tmp_path / "reference.fasta"
    fasta_path.write_text(">one\nACDE\n>two\nFGHI\n", encoding="utf-8")
    physics_config_path = tmp_path / "physics.json"
    physics_config_path.write_text(
        json.dumps(
            {
                "real_amp": {
                    "minimum_length": 4,
                    "maximum_length": 4,
                    "sources": [
                        {
                            "name": "DBAASP",
                            "format": "dbaasp_json",
                            "path": str(dbaasp_path),
                            "sequence_field": "sequence",
                            "snapshot_revision": "test",
                        },
                        {
                            "name": "FASTA",
                            "format": "fasta",
                            "path": str(fasta_path),
                            "snapshot_revision": "test",
                        },
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    config = {"physicochemical_config_path": str(physics_config_path)}

    dbaasp_label, dbaasp_sequences, dbaasp_metadata = _load_reference_sequences(
        config,
        root=tmp_path,
        reference_kind="dbaasp",
    )
    real_amp_label, real_amp_sequences, real_amp_metadata = _load_reference_sequences(
        config,
        root=tmp_path,
        reference_kind="real_amp",
    )

    assert dbaasp_label == "DBAASP"
    assert dbaasp_sequences == ["ACDE"]
    assert dbaasp_metadata["n_sequences"] == 1
    assert real_amp_label == "real-AMP"
    assert real_amp_sequences == ["ACDE", "FGHI"]
    assert real_amp_metadata["n_sequences"] == 2
