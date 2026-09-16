"""Tests for fixed-size main-project comparison cohort import."""

from __future__ import annotations

import csv

from versions.baseline.analysis.compare.methods.our_method.generator.import_final_sequences import (
    import_final_sequences,
)


def test_import_uses_native_tchebycheff_order_and_preserves_source(tmp_path) -> None:
    source = tmp_path / "source.csv"
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("sequence", "tchebycheff_score"),
        )
        writer.writeheader()
        writer.writerows(
            (
                {"sequence": "AAAA", "tchebycheff_score": 0.3},
                {"sequence": "CCCC", "tchebycheff_score": 0.1},
                {"sequence": "DDDD", "tchebycheff_score": 0.2},
            )
        )

    output_dir = tmp_path / "output"
    count = import_final_sequences(
        source,
        output_dir,
        method="OurMethod",
        final_count=2,
        ranking_column="tchebycheff_score",
        overwrite=False,
    )

    with (output_dir / "final_sequences.csv").open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:
        sequences = [row["sequence"] for row in csv.DictReader(handle)]
    with (output_dir / "original_output.csv").open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:
        original_rows = list(csv.DictReader(handle))

    assert count == 2
    assert sequences == ["CCCC", "DDDD"]
    assert len(original_rows) == 3
