"""Import the main project's native final candidates without re-filtering."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

from ....configuration import write_json


def _check_output(path: Path, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")


def import_final_sequences(
    source_csv: Path,
    output_dir: Path,
    *,
    method: str,
    final_count: int,
    ranking_column: str,
    overwrite: bool,
) -> int:
    """Copy the source result and write a ranked, sequence-only comparison set."""

    if not source_csv.is_file():
        raise FileNotFoundError(f"Main-project final candidates not found: {source_csv}")
    if final_count < 1:
        raise ValueError("final_count must be positive.")
    if not ranking_column.strip():
        raise ValueError("ranking_column must not be empty.")
    original_path = output_dir / "original_output.csv"
    final_path = output_dir / "final_sequences.csv"
    metadata_path = output_dir / "metadata.json"
    for path in (original_path, final_path, metadata_path):
        _check_output(path, overwrite=overwrite)
    with source_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if "sequence" not in fieldnames:
            raise ValueError(f"{source_csv} is missing required column 'sequence'.")
        if ranking_column not in fieldnames:
            raise ValueError(
                f"{source_csv} is missing ranking column {ranking_column!r}."
            )
        rows = list(reader)
    if len(rows) < final_count:
        raise ValueError(
            f"{source_csv} contains {len(rows)} candidates; "
            f"at least {final_count} are required."
        )
    try:
        ranked = sorted(rows, key=lambda row: float(row[ranking_column]))
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{source_csv} contains a non-numeric {ranking_column!r} value."
        ) from error
    selected = ranked[:final_count]
    sequences = [str(row["sequence"]).strip().upper() for row in selected]
    if not all(sequences):
        raise ValueError(f"No final candidates were found in {source_csv}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_csv, original_path)
    with final_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sequence"])
        writer.writeheader()
        writer.writerows({"sequence": sequence} for sequence in sequences)
    write_json(
        metadata_path,
        {
            "method": method,
            "source_csv": str(source_csv),
            "native_final_definition": (
                "The main pipeline's final_candidates.csv after its own primary "
                "and independent-audit screening, ranked by its native smooth "
                "Tchebycheff score for the fixed-size comparison cohort."
            ),
            "source_sequence_count": len(rows),
            "comparison_sequence_count": len(sequences),
            "ranking_column": ranking_column,
            "ranking_direction": "ascending",
            "common_evaluation_applied_during_import": False,
        },
        overwrite=overwrite,
    )
    return len(sequences)


__all__ = ["import_final_sequences"]
