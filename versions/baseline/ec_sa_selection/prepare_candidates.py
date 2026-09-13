"""Prepare the per-cycle retained candidate archive without final property audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "outputs/experiment_16/generation/all_candidates.csv"
ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWY")


def prepare(source: Path, output: Path, expected_count: int = 16670) -> dict:
    """Check sequence/length validity and deduplicate; preserve rejected row reasons."""
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"sequence", "length"}.issubset(reader.fieldnames or []):
            raise ValueError("Input requires sequence and length columns")
        rows = list(reader)
    if not rows or (expected_count and len(rows) != expected_count):
        raise ValueError(f"Expected {expected_count} input rows, found {len(rows)}")
    unique = {}
    provenance, invalid = [], []
    for line, row in enumerate(rows, start=2):
        seq = row["sequence"]
        reason = ""
        if not seq or set(seq) - ALPHABET:
            reason = "empty or noncanonical uppercase sequence"
        try:
            if float(row["length"]) != len(seq):
                reason = "declared length mismatch"
        except ValueError:
            reason = "invalid declared length"
        if reason:
            invalid.append([line, seq, reason])
            continue
        if seq not in unique:
            unique[seq] = len(unique) + 1
        provenance.append([unique[seq], line, row.get("source_cycle", "")])
    if not unique:
        raise ValueError("No valid sequences")
    output.mkdir(parents=True, exist_ok=False)
    tables = [
        ("candidates.csv", ["sequence", "length"], [[s, len(s)] for s in unique]),
        ("provenance.csv", ["candidate_id", "source_line", "source_cycle"], provenance),
        ("invalid_rows.csv", ["source_line", "sequence", "reason"], invalid),
    ]
    for name, header, data in tables:
        with (output / name).open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(data)
    with (output / "candidates.fasta").open("x", encoding="utf-8") as handle:
        for sequence, index in unique.items():
            handle.write(f">candidate_{index:06d}\n{sequence}\n")
    metadata = {
        "status": "complete", "input": str(source.resolve()),
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_count": len(rows), "valid_unique_count": len(unique),
        "invalid_count": len(invalid), "duplicates_removed": len(provenance) - len(unique),
        "boundary": "Per-cycle retained archive; no subsequent internal MIC/HC50 or independent-audit gate",
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=ROOT / "candidate_pool")
    parser.add_argument("--expected-count", type=int, default=16670)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.expected_count), indent=2))
