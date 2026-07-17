from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

from ..sequence.fasta_utils import AMINO_ACIDS, normalize_sequence


def audit_uniref(
    csv_path: str | Path,
    *,
    sequence_column: str = "sequence",
    sample_size: int = 100_000,
    seed: int = 7,
) -> dict[str, object]:
    """Stream a cropped UniRef table and report VAE-pretraining suitability."""

    path = Path(csv_path)
    standard = set(AMINO_ACIDS)
    rng = random.Random(seed)
    reservoir: list[str] = []
    lengths: Counter[int] = Counter()
    composition: Counter[str] = Counter()
    rows = valid = invalid = 0
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if sequence_column not in (reader.fieldnames or []):
            raise ValueError(f"Column {sequence_column!r} was not found in {path}.")
        for row in reader:
            rows += 1
            sequence = normalize_sequence(row[sequence_column])
            if not sequence or not set(sequence).issubset(standard):
                invalid += 1
                continue
            valid += 1
            lengths[len(sequence)] += 1
            composition.update(sequence)
            if len(reservoir) < sample_size:
                reservoir.append(sequence)
            else:
                index = rng.randrange(valid)
                if index < sample_size:
                    reservoir[index] = sequence

    if valid == 0:
        raise RuntimeError("No valid standard-amino-acid sequence was found.")
    quantiles: dict[str, int] = {}
    cumulative = 0
    targets = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
    for length in sorted(lengths):
        cumulative += lengths[length]
        for quantile in targets:
            key = f"q{int(quantile * 100):02d}"
            if key not in quantiles and cumulative >= valid * quantile:
                quantiles[key] = length

    low_complexity = 0
    for sequence in reservoir:
        counts = Counter(sequence)
        probabilities = [count / len(sequence) for count in counts.values()]
        entropy = (
            -sum(value * math.log(value) for value in probabilities)
            / math.log(min(len(sequence), len(AMINO_ACIDS)))
            if len(sequence) > 1
            else 0.0
        )
        if max(counts.values()) / len(sequence) > 0.50 or entropy < 0.50:
            low_complexity += 1
    residue_count = sum(composition.values())
    strict_count = sum(count for length, count in lengths.items() if 19 <= length <= 40)
    return {
        "path": str(path.resolve()),
        "rows": rows,
        "valid_standard_sequences": valid,
        "invalid_sequences": invalid,
        "valid_fraction": valid / rows,
        "length": {
            "minimum": min(lengths),
            "maximum": max(lengths),
            "mean": sum(length * count for length, count in lengths.items()) / valid,
            "quantiles": quantiles,
            "fraction_19_to_40": strict_count / valid,
        },
        "sample": {
            "size": len(reservoir),
            "unique_fraction": len(set(reservoir)) / max(len(reservoir), 1),
            "low_complexity_fraction": low_complexity / max(len(reservoir), 1),
            "seed": seed,
        },
        "amino_acid_frequency": {
            amino_acid: composition[amino_acid] / residue_count
            for amino_acid in AMINO_ACIDS
        },
        "recommendation": (
            "Suitable for short-fragment VAE pretraining after rejecting non-standard "
            "sequences; keep the current dataset rather than replacing it with full-length "
            "UniRef proteins."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit cropped UniRef VAE training data.")
    parser.add_argument("csv_path")
    parser.add_argument("--sequence-column", default="sequence")
    parser.add_argument("--sample-size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    report = audit_uniref(
        args.csv_path,
        sequence_column=args.sequence_column,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    payload = json.dumps(report, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
