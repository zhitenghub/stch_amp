"""Generate the native final set for a no-learning random baseline."""

from __future__ import annotations

import csv
import random
from pathlib import Path

from ....configuration import write_json


def generate_random_sequences(
    *,
    count: int,
    min_length: int,
    max_length: int,
    alphabet: str,
    seed: int,
) -> list[str]:
    """Sample independent canonical sequences and uniformly sampled lengths."""

    if count < 1:
        raise ValueError("count must be positive.")
    if min_length < 1 or max_length < min_length:
        raise ValueError("Lengths must satisfy 0 < min_length <= max_length.")
    if not alphabet or len(set(alphabet)) != len(alphabet):
        raise ValueError("alphabet must contain unique symbols.")
    rng = random.Random(seed)
    sequences: list[str] = []
    for _ in range(count):
        length = rng.randint(min_length, max_length)
        sequences.append("".join(rng.choice(alphabet) for _ in range(length)))
    return sequences


def _write_sequences(path: Path, sequences: list[str], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sequence"])
        writer.writeheader()
        writer.writerows({"sequence": sequence} for sequence in sequences)


def generate_random_outputs(
    output_dir: Path,
    *,
    method: str,
    count: int,
    min_length: int,
    max_length: int,
    alphabet: str,
    seed: int,
    overwrite: bool,
) -> int:
    """Write original, native-final, and metadata files for Random."""

    sequences = generate_random_sequences(
        count=count,
        min_length=min_length,
        max_length=max_length,
        alphabet=alphabet,
        seed=seed,
    )
    _write_sequences(
        output_dir / "original_output.csv",
        sequences,
        overwrite=overwrite,
    )
    _write_sequences(
        output_dir / "final_sequences.csv",
        sequences,
        overwrite=overwrite,
    )
    write_json(
        output_dir / "metadata.json",
        {
            "method": method,
            "model_type": "no-learning uniform random baseline",
            "native_final_definition": (
                "All sampled sequences are final because Random has no native "
                "optimization or screening stage."
            ),
            "count": count,
            "min_length": min_length,
            "max_length": max_length,
            "length_distribution": "discrete_uniform",
            "alphabet": alphabet,
            "residue_distribution": "uniform",
            "seed": seed,
            "common_evaluation_applied_during_generation": False,
        },
        overwrite=overwrite,
    )
    return len(sequences)


__all__ = ["generate_random_outputs", "generate_random_sequences"]
