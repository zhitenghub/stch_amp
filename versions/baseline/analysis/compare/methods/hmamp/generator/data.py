"""Reconstruct the HMAMP data splits from the authors' released archive."""

from __future__ import annotations

import hashlib
import json
import random
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from .alphabet import HMAMP_TRAINING_ALPHABET

ARCHIVE_MEMBERS = {
    "damp": "HMAMP-main-main/data/amp.txt",
    "dmic": "HMAMP-main-main/data/amp_mic.txt",
    "dhemo": "HMAMP-main-main/data/hemo.txt",
}
PAPER_SPLIT_COUNTS = {
    "dmic": (3651, 1216, 1216),
    "dhemo": (332, 110, 110),
}


@dataclass(frozen=True)
class PreparedData:
    """Paths and counts for one reconstructed HMAMP data directory."""

    damp: Path
    dmic_train: Path
    dmic_validation: Path
    dmic_test: Path
    dhemo_train: Path
    dhemo_validation: Path
    dhemo_test: Path
    metadata: Path
    damp_count: int
    dmic_counts: tuple[int, int, int]
    dhemo_counts: tuple[int, int, int]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_sequences(handle: zipfile.ZipFile, member: str) -> list[str]:
    try:
        raw_lines = handle.read(member).decode("utf-8").splitlines()
    except KeyError as error:
        raise ValueError(
            f"HMAMP archive is missing required member {member!r}."
        ) from error
    sequences: list[str] = []
    for line_number, line in enumerate(raw_lines, start=1):
        sequence = "".join(line.split()).upper()
        if not sequence:
            continue
        invalid = sorted(set(sequence).difference(HMAMP_TRAINING_ALPHABET))
        if invalid:
            raise ValueError(
                f"{member}:{line_number} contains residues outside the released "
                f"HMAMP alphabet: {invalid}."
            )
        sequences.append(sequence)
    if not sequences:
        raise ValueError(f"HMAMP archive member {member!r} contains no sequences.")
    return sequences


def _split_with_paper_counts(
    sequences: Sequence[str],
    counts: tuple[int, int, int],
    *,
    seed: int,
) -> tuple[list[str], list[str], list[str]]:
    if sum(counts) != len(sequences):
        raise ValueError(
            f"Paper split counts {counts} do not match {len(sequences)} sequences."
        )
    shuffled = list(sequences)
    random.Random(seed).shuffle(shuffled)
    train_stop = counts[0]
    validation_stop = train_stop + counts[1]
    return (
        shuffled[:train_stop],
        shuffled[train_stop:validation_stop],
        shuffled[validation_stop:],
    )


def _write_sequences(path: Path, sequences: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for sequence in sequences:
            handle.write(f"{sequence}\n")


def prepare_hmamp_data(
    archive: Path,
    output_dir: Path,
    *,
    seed: int,
    overwrite: bool,
) -> PreparedData:
    """Create deterministic paper-sized HMAMP data splits.

    The release contains the complete DAMP, DMIC, and DHEMO sequence lists but
    not the paper's random 6:2:2 split files. This function preserves the exact
    Table 1 split sizes and records the reconstruction seed and source digest.
    """

    archive = archive.resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"HMAMP archive was not found: {archive}")
    output_dir = output_dir.resolve()
    paths = {
        "damp": output_dir / "DAMP.txt",
        "dmic_train": output_dir / "DMIC_train.txt",
        "dmic_validation": output_dir / "DMIC_validation.txt",
        "dmic_test": output_dir / "DMIC_test.txt",
        "dhemo_train": output_dir / "DHEMO_train.txt",
        "dhemo_validation": output_dir / "DHEMO_validation.txt",
        "dhemo_test": output_dir / "DHEMO_test.txt",
        "metadata": output_dir / "metadata.json",
    }
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing HMAMP data: {existing[0]}"
        )

    with zipfile.ZipFile(archive) as handle:
        damp = _read_sequences(handle, ARCHIVE_MEMBERS["damp"])
        dmic = _read_sequences(handle, ARCHIVE_MEMBERS["dmic"])
        dhemo = _read_sequences(handle, ARCHIVE_MEMBERS["dhemo"])
    dmic_split = _split_with_paper_counts(
        dmic,
        PAPER_SPLIT_COUNTS["dmic"],
        seed=seed,
    )
    dhemo_split = _split_with_paper_counts(
        dhemo,
        PAPER_SPLIT_COUNTS["dhemo"],
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_sequences(paths["damp"], damp)
    for name, sequences in zip(
        ("dmic_train", "dmic_validation", "dmic_test"),
        dmic_split,
    ):
        _write_sequences(paths[name], sequences)
    for name, sequences in zip(
        ("dhemo_train", "dhemo_validation", "dhemo_test"),
        dhemo_split,
    ):
        _write_sequences(paths[name], sequences)

    prepared = PreparedData(
        damp=paths["damp"],
        dmic_train=paths["dmic_train"],
        dmic_validation=paths["dmic_validation"],
        dmic_test=paths["dmic_test"],
        dhemo_train=paths["dhemo_train"],
        dhemo_validation=paths["dhemo_validation"],
        dhemo_test=paths["dhemo_test"],
        metadata=paths["metadata"],
        damp_count=len(damp),
        dmic_counts=tuple(len(split) for split in dmic_split),
        dhemo_counts=tuple(len(split) for split in dhemo_split),
    )
    payload = {
        "method": "HMAMP",
        "reconstruction": (
            "Released complete sequence lists shuffled with a recorded seed; "
            "train/validation/test sizes follow Table 1 of the paper."
        ),
        "archive": str(archive),
        "archive_sha256": _sha256(archive),
        "archive_members": ARCHIVE_MEMBERS,
        "training_alphabet": HMAMP_TRAINING_ALPHABET,
        "split_seed": seed,
        "prepared": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(prepared).items()
        },
    }
    with paths["metadata"].open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return prepared


__all__ = [
    "ARCHIVE_MEMBERS",
    "HMAMP_TRAINING_ALPHABET",
    "PAPER_SPLIT_COUNTS",
    "PreparedData",
    "prepare_hmamp_data",
]
