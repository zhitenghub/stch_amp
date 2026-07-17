from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PAD_TOKEN = 0
AA_TO_ID = {aa: index + 1 for index, aa in enumerate(AMINO_ACIDS)}
ID_TO_AA = {index + 1: aa for index, aa in enumerate(AMINO_ACIDS)}
VOCAB_SIZE = len(AMINO_ACIDS) + 1
STANDARD_AA_SET = set(AMINO_ACIDS)


def normalize_sequence(sequence: str) -> str:
    return sequence.strip().upper().replace(" ", "")


def is_standard_sequence(sequence: str) -> bool:
    return bool(sequence) and all(aa in STANDARD_AA_SET for aa in sequence)


def read_fasta(path: str | Path, strict_standard: bool = True) -> list[str]:
    sequences: list[str] = []
    current: list[str] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    seq = normalize_sequence("".join(current))
                    if not strict_standard or is_standard_sequence(seq):
                        sequences.append(seq if strict_standard else clean_sequence(seq))
                    current = []
                continue
            current.append(line)
    if current:
        seq = normalize_sequence("".join(current))
        if not strict_standard or is_standard_sequence(seq):
            sequences.append(seq if strict_standard else clean_sequence(seq))
    return sequences


def read_sequence_csv(
    path: str | Path,
    column: str = "sequence",
    strict_standard: bool = True,
    max_sequences: int | None = None,
) -> list[str]:
    import csv

    sequences: list[str] = []
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if column not in (reader.fieldnames or []):
            raise ValueError(f"Column {column!r} was not found in {path}.")
        for row in reader:
            seq = normalize_sequence(row[column])
            if strict_standard and not is_standard_sequence(seq):
                continue
            if not strict_standard:
                seq = clean_sequence(seq)
                if not seq:
                    continue
            sequences.append(seq)
            if max_sequences is not None and len(sequences) >= max_sequences:
                break
    return sequences


def clean_sequence(sequence: str) -> str:
    sequence = normalize_sequence(sequence)
    return "".join(aa for aa in sequence if aa in AA_TO_ID)


def filter_by_length(
    sequences: Iterable[str],
    min_length: int = 1,
    max_length: int | None = None,
) -> list[str]:
    filtered = []
    for seq in sequences:
        if len(seq) < min_length:
            continue
        if max_length is not None and len(seq) > max_length:
            continue
        filtered.append(seq)
    return filtered


def encode_sequences(sequences: list[str], max_length: int) -> np.ndarray:
    encoded = np.zeros((len(sequences), max_length), dtype=np.int32)
    for row, seq in enumerate(sequences):
        for col, aa in enumerate(seq[:max_length]):
            encoded[row, col] = AA_TO_ID.get(aa, PAD_TOKEN)
    return encoded


def decode_tokens(tokens: Iterable[int]) -> str:
    chars = []
    for token in tokens:
        token = int(token)
        if token == PAD_TOKEN:
            break
        aa = ID_TO_AA.get(token)
        if aa is not None:
            chars.append(aa)
    return "".join(chars)


def write_fasta(records: Iterable[tuple[str, str]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for name, seq in records:
            handle.write(f">{name}\n{seq}\n")
