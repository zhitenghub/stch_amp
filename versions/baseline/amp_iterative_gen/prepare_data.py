from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, TextIO
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
DEFAULT_MIN_LENGTH = 1
DEFAULT_MAX_LENGTH = 40
DEFAULT_SEED = 20260716
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024

# Versioned AMPSphere release used in the Cell 2024 resource. The checksum is
# published with Zenodo record 4606582.
AMPSPHERE_VERSION = "2021-03"
AMPSPHERE_URL = (
    "https://zenodo.org/records/4606582/files/"
    "AMPSphere_v.2021-03.faa.gz?download=1"
)
AMPSPHERE_MD5 = "bbb91749c8e176b4cb36ccec50c1b791"
AMPSPHERE_FILENAME = "AMPSphere_v.2021-03.faa.gz"

PROJECT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_UNIREF_PATH = (
    PROJECT_DIR / "data" / "raw" / "pretraining" / "uniref-cropped.csv"
)
DEFAULT_AMPSPHERE_PATH = (
    PROJECT_DIR / "data" / "raw" / "pretraining" / AMPSPHERE_FILENAME
)
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "data" / "processed" / "pretraining"


@dataclass(frozen=True)
class FilterStats:
    records_read: int
    invalid_or_empty: int
    outside_length_range: int
    accepted_records: int
    duplicate_records: int
    unique_sequences: int
    length_distribution: dict[str, int]


def portable_path(path: str | Path) -> str:
    """Prefer a project-relative path in reproducibility metadata."""

    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(PROJECT_DIR.resolve()))
    except ValueError:
        return str(resolved)


def normalize_sequence(value: str | None) -> str:
    """Normalize a peptide sequence without silently changing residues."""

    if value is None:
        return ""
    return "".join(value.split()).upper()


@contextmanager
def open_text(path: str | Path) -> Iterator[TextIO]:
    """Open plain or gzip-compressed text with UTF-8 decoding."""

    source = Path(path)
    if source.suffix.lower() == ".gz":
        with gzip.open(source, "rt", encoding="utf-8", newline="") as handle:
            yield handle
    else:
        with source.open("r", encoding="utf-8", newline="") as handle:
            yield handle


def _base_suffix(path: Path) -> str:
    suffixes = [suffix.lower() for suffix in path.suffixes]
    if suffixes and suffixes[-1] == ".gz":
        suffixes.pop()
    return suffixes[-1] if suffixes else ""


def _find_column(fieldnames: list[str] | None, requested: str, path: Path) -> str:
    if not fieldnames:
        raise ValueError(f"Input table has no header: {path}")
    normalized = {
        field.lstrip("\ufeff").strip().lower(): field
        for field in fieldnames
        if field is not None
    }
    column = normalized.get(requested.strip().lower())
    if column is None:
        available = ", ".join(fieldnames)
        raise ValueError(
            f"Sequence column {requested!r} was not found in {path}. "
            f"Available columns: {available}"
        )
    return column


def iter_table_sequences(
    path: str | Path,
    *,
    sequence_column: str,
    delimiter: str,
) -> Iterator[str]:
    """Yield sequences from a delimited table."""

    source = Path(path)
    with open_text(source) as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        column = _find_column(reader.fieldnames, sequence_column, source)
        for row in reader:
            yield normalize_sequence(row.get(column))


def iter_fasta_sequences(path: str | Path) -> Iterator[str]:
    """Yield normalized sequences from a FASTA file."""

    source = Path(path)
    current: list[str] = []
    saw_header = False
    with open_text(source) as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                saw_header = True
                if current:
                    yield normalize_sequence("".join(current))
                    current = []
                continue
            if not saw_header:
                raise ValueError(
                    f"FASTA sequence data appeared before the first header in {source}."
                )
            current.append(line)
    if current:
        yield normalize_sequence("".join(current))


def iter_sequences(
    path: str | Path,
    *,
    sequence_column: str = "sequence",
) -> Iterator[str]:
    """Yield sequences from CSV, TSV, or FASTA input, optionally gzip-compressed."""

    source = Path(path)
    suffix = _base_suffix(source)
    if suffix == ".csv":
        yield from iter_table_sequences(
            source,
            sequence_column=sequence_column,
            delimiter=",",
        )
        return
    if suffix in {".tsv", ".txt"}:
        yield from iter_table_sequences(
            source,
            sequence_column=sequence_column,
            delimiter="\t",
        )
        return
    if suffix in {".fa", ".faa", ".fasta", ".fas"}:
        yield from iter_fasta_sequences(source)
        return
    raise ValueError(
        f"Unsupported sequence file format for {source}. "
        "Use CSV, TSV, FASTA, or a gzip-compressed version of one of these formats."
    )


def filter_unique_sequences(
    sequences: Iterator[str],
    *,
    min_length: int,
    max_length: int,
) -> tuple[set[str], FilterStats]:
    """Filter standard short peptides and return unique sequences plus counts."""

    unique: set[str] = set()
    lengths: Counter[int] = Counter()
    records_read = 0
    invalid_or_empty = 0
    outside_length_range = 0
    accepted_records = 0

    for sequence in sequences:
        records_read += 1
        if not sequence or not set(sequence).issubset(AMINO_ACIDS):
            invalid_or_empty += 1
            continue
        if not min_length <= len(sequence) <= max_length:
            outside_length_range += 1
            continue
        accepted_records += 1
        unique.add(sequence)

    for sequence in unique:
        lengths[len(sequence)] += 1

    stats = FilterStats(
        records_read=records_read,
        invalid_or_empty=invalid_or_empty,
        outside_length_range=outside_length_range,
        accepted_records=accepted_records,
        duplicate_records=accepted_records - len(unique),
        unique_sequences=len(unique),
        length_distribution={
            str(length): lengths.get(length, 0)
            for length in range(min_length, max_length + 1)
        },
    )
    return unique, stats


def file_hash(path: str | Path, algorithm: str = "sha256") -> str:
    """Calculate a file digest using a hashlib-supported algorithm."""

    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_order(sequences: set[str], seed: int) -> list[str]:
    ordered = sorted(sequences)
    random.Random(seed).shuffle(ordered)
    return ordered


def _write_sequence_csv(path: Path, sequences: set[str], seed: int) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sequence"])
        writer.writerows((sequence,) for sequence in _stable_order(sequences, seed))


def _temporary_path(directory: Path, name: str) -> Path:
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{name}.",
        suffix=".tmp",
        dir=directory,
    )
    os.close(file_descriptor)
    return Path(temporary_name)


def _check_output_paths(paths: list[Path]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        formatted = "\n".join(f"- {path}" for path in existing)
        raise FileExistsError(
            "Derived output already exists; refusing to overwrite it:\n"
            f"{formatted}\n"
            "Choose a different --output-dir or remove each derived file explicitly."
        )


def _missing_ampsphere_error(path: Path) -> FileNotFoundError:
    command = (
        f"python {Path(__file__).resolve()} download-ampsphere "
        f"--output {path}"
    )
    return FileNotFoundError(
        f"AMPSphere input was not found: {path}\n"
        "Download the pinned release explicitly with:\n"
        f"  {command}\n"
        "Alternatively, pass an existing TSV or FASTA file with --ampsphere."
    )


def build_short_peptide_data(
    *,
    uniref_path: str | Path,
    ampsphere_path: str | Path,
    output_dir: str | Path,
    uniref_sequence_column: str = "sequence",
    ampsphere_sequence_column: str = "sequence",
    min_length: int = DEFAULT_MIN_LENGTH,
    max_length: int = DEFAULT_MAX_LENGTH,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Build deduplicated AMPSphere and combined short-peptide datasets."""

    if min_length < 1 or max_length < min_length:
        raise ValueError(
            f"Invalid length range: min_length={min_length}, max_length={max_length}."
        )

    uniref = Path(uniref_path)
    ampsphere = Path(ampsphere_path)
    destination = Path(output_dir)
    if not uniref.is_file():
        raise FileNotFoundError(f"UniRef input was not found: {uniref}")
    if not ampsphere.is_file():
        raise _missing_ampsphere_error(ampsphere)

    destination.mkdir(parents=True, exist_ok=True)
    ampsphere_output = destination / "ampsphere_short.csv"
    combined_output = destination / "short_peptides.csv"
    metadata_output = destination / "short_peptides.json"
    outputs = [ampsphere_output, combined_output, metadata_output]
    _check_output_paths(outputs)

    uniref_sequences, uniref_stats = filter_unique_sequences(
        iter_sequences(uniref, sequence_column=uniref_sequence_column),
        min_length=min_length,
        max_length=max_length,
    )
    ampsphere_sequences, ampsphere_stats = filter_unique_sequences(
        iter_sequences(ampsphere, sequence_column=ampsphere_sequence_column),
        min_length=min_length,
        max_length=max_length,
    )
    if not uniref_sequences:
        raise RuntimeError(f"No valid {min_length}-{max_length} aa UniRef sequence found.")
    if not ampsphere_sequences:
        raise RuntimeError(
            f"No valid {min_length}-{max_length} aa AMPSphere sequence found."
        )

    overlap = uniref_sequences & ampsphere_sequences
    combined_sequences = uniref_sequences | ampsphere_sequences
    combined_lengths = Counter(len(sequence) for sequence in combined_sequences)

    temporary_ampsphere = _temporary_path(destination, ampsphere_output.name)
    temporary_combined = _temporary_path(destination, combined_output.name)
    temporary_metadata = _temporary_path(destination, metadata_output.name)
    temporary_paths = [
        temporary_ampsphere,
        temporary_combined,
        temporary_metadata,
    ]
    try:
        _write_sequence_csv(temporary_ampsphere, ampsphere_sequences, seed)
        _write_sequence_csv(temporary_combined, combined_sequences, seed)
        metadata: dict[str, object] = {
            "schema_version": 1,
            "seed": seed,
            "filters": {
                "minimum_length": min_length,
                "maximum_length": max_length,
                "standard_amino_acids": "".join(sorted(AMINO_ACIDS)),
            },
            "sources": {
                "uniref": {
                    "path": portable_path(uniref),
                    "sha256": file_hash(uniref),
                    "stats": asdict(uniref_stats),
                },
                "ampsphere": {
                    "path": portable_path(ampsphere),
                    "sha256": file_hash(ampsphere),
                    "stats": asdict(ampsphere_stats),
                },
            },
            "combined": {
                "unique_sequences": len(combined_sequences),
                "cross_source_overlap": len(overlap),
                "length_distribution": {
                    str(length): combined_lengths.get(length, 0)
                    for length in range(min_length, max_length + 1)
                },
            },
            "outputs": {
                "ampsphere_short": {
                    "path": portable_path(ampsphere_output),
                    "sha256": file_hash(temporary_ampsphere),
                    "rows": len(ampsphere_sequences),
                },
                "short_peptides": {
                    "path": portable_path(combined_output),
                    "sha256": file_hash(temporary_combined),
                    "rows": len(combined_sequences),
                },
            },
        }
        temporary_metadata.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary_ampsphere.replace(ampsphere_output)
        temporary_combined.replace(combined_output)
        temporary_metadata.replace(metadata_output)
    finally:
        for temporary_path in temporary_paths:
            if temporary_path.exists():
                temporary_path.unlink()

    return metadata


def download_ampsphere(
    output_path: str | Path,
    *,
    url: str = AMPSPHERE_URL,
    expected_md5: str = AMPSPHERE_MD5,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
) -> dict[str, object]:
    """Download the pinned AMPSphere FASTA release without overwriting files."""

    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive.")
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive.")

    output = Path(output_path)
    if output.exists():
        raise FileExistsError(
            f"Download destination already exists; refusing to overwrite it: {output}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(output.parent, output.name)
    downloaded = 0
    md5_digest = hashlib.md5(usedforsecurity=False)
    sha256_digest = hashlib.sha256()

    request = Request(url, headers={"User-Agent": "amp-iterative-gen/1"})
    try:
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                content_length = response.headers.get("Content-Length")
                if content_length is not None and int(content_length) > max_bytes:
                    raise ValueError(
                        f"Remote file is {content_length} bytes, above the "
                        f"{max_bytes}-byte download limit."
                    )
                with temporary.open("wb") as handle:
                    while chunk := response.read(1024 * 1024):
                        downloaded += len(chunk)
                        if downloaded > max_bytes:
                            raise ValueError(
                                f"Download exceeded the {max_bytes}-byte limit."
                            )
                        handle.write(chunk)
                        md5_digest.update(chunk)
                        sha256_digest.update(chunk)
        except (HTTPError, URLError, TimeoutError) as exc:
            raise RuntimeError(f"Failed to download AMPSphere from {url}: {exc}") from exc

        observed_md5 = md5_digest.hexdigest()
        if expected_md5 and observed_md5.lower() != expected_md5.lower():
            raise ValueError(
                "Downloaded AMPSphere checksum did not match the pinned release: "
                f"expected {expected_md5}, observed {observed_md5}."
            )
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()

    return {
        "url": url,
        "output": str(output.resolve()),
        "bytes": downloaded,
        "md5": md5_digest.hexdigest(),
        "sha256": sha256_digest.hexdigest(),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare canonical peptides up to 20 aa for pretraining."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download_parser = subparsers.add_parser(
        "download-ampsphere",
        help="Download the pinned AMPSphere v2021-03 FASTA release.",
    )
    download_parser.add_argument("--output", type=Path, default=DEFAULT_AMPSPHERE_PATH)
    download_parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="Network timeout in seconds.",
    )
    download_parser.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_MAX_DOWNLOAD_BYTES,
        help="Maximum accepted download size in bytes.",
    )

    build_parser = subparsers.add_parser(
        "build",
        help="Filter, deduplicate, and combine local UniRef and AMPSphere data.",
    )
    build_parser.add_argument("--uniref", type=Path, default=DEFAULT_UNIREF_PATH)
    build_parser.add_argument("--ampsphere", type=Path, default=DEFAULT_AMPSPHERE_PATH)
    build_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    build_parser.add_argument("--uniref-sequence-column", default="sequence")
    build_parser.add_argument("--ampsphere-sequence-column", default="sequence")
    build_parser.add_argument("--min-length", type=int, default=DEFAULT_MIN_LENGTH)
    build_parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    build_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "download-ampsphere":
        report = download_ampsphere(
            args.output,
            timeout_seconds=args.timeout,
            max_bytes=args.max_bytes,
        )
    else:
        report = build_short_peptide_data(
            uniref_path=args.uniref,
            ampsphere_path=args.ampsphere,
            output_dir=args.output_dir,
            uniref_sequence_column=args.uniref_sequence_column,
            ampsphere_sequence_column=args.ampsphere_sequence_column,
            min_length=args.min_length,
            max_length=args.max_length,
            seed=args.seed,
        )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
