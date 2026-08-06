from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import statistics
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from amp_iterative_gen.config_io import load_config, resolve_path


AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
QMAP_PACKAGE_VERSION = "0.1.1"
QMAP_REVISION = "cf5ff24fd963f293ff4bc24e5933b411bec1bf33"
QMAP_URL_TEMPLATE = (
    "https://huggingface.co/datasets/anthol42/qmap_benchmark_2025/"
    "resolve/{revision}/{filename}?download=true"
)
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_DIR / "configs" / "property_data.json"

SPECIES_BY_ALIAS = {
    "AB": "Acinetobacter baumannii",
    "EFA": "Enterococcus faecalis",
    "EF": "Enterococcus faecium",
    "ECL": "Enterobacter cloacae",
    "EC": "Escherichia coli",
    "KP": "Klebsiella pneumoniae",
    "PA": "Pseudomonas aeruginosa",
    "SA": "Staphylococcus aureus",
    "ES": "Staphylococcus epidermidis",
}


@dataclass(frozen=True)
class QMAPFile:
    filename: str
    sha256: str

    @property
    def url(self) -> str:
        return QMAP_URL_TEMPLATE.format(
            revision=QMAP_REVISION,
            filename=self.filename,
        )


QMAP_FILES = (
    QMAPFile(
        "dbaasp.json",
        "1f68ca0228f8deb3899af992cc8ff4729aff636e3d1af10dba19ba34227f404f",
    ),
    QMAPFile(
        "benchmark_split_0.json",
        "a610267e987120a7f7395d7e4abcac1b263c0e39e39237cf3a9028809e3e1e4d",
    ),
    QMAPFile(
        "benchmark_split_1.json",
        "acb07e5f9723540f38de552c4aa03e2a052d5a9f4f89f5b5bfe07af0b0505d5b",
    ),
    QMAPFile(
        "benchmark_split_2.json",
        "0f39ffbe6801df72ea622aa7fc11fc0ede2cfc2f5db7869aa6682618dde31ed4",
    ),
    QMAPFile(
        "benchmark_split_3.json",
        "3ccc4cd7c4ed48450cdb67b4cc2f63a38552d7f1e320d3e2319420e5eb70e50e",
    ),
    QMAPFile(
        "benchmark_split_4.json",
        "1ac7cf4afe457fe666ec8a78f61f4c2cc8de3e2411e1153ac55164b21951f8a8",
    ),
)

IdentityMasker = Callable[
    [Sequence[str], Sequence[Mapping[str, Any]], float, int | None],
    Sequence[bool],
]


@dataclass
class LabelGroup:
    values: list[float] = field(default_factory=list)
    source_ids: set[str] = field(default_factory=set)

    def add(self, value: float, source_id: str) -> None:
        self.values.append(value)
        self.source_ids.add(source_id)

    @property
    def consensus(self) -> float:
        log_values = [math.log10(value) for value in self.values]
        return 10.0 ** statistics.median(log_values)

    @property
    def source_rows(self) -> int:
        return len(self.values)

    @property
    def joined_ids(self) -> str:
        return ";".join(sorted(self.source_ids))


@dataclass(frozen=True)
class BuildPaths:
    qmap_dir: Path
    current_mic_dir: Path
    hemopi2_dir: Path
    mic_csv: Path
    hc50_csv: Path
    split_dir: Path
    report_json: Path
    conflicts_csv: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_directory(path: Path, description: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"{description} directory was not found: {path}")


def _check_no_outputs(paths: Sequence[Path]) -> None:
    existing = [path for path in paths if path.exists()]
    if existing:
        joined = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Refusing to overwrite existing output(s): {joined}")


def _temporary_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(descriptor)
    return Path(temporary_name)


def _publish_staged(staged: Sequence[tuple[Path, Path]]) -> None:
    """Publish same-filesystem temporary files without replacing existing paths."""

    published: list[Path] = []
    try:
        for temporary, destination in staged:
            try:
                os.link(temporary, destination)
            except FileExistsError as error:
                raise FileExistsError(
                    f"Refusing to overwrite existing output: {destination}"
                ) from error
            published.append(destination)
        for temporary, _ in staged:
            temporary.unlink()
    except Exception:
        for destination in published:
            destination.unlink(missing_ok=True)
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
        raise


def _commit_payloads(payloads: Mapping[Path, bytes]) -> None:
    destinations = list(payloads)
    _check_no_outputs(destinations)
    staged: list[tuple[Path, Path]] = []
    try:
        for destination, payload in payloads.items():
            temporary = _temporary_path(destination)
            with temporary.open("wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            staged.append((temporary, destination))
        _publish_staged(staged)
    except Exception:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
        raise


def _csv_payload(fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(fieldnames),
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _json_payload(value: Mapping[str, Any]) -> bytes:
    text = json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    return f"{text}\n".encode("utf-8")


def download_qmap(
    output_dir: str | Path,
    *,
    timeout_seconds: float = 60.0,
    max_bytes_per_file: int = 32 * 1024 * 1024,
    file_specs: Sequence[QMAPFile] | None = None,
) -> dict[str, Any]:
    """Download the pinned QMAP raw files without overwriting local data."""

    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive.")
    if max_bytes_per_file <= 0:
        raise ValueError("max_bytes_per_file must be positive.")

    destination_dir = Path(output_dir).resolve()
    specs = tuple(file_specs or QMAP_FILES)
    destinations = [destination_dir / spec.filename for spec in specs]
    _check_no_outputs(destinations)
    destination_dir.mkdir(parents=True, exist_ok=True)

    staged: list[tuple[Path, Path, dict[str, Any]]] = []
    temporary_paths: list[Path] = []
    try:
        for spec, destination in zip(specs, destinations, strict=True):
            temporary = _temporary_path(destination)
            temporary_paths.append(temporary)
            digest = hashlib.sha256()
            size = 0
            request = Request(spec.url, headers={"User-Agent": "amp-iterative-gen/1"})
            try:
                with urlopen(request, timeout=timeout_seconds) as response:
                    declared_size = response.headers.get("Content-Length")
                    if (
                        declared_size is not None
                        and int(declared_size) > max_bytes_per_file
                    ):
                        raise ValueError(
                            "Remote file exceeds the configured size limit: "
                            f"{spec.filename}"
                        )
                    with temporary.open("wb") as handle:
                        while True:
                            chunk = response.read(1024 * 1024)
                            if not chunk:
                                break
                            size += len(chunk)
                            if size > max_bytes_per_file:
                                raise ValueError(
                                    "Downloaded file exceeds the configured size "
                                    "limit: "
                                    f"{spec.filename}"
                                )
                            digest.update(chunk)
                            handle.write(chunk)
                        handle.flush()
                        os.fsync(handle.fileno())
            except (HTTPError, URLError, TimeoutError, OSError) as error:
                raise RuntimeError(
                    f"Failed to download pinned QMAP file {spec.filename}: {error}"
                ) from error

            actual_hash = digest.hexdigest()
            if actual_hash != spec.sha256:
                raise ValueError(
                    f"SHA256 mismatch for {spec.filename}: expected {spec.sha256}, "
                    f"received {actual_hash}."
                )
            staged.append(
                (
                    temporary,
                    destination,
                    {
                        "path": str(destination),
                        "bytes": size,
                        "sha256": actual_hash,
                        "url": spec.url,
                    },
                )
            )

        _publish_staged(
            [(temporary, destination) for temporary, destination, _ in staged]
        )
    except Exception:
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)
        raise

    return {
        "revision": QMAP_REVISION,
        "files": {destination.name: report for _, destination, report in staged},
    }


def _verify_qmap_files(
    qmap_dir: Path,
    file_specs: Sequence[QMAPFile],
) -> dict[str, dict[str, Any]]:
    verified: dict[str, dict[str, Any]] = {}
    missing: list[Path] = []
    for spec in file_specs:
        path = qmap_dir / spec.filename
        if not path.is_file():
            missing.append(path)
            continue
        actual_hash = _sha256(path)
        if actual_hash != spec.sha256:
            raise ValueError(
                f"SHA256 mismatch for {path}: expected {spec.sha256}, "
                f"received {actual_hash}."
            )
        verified[spec.filename] = {
            "bytes": path.stat().st_size,
            "sha256": actual_hash,
        }
    if missing:
        joined = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            "Pinned QMAP input files are missing. Run "
            "`python -m amp_iterative_gen.prepare_property_data download "
            f"--config {DEFAULT_CONFIG_PATH}` first. Missing: "
            f"{joined}"
        )
    return verified


def _read_json_records(path: Path) -> list[dict[str, Any]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"Expected a JSON list of records in {path}.")
    return value


def _support_rejection_reason(
    record: Mapping[str, Any],
    *,
    minimum_length: int,
    maximum_length: int,
) -> str | None:
    sequence = record.get("sequence")
    if not isinstance(sequence, str) or not sequence:
        return "missing_sequence"
    if sequence != sequence.upper():
        return "not_uppercase"
    if not set(sequence).issubset(AMINO_ACIDS):
        return "nonstandard_residue"
    if not minimum_length <= len(sequence) <= maximum_length:
        return "outside_length_range"
    if record.get("nterminal") is not None:
        return "nterminal_modification"
    if record.get("cterminal") is not None:
        return "cterminal_modification"
    if record.get("bonds") != []:
        return "bonded_or_invalid_bonds"
    return None


def _filter_supported_records(
    records: Sequence[Mapping[str, Any]],
    *,
    minimum_length: int,
    maximum_length: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    accepted: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    for record in records:
        reason = _support_rejection_reason(
            record,
            minimum_length=minimum_length,
            maximum_length=maximum_length,
        )
        if reason is None:
            accepted.append(dict(record))
        else:
            rejected[reason] += 1
    return accepted, {
        "input_records": len(records),
        "accepted_records": len(accepted),
        "rejected_records": len(records) - len(accepted),
        "rejection_reasons": dict(sorted(rejected.items())),
    }


def _positive_consensus(value: Any, context: str) -> float:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError(f"QMAP consensus must contain three values for {context}.")
    consensus = float(value[2])
    if not math.isfinite(consensus) or consensus <= 0:
        raise ValueError(f"QMAP consensus must be positive for {context}.")
    return consensus


def _source_id(record: Mapping[str, Any]) -> str:
    identifier = record.get("id")
    return f"DBAASP:{identifier}" if identifier is not None else "DBAASP:unknown"


def _collect_qmap_labels(
    records: Sequence[Mapping[str, Any]],
) -> tuple[dict[tuple[str, str], LabelGroup], dict[str, LabelGroup]]:
    selected_species = set(SPECIES_BY_ALIAS.values())
    mic: dict[tuple[str, str], LabelGroup] = {}
    hc50: dict[str, LabelGroup] = {}
    for record in records:
        sequence = str(record["sequence"])
        source_id = _source_id(record)
        targets = record.get("targets")
        if not isinstance(targets, dict):
            raise ValueError(f"QMAP targets must be a mapping for {source_id}.")
        for species, values in targets.items():
            if species not in selected_species:
                continue
            key = (sequence, species)
            mic.setdefault(key, LabelGroup()).add(
                _positive_consensus(values, f"{source_id} / {species}"),
                source_id,
            )
        hc50_values = record.get("hemolytic_hc50")
        if hc50_values is not None:
            hc50.setdefault(sequence, LabelGroup()).add(
                _positive_consensus(hc50_values, f"{source_id} / HC50"),
                source_id,
            )
    return mic, hc50


def _column_lookup(fieldnames: Sequence[str] | None, path: Path) -> dict[str, str]:
    if not fieldnames:
        raise ValueError(f"Input table has no header: {path}")
    return {
        name.lstrip("\ufeff").strip().casefold(): name
        for name in fieldnames
        if name is not None
    }


def _required_column(
    columns: Mapping[str, str],
    names: Sequence[str],
    path: Path,
) -> str:
    for name in names:
        column = columns.get(name.casefold())
        if column is not None:
            return column
    raise ValueError(
        f"None of the required columns {list(names)} were found in {path}."
    )


def _plain_sequence_supported(
    sequence: str,
    *,
    minimum_length: int,
    maximum_length: int,
) -> bool:
    return (
        bool(sequence)
        and sequence == sequence.upper()
        and set(sequence).issubset(AMINO_ACIDS)
        and minimum_length <= len(sequence) <= maximum_length
    )


def _local_row_id(
    row: Mapping[str, str],
    columns: Mapping[str, str],
    path: Path,
    row_number: int,
) -> str:
    for name in ("database_id", "dbaasp_id", "id"):
        column = columns.get(name)
        if column is not None and row.get(column, "").strip():
            return row[column].strip()
    return f"{path.name}:{row_number}"


def _collect_local_mic(
    current_mic_dir: Path,
    *,
    minimum_length: int,
    maximum_length: int,
) -> tuple[dict[tuple[str, str], LabelGroup], dict[str, Any]]:
    _require_directory(current_mic_dir, "Current MIC")
    groups: dict[tuple[str, str], LabelGroup] = {}
    excluded = 0
    rows_read = 0
    files_read: list[str] = []
    missing_aliases: list[str] = []
    for alias, species in SPECIES_BY_ALIAS.items():
        path = current_mic_dir / f"{alias}.csv"
        if not path.is_file():
            missing_aliases.append(alias)
            continue
        files_read.append(path.name)
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = _column_lookup(reader.fieldnames, path)
            sequence_column = _required_column(columns, ("sequence",), path)
            activity_column = _required_column(columns, ("activity",), path)
            for row_number, row in enumerate(reader, start=2):
                rows_read += 1
                sequence = row.get(sequence_column, "").strip()
                if not _plain_sequence_supported(
                    sequence,
                    minimum_length=minimum_length,
                    maximum_length=maximum_length,
                ):
                    excluded += 1
                    continue
                try:
                    activity = float(row.get(activity_column, ""))
                except ValueError as error:
                    raise ValueError(
                        f"Invalid Activity at {path}:{row_number}."
                    ) from error
                mic_um = 10.0 ** (-activity)
                if not math.isfinite(mic_um) or mic_um <= 0:
                    raise ValueError(
                        f"Activity produced an invalid MIC at {path}:{row_number}."
                    )
                key = (sequence, species)
                groups.setdefault(key, LabelGroup()).add(
                    mic_um,
                    _local_row_id(row, columns, path, row_number),
                )
    return groups, {
        "files_read": files_read,
        "missing_aliases": missing_aliases,
        "rows_read": rows_read,
        "excluded_outside_model_support": excluded,
        "unique_keys": len(groups),
    }


def _collect_local_hc50(
    hemopi2_dir: Path,
    *,
    minimum_length: int,
    maximum_length: int,
) -> tuple[dict[str, LabelGroup], dict[str, Any]]:
    _require_directory(hemopi2_dir, "HemoPI2")
    filenames = ("cross_val_dataset.csv", "independent_dataset.csv")
    missing = [name for name in filenames if not (hemopi2_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Required HemoPI2 table(s) are missing from {hemopi2_dir}: {missing}"
        )

    groups: dict[str, LabelGroup] = {}
    rows_read = 0
    excluded = 0
    for filename in filenames:
        path = hemopi2_dir / filename
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = _column_lookup(reader.fieldnames, path)
            sequence_column = _required_column(columns, ("sequence",), path)
            hc50_column = _required_column(columns, ("μm", "um", "hc50_um"), path)
            for row_number, row in enumerate(reader, start=2):
                rows_read += 1
                sequence = row.get(sequence_column, "").strip()
                if not _plain_sequence_supported(
                    sequence,
                    minimum_length=minimum_length,
                    maximum_length=maximum_length,
                ):
                    excluded += 1
                    continue
                try:
                    hc50_um = float(row.get(hc50_column, ""))
                except ValueError as error:
                    raise ValueError(f"Invalid HC50 at {path}:{row_number}.") from error
                if not math.isfinite(hc50_um) or hc50_um <= 0:
                    raise ValueError(f"HC50 must be positive at {path}:{row_number}.")
                groups.setdefault(sequence, LabelGroup()).add(
                    hc50_um,
                    f"{path.name}:{row_number}",
                )
    return groups, {
        "files_read": list(filenames),
        "rows_read": rows_read,
        "excluded_outside_model_support": excluded,
        "unique_sequences": len(groups),
    }


def _values_differ(first: float, second: float) -> bool:
    return not math.isclose(first, second, rel_tol=1e-9, abs_tol=1e-12)


def _merge_mic(
    qmap: Mapping[tuple[str, str], LabelGroup],
    local: Mapping[tuple[str, str], LabelGroup],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    overlap_count = 0
    for sequence, species in sorted(set(qmap) | set(local)):
        key = (sequence, species)
        if key in qmap:
            preferred = qmap[key]
            source = "QMAP"
            if key in local:
                overlap_count += 1
                other_value = local[key].consensus
                if _values_differ(preferred.consensus, other_value):
                    conflicts.append(
                        {
                            "Property": "MIC",
                            "Sequence": sequence,
                            "Species": species,
                            "PreferredSource": "QMAP",
                            "PreferredValue_uM": preferred.consensus,
                            "OtherSource": "CurrentMIC",
                            "OtherValue_uM": other_value,
                            "Log10Difference": math.log10(other_value)
                            - math.log10(preferred.consensus),
                        }
                    )
        else:
            preferred = local[key]
            source = "CurrentMIC"
        rows.append(
            {
                "Sequence": sequence,
                "Species": species,
                "MIC_uM": preferred.consensus,
                "Source": source,
                "Source_IDs": preferred.joined_ids,
                "SourceRows": preferred.source_rows,
            }
        )
    return rows, conflicts, {
        "qmap_keys": len(qmap),
        "local_keys": len(local),
        "overlap_keys": overlap_count,
        "local_keys_added": len(set(local) - set(qmap)),
        "output_rows": len(rows),
        "label_conflicts": len(conflicts),
    }


def _merge_hc50(
    qmap: Mapping[str, LabelGroup],
    local: Mapping[str, LabelGroup],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    overlap_count = 0
    for sequence in sorted(set(qmap) | set(local)):
        if sequence in qmap:
            preferred = qmap[sequence]
            source = "QMAP"
            if sequence in local:
                overlap_count += 1
                other_value = local[sequence].consensus
                if _values_differ(preferred.consensus, other_value):
                    conflicts.append(
                        {
                            "Property": "HC50",
                            "Sequence": sequence,
                            "Species": "",
                            "PreferredSource": "QMAP",
                            "PreferredValue_uM": preferred.consensus,
                            "OtherSource": "HemoPI2",
                            "OtherValue_uM": other_value,
                            "Log10Difference": math.log10(other_value)
                            - math.log10(preferred.consensus),
                        }
                    )
        else:
            preferred = local[sequence]
            source = "HemoPI2"
        rows.append(
            {
                "Sequence": sequence,
                "HC50_uM": preferred.consensus,
                "Source": source,
                "Source_IDs": preferred.joined_ids,
                "SourceRows": preferred.source_rows,
            }
        )
    return rows, conflicts, {
        "qmap_sequences": len(qmap),
        "local_sequences": len(local),
        "overlap_sequences": overlap_count,
        "local_sequences_added": len(set(local) - set(qmap)),
        "output_rows": len(rows),
        "label_conflicts": len(conflicts),
    }


def _official_identity_mask(
    sequences: Sequence[str],
    test_records: Sequence[Mapping[str, Any]],
    threshold: float,
    num_threads: int | None,
) -> Sequence[bool]:
    try:
        installed_version = importlib.metadata.version("qmap-benchmark")
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "Split construction requires qmap-benchmark==0.1.1. Install that "
            "exact version in the active environment, then rerun build."
        ) from error
    if installed_version != QMAP_PACKAGE_VERSION:
        raise RuntimeError(
            "Split construction requires qmap-benchmark==0.1.1, but version "
            f"{installed_version} is installed."
        )
    try:
        from qmap import DBAASPDataset
    except ImportError as error:
        raise RuntimeError(
            "Could not import qmap after locating qmap-benchmark==0.1.1. "
            "Reinstall the package in the active environment."
        ) from error

    benchmark = DBAASPDataset(list(test_records))
    return benchmark.get_train_mask(
        list(sequences),
        threshold=threshold,
        matrix="blosum45",
        gap_open=5,
        gap_extension=1,
        use_cache=True,
        show_progress=True,
        num_threads=num_threads,
    )


def _build_split_rows(
    all_sequences: set[str],
    test_records: Sequence[Mapping[str, Any]],
    *,
    identity_threshold: float,
    identity_masker: IdentityMasker,
    num_threads: int | None,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    unique_test_records: dict[str, Mapping[str, Any]] = {}
    for record in test_records:
        unique_test_records.setdefault(str(record["sequence"]), record)
    test_sequences = set(unique_test_records)
    development_candidates = sorted(all_sequences - test_sequences)
    if development_candidates:
        allowed_values = identity_masker(
            development_candidates,
            list(unique_test_records.values()),
            identity_threshold,
            num_threads,
        )
    else:
        allowed_values = []
    if len(allowed_values) != len(development_candidates):
        raise ValueError(
            "The QMAP identity masker returned a result with the wrong length."
        )

    roles = {sequence: "test" for sequence in test_sequences}
    for sequence, allowed in zip(
        development_candidates,
        allowed_values,
        strict=True,
    ):
        roles[sequence] = "development" if bool(allowed) else "excluded_similar"
    rows = [
        {"Sequence": sequence, "Role": roles[sequence]}
        for sequence in sorted(roles)
    ]
    counts = Counter(roles.values())
    return rows, {
        "test": counts["test"],
        "development": counts["development"],
        "excluded_similar": counts["excluded_similar"],
    }


def build_property_data(
    *,
    qmap_dir: str | Path,
    current_mic_dir: str | Path,
    hemopi2_dir: str | Path,
    mic_output: str | Path,
    hc50_output: str | Path,
    split_output_dir: str | Path,
    report_output: str | Path,
    conflicts_output: str | Path,
    minimum_length: int = 5,
    maximum_length: int = 60,
    split_index: int = 0,
    identity_threshold: float = 0.60,
    identity_num_threads: int | None = None,
    identity_masker: IdentityMasker | None = None,
    file_specs: Sequence[QMAPFile] | None = None,
) -> dict[str, Any]:
    """Build unified MIC/HC50 truth tables and five QMAP split manifests."""

    if minimum_length <= 0 or maximum_length < minimum_length:
        raise ValueError("The configured peptide length range is invalid.")
    if split_index not in range(5):
        raise ValueError("split_index must be between 0 and 4.")
    if not 0.0 < identity_threshold <= 1.0:
        raise ValueError("identity_threshold must be in (0, 1].")

    paths = BuildPaths(
        qmap_dir=Path(qmap_dir).resolve(),
        current_mic_dir=Path(current_mic_dir).resolve(),
        hemopi2_dir=Path(hemopi2_dir).resolve(),
        mic_csv=Path(mic_output).resolve(),
        hc50_csv=Path(hc50_output).resolve(),
        split_dir=Path(split_output_dir).resolve(),
        report_json=Path(report_output).resolve(),
        conflicts_csv=Path(conflicts_output).resolve(),
    )
    split_paths = [paths.split_dir / f"qmap_split_{index}.csv" for index in range(5)]
    output_paths = [
        paths.mic_csv,
        paths.hc50_csv,
        *split_paths,
        paths.report_json,
        paths.conflicts_csv,
    ]
    _check_no_outputs(output_paths)
    _require_directory(paths.qmap_dir, "QMAP")

    specs = tuple(file_specs or QMAP_FILES)
    expected_names = {"dbaasp.json"} | {
        f"benchmark_split_{index}.json" for index in range(5)
    }
    if {spec.filename for spec in specs} != expected_names:
        raise ValueError(
            "QMAP file specifications must include dbaasp.json and splits 0-4."
        )
    qmap_file_report = _verify_qmap_files(paths.qmap_dir, specs)

    raw_qmap = _read_json_records(paths.qmap_dir / "dbaasp.json")
    supported_qmap, qmap_filter_report = _filter_supported_records(
        raw_qmap,
        minimum_length=minimum_length,
        maximum_length=maximum_length,
    )
    qmap_mic, qmap_hc50 = _collect_qmap_labels(supported_qmap)
    local_mic, local_mic_report = _collect_local_mic(
        paths.current_mic_dir,
        minimum_length=minimum_length,
        maximum_length=maximum_length,
    )
    local_hc50, local_hc50_report = _collect_local_hc50(
        paths.hemopi2_dir,
        minimum_length=minimum_length,
        maximum_length=maximum_length,
    )

    mic_rows, mic_conflicts, mic_report = _merge_mic(qmap_mic, local_mic)
    hc50_rows, hc50_conflicts, hc50_report = _merge_hc50(qmap_hc50, local_hc50)
    conflicts = sorted(
        [*mic_conflicts, *hc50_conflicts],
        key=lambda row: (
            str(row["Property"]),
            str(row["Sequence"]),
            str(row["Species"]),
        ),
    )
    all_sequences = {
        str(row["Sequence"]) for row in [*mic_rows, *hc50_rows]
    }

    masker = identity_masker or _official_identity_mask
    split_payloads: dict[Path, bytes] = {}
    split_reports: dict[str, Any] = {}
    for index, split_path in enumerate(split_paths):
        raw_split = _read_json_records(
            paths.qmap_dir / f"benchmark_split_{index}.json"
        )
        supported_split, split_filter_report = _filter_supported_records(
            raw_split,
            minimum_length=minimum_length,
            maximum_length=maximum_length,
        )
        split_rows, role_counts = _build_split_rows(
            all_sequences,
            supported_split,
            identity_threshold=identity_threshold,
            identity_masker=masker,
            num_threads=identity_num_threads,
        )
        split_payloads[split_path] = _csv_payload(
            ("Sequence", "Role"),
            split_rows,
        )
        split_reports[str(index)] = {
            "filter": split_filter_report,
            "roles": role_counts,
        }

    mic_payload = _csv_payload(
        ("Sequence", "Species", "MIC_uM", "Source", "Source_IDs", "SourceRows"),
        mic_rows,
    )
    hc50_payload = _csv_payload(
        ("Sequence", "HC50_uM", "Source", "Source_IDs", "SourceRows"),
        hc50_rows,
    )
    conflict_payload = _csv_payload(
        (
            "Property",
            "Sequence",
            "Species",
            "PreferredSource",
            "PreferredValue_uM",
            "OtherSource",
            "OtherValue_uM",
            "Log10Difference",
        ),
        conflicts,
    )

    data_payloads: dict[Path, bytes] = {
        paths.mic_csv: mic_payload,
        paths.hc50_csv: hc50_payload,
        paths.conflicts_csv: conflict_payload,
        **split_payloads,
    }
    artifact_names = {
        paths.mic_csv: "mic_csv",
        paths.hc50_csv: "hc50_csv",
        paths.conflicts_csv: "label_conflicts_csv",
        **{
            split_path: f"qmap_split_{index}_csv"
            for index, split_path in enumerate(split_paths)
        },
    }
    output_report = {
        artifact_names[path]: {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        for path, payload in data_payloads.items()
    }
    report: dict[str, Any] = {
        "schema_version": 1,
        "qmap": {
            "revision": QMAP_REVISION,
            "package_version_for_identity_mask": QMAP_PACKAGE_VERSION,
            "files": qmap_file_report,
            "support_filter": qmap_filter_report,
            "species": SPECIES_BY_ALIAS,
            "identity_threshold": identity_threshold,
            "split_index": split_index,
            "split_semantics": (
                "The five QMAP files are separate benchmark test sets, not five "
                "cross-validation folds."
            ),
        },
        "mic": {
            **mic_report,
            "local_input": local_mic_report,
            "output_rows_by_species": dict(
                sorted(Counter(str(row["Species"]) for row in mic_rows).items())
            ),
            "output_rows_by_source": dict(
                sorted(Counter(str(row["Source"]) for row in mic_rows).items())
            ),
        },
        "hc50": {
            **hc50_report,
            "local_input": local_hc50_report,
            "output_rows_by_source": dict(
                sorted(Counter(str(row["Source"]) for row in hc50_rows).items())
            ),
        },
        "label_conflicts": len(conflicts),
        "splits": split_reports,
        "outputs": output_report,
    }
    all_payloads = {**data_payloads, paths.report_json: _json_payload(report)}
    _commit_payloads(all_payloads)
    return report


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object.")
    return value


def _load_build_settings(config_path: str | Path) -> tuple[dict[str, Any], BuildPaths]:
    config, base_dir = load_config(config_path)
    inputs = _require_mapping(config.get("inputs"), "inputs")
    outputs = _require_mapping(config.get("outputs"), "outputs")
    paths = BuildPaths(
        qmap_dir=resolve_path(base_dir, str(inputs["qmap_dir"])),
        current_mic_dir=resolve_path(base_dir, str(inputs["current_mic_dir"])),
        hemopi2_dir=resolve_path(base_dir, str(inputs["hemopi2_dir"])),
        mic_csv=resolve_path(base_dir, str(outputs["mic_csv"])),
        hc50_csv=resolve_path(base_dir, str(outputs["hc50_csv"])),
        split_dir=resolve_path(base_dir, str(outputs["split_dir"])),
        report_json=resolve_path(base_dir, str(outputs["report_json"])),
        conflicts_csv=resolve_path(base_dir, str(outputs["conflicts_csv"])),
    )
    return config, paths


def _validate_configured_pin(config: Mapping[str, Any]) -> None:
    qmap = _require_mapping(config.get("qmap"), "qmap")
    if qmap.get("revision") != QMAP_REVISION:
        raise ValueError("The configured QMAP revision does not match the code pin.")
    if qmap.get("url_template") != QMAP_URL_TEMPLATE:
        raise ValueError(
            "The configured QMAP URL template does not match the code pin."
        )
    if qmap.get("package_version") != QMAP_PACKAGE_VERSION:
        raise ValueError(
            "The configured QMAP package version does not match the code pin."
        )
    configured_hashes = qmap.get("sha256")
    expected_hashes = {spec.filename: spec.sha256 for spec in QMAP_FILES}
    if configured_hashes != expected_hashes:
        raise ValueError(
            "The configured QMAP SHA256 values do not match the code pins."
        )


def _run_download(config_path: str | Path) -> dict[str, Any]:
    config, paths = _load_build_settings(config_path)
    _validate_configured_pin(config)
    download = _require_mapping(config.get("download"), "download")
    return download_qmap(
        paths.qmap_dir,
        timeout_seconds=float(download.get("timeout_seconds", 60.0)),
        max_bytes_per_file=int(download.get("max_bytes_per_file", 32 * 1024 * 1024)),
    )


def _run_build(config_path: str | Path) -> dict[str, Any]:
    config, paths = _load_build_settings(config_path)
    _validate_configured_pin(config)
    filters = _require_mapping(config.get("filters"), "filters")
    qmap = _require_mapping(config.get("qmap"), "qmap")
    return build_property_data(
        qmap_dir=paths.qmap_dir,
        current_mic_dir=paths.current_mic_dir,
        hemopi2_dir=paths.hemopi2_dir,
        mic_output=paths.mic_csv,
        hc50_output=paths.hc50_csv,
        split_output_dir=paths.split_dir,
        report_output=paths.report_json,
        conflicts_output=paths.conflicts_csv,
        minimum_length=int(filters.get("minimum_length", 5)),
        maximum_length=int(filters.get("maximum_length", 60)),
        split_index=int(qmap.get("split_index", 0)),
        identity_threshold=float(qmap.get("identity_threshold", 0.60)),
        identity_num_threads=(
            None
            if qmap.get("identity_num_threads") is None
            else int(qmap["identity_num_threads"])
        ),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download pinned QMAP data or build unified property tables."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("download", "build"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument(
            "--config",
            default=str(DEFAULT_CONFIG_PATH),
            help="Property-data JSON configuration file.",
        )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "download":
        result = _run_download(args.config)
    else:
        result = _run_build(args.config)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
