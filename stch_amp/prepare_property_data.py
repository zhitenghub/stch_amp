from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import statistics
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from stch_amp.config_io import file_digest as _sha256, load_config, resolve_path


AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
QMAP_REVISION = "cf5ff24fd963f293ff4bc24e5933b411bec1bf33"
QMAP_URL_TEMPLATE = (
    "https://huggingface.co/datasets/anthol42/qmap_benchmark_2025/"
    "resolve/{revision}/{filename}?download=true"
)
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_DIR / "configs" / "property_data.json"

ESAMPMIC_SPECIES = {
    "EC": "Escherichia coli",
    "SA": "Staphylococcus aureus",
    "PA": "Pseudomonas aeruginosa",
}
ESAMPMIC_SPLITS = {
    "train": "train",
    "val": "validation",
    "test": "test",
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
)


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
    dbaasp_path: Path
    hemopi2_dir: Path
    esampmic_dir: Path
    mic_csv: Path
    hc50_csv: Path
    split_csv: Path
    report_json: Path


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


def _prepare_esampmic_mic_data(
    esampmic_dir: Path,
    *,
    minimum_length: int,
    maximum_length: int,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, Any]]:
    """Prepare strain-specific MIC labels and preserve the official roles."""

    data_dir = esampmic_dir / "data"
    _require_directory(data_dir, "esAMPMIC data")

    mic_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, str]] = []
    files: dict[str, dict[str, Any]] = {}
    role_sequences: dict[str, set[str]] = {
        role: set() for role in ESAMPMIC_SPLITS.values()
    }
    observed_keys: set[tuple[str, str]] = set()
    excluded = 0
    for alias, species in ESAMPMIC_SPECIES.items():
        for filename_role, role in ESAMPMIC_SPLITS.items():
            filename = f"{alias}_X_{filename_role}_40.csv"
            path = data_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"Required esAMPMIC table is missing: {path}")
            accepted = 0
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                columns = _column_lookup(reader.fieldnames, path)
                sequence_column = _required_column(columns, ("sequence",), path)
                target_column = _required_column(
                    columns,
                    ("new-concentration",),
                    path,
                )
                identifier_column = _required_column(columns, ("id",), path)
                for row_number, row in enumerate(reader, start=2):
                    sequence = row.get(sequence_column, "").strip().upper()
                    if not _plain_sequence_supported(
                        sequence,
                        minimum_length=minimum_length,
                        maximum_length=maximum_length,
                    ):
                        excluded += 1
                        continue
                    try:
                        log10_mic = float(row.get(target_column, ""))
                    except ValueError as error:
                        raise ValueError(
                            f"Invalid esAMPMIC target at {path}:{row_number}."
                        ) from error
                    if not math.isfinite(log10_mic):
                        raise ValueError(
                            f"Non-finite esAMPMIC target at {path}:{row_number}."
                        )
                    mic_um = 10.0 ** log10_mic
                    if not math.isfinite(mic_um) or mic_um <= 0.0:
                        raise ValueError(
                            f"Invalid converted MIC at {path}:{row_number}."
                        )
                    key = (sequence, species)
                    if key in observed_keys:
                        raise ValueError(
                            "esAMPMIC repeats a Sequence+Species key across official "
                            f"splits: {sequence} / {species}."
                        )
                    observed_keys.add(key)
                    source_id = row.get(identifier_column, "").strip()
                    mic_rows.append(
                        {
                            "Sequence": sequence,
                            "Species": species,
                            "MIC_uM": mic_um,
                            "Source": "esAMPMIC",
                            "Source_IDs": source_id,
                            "SourceRows": 1,
                        }
                    )
                    split_rows.append(
                        {
                            "Sequence": sequence,
                            "Species": species,
                            "Role": role,
                            "StrainAlias": alias,
                            "SourceSplit": filename_role,
                        }
                    )
                    role_sequences[role].add(sequence)
                    accepted += 1
            files[filename] = {
                "accepted_rows": accepted,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }

    mic_rows.sort(key=lambda row: (str(row["Species"]), str(row["Sequence"])))
    split_rows.sort(
        key=lambda row: (
            row["Species"],
            row["Role"],
            row["Sequence"],
        )
    )
    overlap = {
        "train_validation": len(
            role_sequences["train"].intersection(role_sequences["validation"])
        ),
        "train_test": len(
            role_sequences["train"].intersection(role_sequences["test"])
        ),
        "validation_test": len(
            role_sequences["validation"].intersection(role_sequences["test"])
        ),
    }
    report: dict[str, Any] = {
        "schema_version": 1,
        "source": "esAMPMIC official train/validation/test tables",
        "label_scale_in_source": "log10(MIC_uM)",
        "output_scale": "MIC_uM",
        "species": ESAMPMIC_SPECIES,
        "files": files,
        "rows": len(mic_rows),
        "rows_by_role": dict(
            sorted(Counter(row["Role"] for row in split_rows).items())
        ),
        "rows_by_species": dict(
            sorted(Counter(row["Species"] for row in mic_rows).items())
        ),
        "excluded_outside_model_support": excluded,
        "cross_species_exact_sequence_overlap_by_role": overlap,
        "test_policy": (
            "Official test rows are evaluation-only. The same peptide may occur "
            "under another species in a development split; report this benchmark "
            "as strain-held-out, not strictly sequence-unseen."
        ),
    }
    return mic_rows, split_rows, report


def download_qmap(
    output_dir: str | Path,
    *,
    timeout_seconds: float = 60.0,
    max_bytes_per_file: int = 32 * 1024 * 1024,
    file_specs: Sequence[QMAPFile] | None = None,
) -> dict[str, Any]:
    """Download the pinned DBAASP composition reference without overwriting local data."""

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
    reference_dir: Path,
    file_specs: Sequence[QMAPFile],
) -> dict[str, dict[str, Any]]:
    verified: dict[str, dict[str, Any]] = {}
    missing: list[Path] = []
    for spec in file_specs:
        path = reference_dir / spec.filename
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
            "`python -m stch_amp.prepare_property_data download "
            f"--config {DEFAULT_CONFIG_PATH}` first. Missing: "
            f"{joined}"
        )
    return verified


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
        "files": {name: {"bytes": (hemopi2_dir / name).stat().st_size,
                         "sha256": _sha256(hemopi2_dir / name)} for name in filenames},
        "rows_read": rows_read,
        "excluded_outside_model_support": excluded,
        "unique_sequences": len(groups),
    }


def _build_hemopi2_hc50_rows(
    local: Mapping[str, LabelGroup],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Preserve HemoPI2 labels and official development/test membership."""
    rows: list[dict[str, Any]] = []
    for sequence, group in sorted(local.items()):
        files = {source.rsplit(":", 1)[0] for source in group.source_ids}
        if files == {"cross_val_dataset.csv"}:
            role = "development"
        elif files == {"independent_dataset.csv"}:
            role = "test"
        else:
            raise ValueError(f"HemoPI2 sequence has overlapping or unknown source files: {sequence}")
        rows.append({
            "Sequence": sequence,
            "HC50_uM": group.consensus,
            "Source": "HemoPI2",
            "Source_IDs": group.joined_ids,
            "SourceRows": group.source_rows,
            "DatasetRole": role,
        })
    return rows, {
        "source": "HemoPI2",
        "output_rows": len(rows),
        "role_counts": dict(Counter(row["DatasetRole"] for row in rows)),
        "selection_rule": "HemoPI2 original labels; official independent test held out",
    }


def build_property_data(
    *,
    dbaasp_path: str | Path,
    hemopi2_dir: str | Path,
    esampmic_dir: str | Path,
    mic_output: str | Path,
    hc50_output: str | Path,
    split_output: str | Path,
    report_output: str | Path,
    minimum_length: int = 5,
    maximum_length: int = 60,
    file_specs: Sequence[QMAPFile] | None = None,
) -> dict[str, Any]:
    """Prepare MIC/HC50 labels, the MIC split and one provenance report."""

    if minimum_length <= 0 or maximum_length < minimum_length:
        raise ValueError("The configured peptide length range is invalid.")
    paths = BuildPaths(
        dbaasp_path=Path(dbaasp_path).resolve(),
        hemopi2_dir=Path(hemopi2_dir).resolve(),
        esampmic_dir=Path(esampmic_dir).resolve(),
        mic_csv=Path(mic_output).resolve(),
        hc50_csv=Path(hc50_output).resolve(),
        split_csv=Path(split_output).resolve(),
        report_json=Path(report_output).resolve(),
    )
    destinations = (paths.mic_csv, paths.hc50_csv, paths.split_csv, paths.report_json)
    if len(set(destinations)) != len(destinations):
        raise ValueError("Property-data outputs must have distinct paths.")
    _check_no_outputs(destinations)
    specs = tuple(file_specs or QMAP_FILES)
    if len(specs) != 1 or specs[0].filename != "dbaasp.json" or paths.dbaasp_path.name != "dbaasp.json":
        raise ValueError("Reference file specifications must contain only dbaasp.json.")
    reference_report = _verify_qmap_files(paths.dbaasp_path.parent, specs)
    mic_rows, split_rows, mic_report = _prepare_esampmic_mic_data(
        paths.esampmic_dir, minimum_length=minimum_length,
        maximum_length=min(maximum_length, 40),
    )
    local_hc50, local_report = _collect_local_hc50(
        paths.hemopi2_dir, minimum_length=minimum_length, maximum_length=maximum_length,
    )
    hc50_rows, hc50_report = _build_hemopi2_hc50_rows(local_hc50)
    data_payloads = {
        paths.mic_csv: _csv_payload(
            ("Sequence", "Species", "MIC_uM", "Source", "Source_IDs", "SourceRows"), mic_rows,
        ),
        paths.hc50_csv: _csv_payload(
            ("Sequence", "HC50_uM", "Source", "Source_IDs", "SourceRows", "DatasetRole"), hc50_rows,
        ),
        paths.split_csv: _csv_payload(
            ("Sequence", "Species", "Role", "StrainAlias", "SourceSplit"), split_rows,
        ),
    }
    artifact_names = {paths.mic_csv: "mic_csv", paths.hc50_csv: "hc50_csv",
                      paths.split_csv: "mic_split_manifest"}
    report = {
        "schema_version": 3,
        "composition_reference": {
            "source": "QMAP/DBAASP", "revision": QMAP_REVISION,
            "filename": paths.dbaasp_path.name, **reference_report["dbaasp.json"],
        },
        "mic": mic_report,
        "hc50": {
            **hc50_report,
            "local_input": local_report,
            "output_rows_by_source": dict(sorted(Counter(row["Source"] for row in hc50_rows).items())),
        },
        "outputs": {
            artifact_names[path]: {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            for path, payload in data_payloads.items()
        },
    }
    _commit_payloads({**data_payloads, paths.report_json: _json_payload(report)})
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
        dbaasp_path=resolve_path(base_dir, str(inputs["dbaasp_path"])),
        hemopi2_dir=resolve_path(base_dir, str(inputs["hemopi2_dir"])),
        esampmic_dir=resolve_path(base_dir, str(inputs["esampmic_dir"])),
        mic_csv=resolve_path(base_dir, str(outputs["mic_csv"])),
        hc50_csv=resolve_path(base_dir, str(outputs["hc50_csv"])),
        split_csv=resolve_path(base_dir, str(outputs["mic_split_manifest"])),
        report_json=resolve_path(base_dir, str(outputs["report_json"])),
    )
    return config, paths


def _run_download(config_path: str | Path) -> dict[str, Any]:
    config, paths = _load_build_settings(config_path)
    download = _require_mapping(config.get("download"), "download")
    specs = QMAP_FILES
    existing = tuple(spec for spec in specs if (paths.dbaasp_path.parent / spec.filename).exists())
    verified = _verify_qmap_files(paths.dbaasp_path.parent, existing)
    missing = tuple(spec for spec in specs if spec not in existing)
    downloaded = download_qmap(
        paths.dbaasp_path.parent,
        timeout_seconds=float(download.get("timeout_seconds", 60.0)),
        max_bytes_per_file=int(download.get("max_bytes_per_file", 32 * 1024 * 1024)),
        file_specs=missing,
    )["files"] if missing else {}
    return {"revision": QMAP_REVISION, "files": {**verified, **downloaded}}


def _run_build(config_path: str | Path) -> dict[str, Any]:
    config, paths = _load_build_settings(config_path)
    filters = _require_mapping(config.get("filters"), "filters")
    return build_property_data(
        dbaasp_path=paths.dbaasp_path,
        hemopi2_dir=paths.hemopi2_dir,
        esampmic_dir=paths.esampmic_dir,
        mic_output=paths.mic_csv,
        split_output=paths.split_csv,
        hc50_output=paths.hc50_csv,
        report_output=paths.report_json,
        minimum_length=int(filters.get("minimum_length", 5)),
        maximum_length=int(filters.get("maximum_length", 60)),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download pinned reference data or prepare measured property labels."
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
