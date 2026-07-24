"""Expand EF, ES, and PA MIC tables from traceable public databases.

The script keeps the existing rows, adds only previously unseen sequences, and
uses exact, uncensored MIC measurements. All output concentrations are in
micromolar and ``Activity`` remains ``-log10(MIC_uM)``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import tempfile
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable, Mapping, Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
DRAMP_URL = (
    "https://dramp.cpu-bioinfor.org/downloads/download.php?"
    "filename=download_data/DRAMP3.0_new/general_amps.txt"
)
DBAASP_BASE_URL = "https://dbaasp.org"
CANONICAL_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
SPECIES = {
    "EF": {
        "name": "Enterococcus faecium",
        "aliases": ("Enterococcus faecium", "E. faecium"),
        "snapshot_max_id": 22018,
    },
    "ES": {
        "name": "Staphylococcus epidermidis",
        "aliases": ("Staphylococcus epidermidis", "S. epidermidis"),
        "snapshot_max_id": 21537,
    },
    "PA": {
        "name": "Pseudomonas aeruginosa",
        "aliases": ("Pseudomonas aeruginosa", "P. aeruginosa"),
        "snapshot_max_id": 22062,
    },
}
OUTPUT_COLUMNS = (
    "ID",
    "Database_ID",
    "Sequence",
    "Activity",
    "Source",
)
MIC_PATTERN = re.compile(
    r"\bMIC(?!\d)\s*(?:=|:)?\s*"
    r"([<>≤≥~]?\s*\d+(?:\.\d+)?"
    r"(?:\s*[-–]\s*\d+(?:\.\d+)?)?)\s*"
    r"(ng/ml|[µμu]g/ml|[µμu]M|mg/L)",
    re.IGNORECASE,
)
AVERAGE_RESIDUE_MASSES = {
    "A": 89.094,
    "R": 174.203,
    "N": 132.119,
    "D": 133.104,
    "C": 121.154,
    "E": 147.131,
    "Q": 146.146,
    "G": 75.067,
    "H": 155.156,
    "I": 131.175,
    "L": 131.175,
    "K": 146.189,
    "M": 149.208,
    "F": 165.192,
    "P": 115.132,
    "S": 105.093,
    "T": 119.119,
    "W": 204.228,
    "Y": 181.191,
    "V": 117.148,
}


@dataclass(frozen=True)
class Measurement:
    sequence: str
    mic_um: float
    source: str
    database_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_DIR / "data",
        help="Directory containing EF.csv, ES.csv, and PA.csv.",
    )
    parser.add_argument(
        "--dramp-file",
        type=Path,
        help="Optional previously downloaded DRAMP general_amps.txt.",
    )
    parser.add_argument(
        "--skip-dbaasp",
        action="store_true",
        help="Do not query records added after the local DBAASP snapshot.",
    )
    return parser.parse_args()


def _request_bytes(url: str, *, timeout: int = 120) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "amp-iterative-gen-data-curation/1.0"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _request_json(
    endpoint: str,
    parameters: Mapping[str, object] | None = None,
) -> object:
    query = urllib.parse.urlencode(parameters or {})
    suffix = f"?{query}" if query else ""
    payload = _request_bytes(f"{DBAASP_BASE_URL}/{endpoint}{suffix}", timeout=60)
    return json.loads(payload.decode("utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_standard_sequence(sequence: str) -> bool:
    return (
        5 <= len(sequence) <= 60
        and set(sequence).issubset(CANONICAL_AMINO_ACIDS)
    )


def _molecular_weight(sequence: str, *, amidated: bool = False) -> float:
    mass = sum(AVERAGE_RESIDUE_MASSES[residue] for residue in sequence)
    mass -= 18.015 * (len(sequence) - 1)
    if amidated:
        mass -= 0.984
    return mass


def _parse_exact_value(text: str) -> float | None:
    compact = text.replace(" ", "")
    if any(symbol in compact for symbol in ("<", ">", "≤", "≥", "~", "-", "–")):
        return None
    try:
        value = float(compact)
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0.0 else None


def _to_micromolar(
    value: float,
    unit: str,
    sequence: str,
    *,
    amidated: bool,
) -> float | None:
    normalized_unit = unit.lower().replace("μ", "µ")
    if normalized_unit in {"µm", "um"}:
        result = value
    else:
        mass = _molecular_weight(sequence, amidated=amidated)
        if normalized_unit in {"µg/ml", "ug/ml", "mg/l"}:
            result = value * 1000.0 / mass
        elif normalized_unit == "ng/ml":
            result = value / mass
        else:
            return None
    if not math.isfinite(result) or not 0.0 < result <= 10_000.0:
        return None
    return result


def _next_row_index(rows: Sequence[Mapping[str, str]], prefix: str) -> int:
    indices = []
    for row in rows:
        match = re.fullmatch(rf"{re.escape(prefix)}_(\d+)", row.get("ID", ""))
        if match:
            indices.append(int(match.group(1)))
    return max(indices, default=-1) + 1


def _normalize_existing_rows(
    rows: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    normalized = []
    for row in rows:
        activity = float(row["Activity"])
        database_id = row.get("Database_ID", "").strip()
        legacy_dbaasp_id = row.get("DBAASP_ID", "").strip()
        if not database_id and legacy_dbaasp_id:
            database_id = ";".join(
                f"DBAASP:{identifier.strip()}"
                for identifier in legacy_dbaasp_id.split(";")
                if identifier.strip()
            )
        normalized.append(
            {
                "ID": row["ID"],
                "Database_ID": database_id,
                "Sequence": row["Sequence"].strip().upper(),
                "Activity": f"{activity:.15g}",
                "Source": row.get("Source") or "DBAASP_snapshot",
            }
        )
    return normalized


def _aggregate_new_measurements(
    measurements: Iterable[Measurement],
    *,
    existing_sequences: set[str],
) -> list[Measurement]:
    grouped: dict[str, list[Measurement]] = defaultdict(list)
    for measurement in measurements:
        if measurement.sequence not in existing_sequences:
            grouped[measurement.sequence].append(measurement)
    aggregated = []
    for sequence, values in sorted(grouped.items()):
        mic_um = statistics.median(value.mic_um for value in values)
        sources = sorted({value.source for value in values})
        database_ids = sorted(
            {
                identifier
                for value in values
                for identifier in value.database_id.split(";")
                if identifier
            }
        )
        aggregated.append(
            Measurement(
                sequence=sequence,
                mic_um=mic_um,
                source="+".join(sources),
                database_id=";".join(database_ids),
            )
        )
    return aggregated


def _dramp_measurements(
    path: Path,
    *,
    aliases: Sequence[str],
) -> list[Measurement]:
    results = []
    with path.open(encoding="utf-8") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        for row in rows:
            sequence = row["Sequence"].strip().upper()
            if not _is_standard_sequence(sequence):
                continue
            form = row["Linear/Cyclic/Branched"].strip().lower()
            n_terminal = row["N-terminal_Modification"].strip().lower()
            c_terminal = row["C-terminal_Modification"].strip().lower()
            simple_n_terminal = n_terminal in {
                "",
                "free",
                "not found",
                "not mentioned",
                "not metioned clearly",
            }
            simple_c_terminal = c_terminal in {
                "",
                "free",
                "amidation",
                "not found",
                "not mentioned",
                "not metioned clearly",
            }
            target = row["Target_Organism"]
            for match in re.finditer(r"([^()]*)\(([^()]*)\)", target):
                label = re.split(r"[,;#]", match.group(1))[-1]
                if not any(alias.lower() in label.lower() for alias in aliases):
                    continue
                mic_match = MIC_PATTERN.search(match.group(2))
                if mic_match is None:
                    continue
                value = _parse_exact_value(mic_match.group(1))
                if value is None:
                    continue
                unit = mic_match.group(2)
                if unit.lower().replace("μ", "µ") not in {"µm", "um"}:
                    if (
                        not form.startswith("linear")
                        or not simple_n_terminal
                        or not simple_c_terminal
                    ):
                        continue
                mic_um = _to_micromolar(
                    value,
                    unit,
                    sequence,
                    amidated=c_terminal == "amidation",
                )
                if mic_um is not None:
                    results.append(
                        Measurement(
                            sequence=sequence,
                            mic_um=mic_um,
                            source="DRAMP_3.0",
                            database_id=f"DRAMP:{row['DRAMP_ID']}",
                        )
                    )
    return results


def _dbaasp_peptide_ids(
    target_species: str,
    *,
    minimum_id: int,
) -> list[int]:
    records = []
    offset = 0
    while True:
        payload = _request_json(
            "peptides",
            {
                "offset": offset,
                "limit": 500,
                "targetSpecies.value": target_species,
            },
        )
        if not isinstance(payload, dict):
            raise RuntimeError("DBAASP search returned an invalid response.")
        data = payload["data"]
        records.extend(data)
        if len(records) >= int(payload["totalCount"]):
            break
        offset += len(data)
    return sorted(
        int(row["id"])
        for row in records
        if int(row["id"]) > minimum_id
    )


def _dbaasp_card(peptide_id: int) -> Mapping[str, object]:
    card = _request_json(f"peptides/{peptide_id}")
    if not isinstance(card, dict):
        raise RuntimeError(f"DBAASP peptide {peptide_id} returned invalid JSON.")
    return card


def _terminus_name(value: object) -> str:
    if not isinstance(value, Mapping):
        return ""
    return str(value.get("name", "")).strip().lower()


def _dbaasp_measurements(
    target_species: str,
    *,
    minimum_id: int,
) -> list[Measurement]:
    peptide_ids = _dbaasp_peptide_ids(
        target_species,
        minimum_id=minimum_id,
    )
    with ThreadPoolExecutor(max_workers=8) as executor:
        cards = list(executor.map(_dbaasp_card, peptide_ids))

    results = []
    for card in cards:
        sequence = str(card.get("sequence", "")).strip().upper()
        complexity = card.get("complexity")
        complexity_name = (
            str(complexity.get("name", ""))
            if isinstance(complexity, Mapping)
            else ""
        )
        if (
            not _is_standard_sequence(sequence)
            or complexity_name.lower() != "monomer"
            or card.get("unusualAminoAcids")
            or card.get("intrachainBonds")
            or card.get("interchainBonds")
        ):
            continue
        n_terminal = _terminus_name(card.get("nTerminus"))
        c_terminal = _terminus_name(card.get("cTerminus"))
        if n_terminal not in {"", "free"} or c_terminal not in {
            "",
            "free",
            "amd",
        }:
            continue
        for activity in card.get("targetActivities") or ():
            group = activity.get("activityMeasureGroup") or {}
            target = activity.get("targetSpecies") or {}
            if (
                str(group.get("name", "")).upper() != "MIC"
                or not str(target.get("name", "")).startswith(target_species)
            ):
                continue
            concentration = str(activity.get("concentration", ""))
            central_value = concentration.split("±", maxsplit=1)[0]
            value = _parse_exact_value(central_value)
            unit = str((activity.get("unit") or {}).get("name", ""))
            if value is None or not unit:
                continue
            mic_um = _to_micromolar(
                value,
                unit,
                sequence,
                amidated=c_terminal == "amd",
            )
            if mic_um is None:
                continue
            peptide_id = str(card["id"])
            results.append(
                Measurement(
                    sequence=sequence,
                    mic_um=mic_um,
                    source="DBAASP_current",
                    database_id=f"DBAASP:{peptide_id}",
                )
            )
    return results


def _write_species_table(
    path: Path,
    *,
    code: str,
    target_species: str,
    new_measurements: Sequence[Measurement],
) -> dict[str, object]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    normalized = _normalize_existing_rows(rows)
    database_ids_by_sequence: dict[str, set[str]] = defaultdict(set)
    for measurement in new_measurements:
        database_ids_by_sequence[measurement.sequence].update(
            identifier
            for identifier in measurement.database_id.split(";")
            if identifier
        )
    for row in normalized:
        if not row["Database_ID"]:
            row["Database_ID"] = ";".join(
                sorted(database_ids_by_sequence[row["Sequence"]])
            )
    existing_sequences = {row["Sequence"] for row in normalized}
    aggregated = _aggregate_new_measurements(
        new_measurements,
        existing_sequences=existing_sequences,
    )
    next_index = _next_row_index(normalized, code)
    for offset, measurement in enumerate(aggregated):
        normalized.append(
            {
                "ID": f"{code}_{next_index + offset}",
                "Database_ID": measurement.database_id,
                "Sequence": measurement.sequence,
                "Activity": f"{-math.log10(measurement.mic_um):.15g}",
                "Source": measurement.source,
            }
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=OUTPUT_COLUMNS,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(normalized)
    added_rows = [
        row for row in normalized if row["Source"] != "DBAASP_snapshot"
    ]
    return {
        "target_species": target_species,
        "rows_before": len(normalized) - len(added_rows),
        "rows_added": len(added_rows),
        "rows_after": len(normalized),
        "unique_sequences_after": len({row["Sequence"] for row in normalized}),
        "added_by_source": {
            source: sum(source in row["Source"].split("+") for row in added_rows)
            for source in ("DBAASP_current", "DRAMP_3.0")
        },
    }


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    retrieval_date = date.today().isoformat()
    temporary_directory: tempfile.TemporaryDirectory[str] | None = None
    if args.dramp_file is None:
        temporary_directory = tempfile.TemporaryDirectory()
        dramp_path = Path(temporary_directory.name) / "general_amps.txt"
        dramp_path.write_bytes(_request_bytes(DRAMP_URL))
    else:
        dramp_path = args.dramp_file.expanduser().resolve()
    if not dramp_path.is_file():
        raise FileNotFoundError(f"DRAMP source file was not found: {dramp_path}")

    report: dict[str, object] = {
        "retrieved": retrieval_date,
        "activity_definition": "Activity=-log10(MIC_uM)",
        "selection": (
            "canonical 5-60 aa monomers; exact uncensored MIC; reliable unit "
            "conversion; median across retained measurements; add unseen sequences"
        ),
        "sources": {
            "DRAMP": {
                "url": DRAMP_URL,
                "version": "DRAMP 3.0 download page current at retrieval",
                "sha256": _sha256(dramp_path),
                "license": "CC BY 4.0",
            },
            "DBAASP": {
                "url": DBAASP_BASE_URL,
                "selection": "records after the maximum ID in the local snapshot",
                "acknowledgement_required": True,
            },
        },
        "species": {},
    }
    for code, details in SPECIES.items():
        dramp = _dramp_measurements(
            dramp_path,
            aliases=details["aliases"],
        )
        dbaasp = (
            []
            if args.skip_dbaasp
            else _dbaasp_measurements(
                str(details["name"]),
                minimum_id=int(details["snapshot_max_id"]),
            )
        )
        report["species"][code] = _write_species_table(
            data_dir / f"{code}.csv",
            code=code,
            target_species=str(details["name"]),
            new_measurements=[*dbaasp, *dramp],
        )
    report_path = data_dir / "mic_expansion_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report["species"], indent=2, ensure_ascii=False))
    print(f"Wrote audit report to {report_path}")
    if temporary_directory is not None:
        temporary_directory.cleanup()


if __name__ == "__main__":
    main()
