"""Compare generated-peptide properties and benchmark STCH-AMP against real-AMP."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from amp_iterative_gen.versions.baseline.analysis.compare.evaluation.properties import calculate_properties
from amp_iterative_gen.versions.baseline.amp_iterative_gen.sequence.sequence_constraints import (
    CANONICAL_AMINO_ACIDS,
    HYDROPHOBIC_AMINO_ACIDS,
)


METHOD_ORDER = (
    "OurMethod",
    "MOFormer",
    "PepZOO",
    "SoftPrompt-MCLAMP",
    "HydrAMP",
    "PepGAN",
    "PepCVAE",
    "BasicCVAE",
    "LSTM",
    "Random",
)
METHOD_COLORS = {
    "OurMethod": "#0072B2",
    "MOFormer": "#AA4499",
    "PepZOO": "#EE7733",
    "SoftPrompt-MCLAMP": "#E69F00",
    "HydrAMP": "#56B4E9",
    "PepGAN": "#009E73",
    "PepCVAE": "#D55E00",
    "BasicCVAE": "#CC79A7",
    "LSTM": "#F0E442",
    "Random": "#767676",
}
METHOD_LABELS = {
    "OurMethod": "STCH-AMP",
    "SoftPrompt-MCLAMP": "SoftPrompt-\nMCLAMP",
}
REFERENCE_SOURCES = ("real-AMP", "OurMethod")
REFERENCE_COLORS = {"real-AMP": "#8A8A8A", "OurMethod": "#0072B2"}
REFERENCE_LABELS = {"real-AMP": "real-AMP", "OurMethod": "STCH-AMP"}
PROPERTY_COLUMNS = (
    "length",
    "charge_ph7",
    "isoelectric_point",
    "hydrophobicity_eisenberg",
    "hydrophobic_fraction",
    "hydrophobic_moment_eisenberg",
)
PROPERTY_LABELS = {
    "length": "Length (aa)",
    "charge_ph7": "Net charge (pH 7)",
    "isoelectric_point": "Isoelectric point",
    "hydrophobicity_eisenberg": "Hydrophobicity (Eisenberg)",
    "hydrophobic_fraction": "Hydrophobic fraction",
    "hydrophobic_moment_eisenberg": "Hydrophobic moment",
}
AMINO_ACIDS = tuple(CANONICAL_AMINO_ACIDS)
VALUE_COLUMNS = (
    "source",
    "sequence",
    *PROPERTY_COLUMNS,
    *(f"composition_{residue}" for residue in AMINO_ACIDS),
)
REFERENCE_SUMMARY_COLUMNS = (
    "metric",
    "statistic",
    "real_amp_n",
    "real_amp_center",
    "real_amp_q1",
    "real_amp_q3",
    "ourmethod_n",
    "ourmethod_center",
    "ourmethod_q1",
    "ourmethod_q3",
    "difference_ourmethod_minus_real_amp",
    "ci95_lower",
    "ci95_upper",
    "cliffs_delta_ourmethod_minus_real_amp",
)
METHOD_SUMMARY_COLUMNS = (
    "method",
    "metric",
    "statistic",
    "n",
    "center",
    "q1",
    "q3",
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[7]


def _resolve(root: Path, raw_path: object) -> Path:
    path = Path(str(raw_path))
    return path if path.is_absolute() else root / path


def _figure_method_order(config: Mapping[str, object]) -> Tuple[str, ...]:
    """Return configured methods that should appear in generated-method figures."""

    method_configs = [dict(config["our_method"])]
    method_configs.extend(dict(item) for item in config["baselines"])
    visibility: Dict[str, bool] = {}
    for method_config in method_configs:
        method = str(method_config["method"])
        show_in_figures = method_config.get("show_in_figures", True)
        if not isinstance(show_in_figures, bool):
            raise ValueError(f"{method}.show_in_figures must be a boolean.")
        visibility[method] = show_in_figures
    if set(visibility) != set(METHOD_ORDER) or len(visibility) != len(METHOD_ORDER):
        raise ValueError("Configured methods do not match the physicochemical methods.")
    visible_methods = tuple(method for method in METHOD_ORDER if visibility[method])
    if not visible_methods:
        raise ValueError("At least one method must be enabled for figures.")
    return visible_methods


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> Tuple[Tuple[str, ...], List[Dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file does not exist: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {path}")
        return tuple(reader.fieldnames), list(reader)


def _dbaasp_rejection_reason(
    record: Mapping[str, object],
    *,
    sequence_field: str,
    minimum_length: int,
    maximum_length: int,
) -> Optional[str]:
    sequence = record.get(sequence_field)
    if not isinstance(sequence, str) or not sequence:
        return "missing_sequence"
    if sequence != sequence.upper():
        return "not_uppercase"
    if not set(sequence).issubset(CANONICAL_AMINO_ACIDS):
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


def load_dbaasp_sequences(
    path: Path,
    *,
    sequence_field: str,
    minimum_length: int,
    maximum_length: int,
) -> Tuple[List[str], Dict[str, object]]:
    """Load unique, unmodified linear DBAASP sequences supported by the analysis."""

    if not path.is_file():
        raise FileNotFoundError(f"DBAASP JSON file does not exist: {path}")
    if minimum_length < 1 or maximum_length < minimum_length:
        raise ValueError("DBAASP lengths must satisfy 1 <= minimum_length <= maximum_length.")
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError(f"Expected a JSON list of DBAASP records in {path}.")

    accepted: List[str] = []
    rejected: Counter[str] = Counter()
    for record in records:
        reason = _dbaasp_rejection_reason(
            record,
            sequence_field=sequence_field,
            minimum_length=minimum_length,
            maximum_length=maximum_length,
        )
        if reason is not None:
            rejected[reason] += 1
            continue
        accepted.append(str(record[sequence_field]))

    sequences = list(dict.fromkeys(accepted))
    if not sequences:
        raise ValueError(f"No DBAASP sequence passed the configured filters in {path}.")
    return sequences, {
        "input_records": len(records),
        "accepted_records": len(accepted),
        "unique_sequences": len(sequences),
        "duplicate_records_removed": len(accepted) - len(sequences),
        "rejected_records": len(records) - len(accepted),
        "rejection_reasons": dict(sorted(rejected.items())),
    }


def _load_fasta_sequences(
    path: Path,
    *,
    minimum_length: int,
    maximum_length: int,
) -> Tuple[List[str], Dict[str, object]]:
    """Load unique canonical sequences from a local FASTA snapshot."""

    if not path.is_file():
        raise FileNotFoundError(f"FASTA file does not exist: {path}")
    if minimum_length < 1 or maximum_length < minimum_length:
        raise ValueError("FASTA lengths must satisfy 1 <= minimum_length <= maximum_length.")

    records: List[str] = []
    sequence_lines: List[str] = []
    saw_header = False
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if saw_header and sequence_lines:
                    records.append("".join(sequence_lines))
                sequence_lines = []
                saw_header = True
                continue
            if not saw_header:
                raise ValueError(f"{path} contains sequence text before its first FASTA header.")
            sequence_lines.append(line)
    if saw_header and sequence_lines:
        records.append("".join(sequence_lines))
    if not records:
        raise ValueError(f"No FASTA sequences were found in {path}.")

    accepted: List[str] = []
    rejected: Counter[str] = Counter()
    for sequence in records:
        if sequence != sequence.upper():
            rejected["not_uppercase"] += 1
        elif not set(sequence).issubset(CANONICAL_AMINO_ACIDS):
            rejected["nonstandard_residue"] += 1
        elif not minimum_length <= len(sequence) <= maximum_length:
            rejected["outside_length_range"] += 1
        else:
            accepted.append(sequence)

    sequences = list(dict.fromkeys(accepted))
    if not sequences:
        raise ValueError(f"No FASTA sequence passed the configured filters in {path}.")
    return sequences, {
        "input_records": len(records),
        "accepted_records": len(accepted),
        "unique_sequences": len(sequences),
        "duplicate_records_removed": len(accepted) - len(sequences),
        "rejected_records": len(records) - len(accepted),
        "rejection_reasons": dict(sorted(rejected.items())),
        "terminal_and_bond_metadata_available": False,
    }


def load_real_amp_sequences(
    config: Mapping[str, object],
    *,
    root: Path,
) -> Tuple[List[str], List[Dict[str, object]]]:
    """Build one de-duplicated real-AMP reference from configured source snapshots."""

    real_amp_config = dict(config["real_amp"])
    minimum_length = int(real_amp_config["minimum_length"])
    maximum_length = int(real_amp_config["maximum_length"])
    raw_sources = real_amp_config.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("real_amp.sources must be a non-empty list.")

    sequences: List[str] = []
    seen: set[str] = set()
    reports: List[Dict[str, object]] = []
    source_names: set[str] = set()
    for raw_source in raw_sources:
        source = dict(raw_source)
        name = str(source["name"])
        if name in source_names:
            raise ValueError(f"Duplicate real-AMP source name: {name!r}.")
        source_names.add(name)
        path = _resolve(root, source["path"])
        source_format = str(source["format"])
        if source_format == "dbaasp_json":
            source_sequences, filter_report = load_dbaasp_sequences(
                path,
                sequence_field=str(source["sequence_field"]),
                minimum_length=minimum_length,
                maximum_length=maximum_length,
            )
            metadata_filter = "unmodified termini and unbonded linear peptides"
        elif source_format == "fasta":
            source_sequences, filter_report = _load_fasta_sequences(
                path,
                minimum_length=minimum_length,
                maximum_length=maximum_length,
            )
            metadata_filter = "not available in FASTA; sequence-level filters only"
        else:
            raise ValueError(
                f"Unsupported real-AMP source format for {name!r}: {source_format!r}."
            )

        duplicates_across_sources = sum(sequence in seen for sequence in source_sequences)
        sequences.extend(sequence for sequence in source_sequences if sequence not in seen)
        seen.update(source_sequences)
        reports.append(
            {
                "name": name,
                "format": source_format,
                "path": str(path.relative_to(root)),
                "sha256": _sha256(path),
                "snapshot_revision": str(source["snapshot_revision"]),
                "metadata_filter": metadata_filter,
                "filter_report": filter_report,
                "duplicates_already_seen": duplicates_across_sources,
            }
        )

    if not sequences:
        raise ValueError("The configured real-AMP sources produced no unique sequences.")
    return sequences, reports


def _load_ourmethod_sequences(
    config: Mapping[str, object],
    *,
    root: Path,
    experiment: str,
) -> Tuple[Path, List[str]]:
    our_method = dict(config["our_method"])
    path = _resolve(
        root,
        str(our_method["path_template"]).format(experiment=experiment),
    )
    fieldnames, rows = _read_csv(path)
    sequence_column = str(our_method["sequence_column"])
    ranking_column = str(our_method["ranking_column"])
    for column in (sequence_column, ranking_column):
        if column not in fieldnames:
            raise ValueError(f"{path} is missing required column {column!r}.")

    ranked_rows: List[Tuple[float, Dict[str, str]]] = []
    for row_number, row in enumerate(rows, start=2):
        try:
            score = float(row[ranking_column])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{path}:{row_number} has a non-numeric {ranking_column!r}."
            ) from error
        if not math.isfinite(score):
            raise ValueError(f"{path}:{row_number} has a non-finite ranking score.")
        ranked_rows.append((score, row))
    ranked_rows.sort(key=lambda item: item[0])

    comparison_count = int(config["comparison_count"])
    if comparison_count < 1:
        raise ValueError("comparison_count must be positive.")
    if len(ranked_rows) < comparison_count:
        raise ValueError(
            f"{path} supplies {len(ranked_rows)} candidates; {comparison_count} required."
        )

    sequences: List[str] = []
    for _, row in ranked_rows[:comparison_count]:
        sequence = str(row[sequence_column]).strip()
        if not sequence:
            raise ValueError(f"{path} contains an empty selected sequence.")
        if sequence != sequence.upper():
            raise ValueError(f"{path} contains a non-uppercase selected sequence.")
        if not set(sequence).issubset(CANONICAL_AMINO_ACIDS):
            raise ValueError(f"{path} contains a non-canonical selected sequence.")
        sequences.append(sequence)
    if len(set(sequences)) != len(sequences):
        raise ValueError("Selected OurMethod sequences must be unique.")
    return path, sequences


def _load_ourmethod_reference_sequences(
    config: Mapping[str, object],
    *,
    root: Path,
    experiment: str,
) -> Tuple[Path, List[str]]:
    """Load every unique raw OurMethod candidate for real-AMP reference figures."""

    our_method = dict(config["our_method"])
    path_template = our_method.get("reference_path_template")
    if not isinstance(path_template, str) or not path_template:
        raise ValueError("our_method.reference_path_template must be a non-empty string.")
    path = _resolve(root, path_template.format(experiment=experiment))
    fieldnames, rows = _read_csv(path)
    sequence_column = str(our_method["sequence_column"])
    if sequence_column not in fieldnames:
        raise ValueError(f"{path} is missing required column {sequence_column!r}.")

    sequences: List[str] = []
    for row_number, row in enumerate(rows, start=2):
        sequence = str(row[sequence_column]).strip()
        if not sequence:
            raise ValueError(f"{path}:{row_number} contains an empty sequence.")
        if sequence != sequence.upper():
            raise ValueError(f"{path}:{row_number} contains a non-uppercase sequence.")
        if not set(sequence).issubset(CANONICAL_AMINO_ACIDS):
            raise ValueError(f"{path}:{row_number} contains a non-canonical sequence.")
        sequences.append(sequence)
    if not sequences:
        raise ValueError(f"{path} contains no raw OurMethod candidates.")
    if len(set(sequences)) != len(sequences):
        raise ValueError(f"{path} contains duplicate raw OurMethod candidates.")
    return path, sequences


def _load_fixed_sequences(
    path: Path,
    *,
    method: str,
    sequence_column: str,
    count: int,
) -> List[str]:
    """Load one fixed generated cohort without imposing a length boundary."""

    fieldnames, rows = _read_csv(path)
    if sequence_column not in fieldnames:
        raise ValueError(f"{path} is missing required column {sequence_column!r}.")
    if len(rows) < count:
        raise ValueError(f"{method} supplies {len(rows)} candidates; {count} required.")

    sequences: List[str] = []
    for row_number, row in enumerate(rows[:count], start=2):
        sequence = str(row[sequence_column]).strip()
        if not sequence:
            raise ValueError(f"{path}:{row_number} contains an empty sequence.")
        if sequence != sequence.upper():
            raise ValueError(f"{path}:{row_number} contains a non-uppercase sequence.")
        if not set(sequence).issubset(CANONICAL_AMINO_ACIDS):
            raise ValueError(f"{path}:{row_number} contains a non-canonical sequence.")
        sequences.append(sequence)
    return sequences


def _load_method_cohorts(
    config: Mapping[str, object],
    *,
    root: Path,
    experiment: str,
) -> Tuple[Dict[str, List[str]], List[Dict[str, object]], Path]:
    """Load the eight fixed cohorts used for generated-method comparisons."""

    count = int(config["comparison_count"])
    if count < 1:
        raise ValueError("comparison_count must be positive.")
    our_method_config = dict(config["our_method"])
    our_method_name = str(our_method_config.get("method", "OurMethod"))
    our_method_path, our_method_sequences = _load_ourmethod_sequences(
        config,
        root=root,
        experiment=experiment,
    )
    cohorts = {our_method_name: our_method_sequences}
    reports: List[Dict[str, object]] = [
        {
            "method": our_method_name,
            "path": str(our_method_path.relative_to(root)),
            "sha256": _sha256(our_method_path),
            "n_sequences": len(our_method_sequences),
            "n_unique": len(set(our_method_sequences)),
            "minimum_length": min(map(len, our_method_sequences)),
            "maximum_length": max(map(len, our_method_sequences)),
            "ranking_column": str(our_method_config["ranking_column"]),
            "ranking_direction": "ascending",
        }
    ]
    for raw_baseline in config["baselines"]:
        baseline = dict(raw_baseline)
        method = str(baseline["method"])
        path = _resolve(root, baseline["path"])
        sequences = _load_fixed_sequences(
            path,
            method=method,
            sequence_column=str(baseline.get("sequence_column", "sequence")),
            count=count,
        )
        if method in cohorts:
            raise ValueError(f"Duplicate physicochemical method: {method!r}.")
        cohorts[method] = sequences
        reports.append(
            {
                "method": method,
                "path": str(path.relative_to(root)),
                "sha256": _sha256(path),
                "n_sequences": len(sequences),
                "n_unique": len(set(sequences)),
                "minimum_length": min(map(len, sequences)),
                "maximum_length": max(map(len, sequences)),
                "ranking_column": None,
                "ranking_direction": None,
            }
        )

    if set(cohorts) != set(METHOD_ORDER) or len(cohorts) != len(METHOD_ORDER):
        raise ValueError(
            "Physicochemical methods do not match the fixed figure order; "
            f"found={list(cohorts)}."
        )
    ordered_cohorts = {method: cohorts[method] for method in METHOD_ORDER}
    reports_by_method = {str(report["method"]): report for report in reports}
    ordered_reports = [reports_by_method[method] for method in METHOD_ORDER]
    return ordered_cohorts, ordered_reports, our_method_path


def _sequence_values(source: str, sequence: str) -> Dict[str, object]:
    properties = calculate_properties(sequence)
    counts = Counter(sequence)
    row: Dict[str, object] = {
        "source": source,
        "sequence": sequence,
        "length": properties.length,
        "charge_ph7": properties.charge_ph7,
        "isoelectric_point": properties.isoelectric_point,
        "hydrophobicity_eisenberg": properties.hydrophobicity_eisenberg,
        "hydrophobic_fraction": (
            sum(residue in HYDROPHOBIC_AMINO_ACIDS for residue in sequence)
            / properties.length
        ),
        "hydrophobic_moment_eisenberg": properties.hydrophobic_moment_eisenberg,
    }
    for residue in AMINO_ACIDS:
        row[f"composition_{residue}"] = counts[residue] / properties.length
    return row


def _matrix(
    rows: Sequence[Mapping[str, object]],
    *,
    source: str,
    columns: Sequence[str],
) -> np.ndarray:
    values = [
        [float(row[column]) for column in columns]
        for row in rows
        if row["source"] == source
    ]
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] != len(columns):
        raise ValueError(f"Could not construct the expected value matrix for {source}.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"Non-finite physicochemical values were found for {source}.")
    return matrix


def _cliffs_delta(reference: np.ndarray, generated: np.ndarray) -> float:
    """Return exact Cliff's delta in the direction STCH-AMP minus real-AMP."""

    sorted_reference = np.sort(reference)
    lower = np.searchsorted(sorted_reference, generated, side="left")
    upper = np.searchsorted(sorted_reference, generated, side="right")
    greater_pairs = int(np.sum(lower, dtype=np.int64))
    smaller_pairs = int(np.sum(len(sorted_reference) - upper, dtype=np.int64))
    return float(
        (greater_pairs - smaller_pairs) / (len(reference) * len(generated))
    )


def _bootstrap_difference_ci(
    reference: np.ndarray,
    generated: np.ndarray,
    *,
    statistic: str,
    iterations: int,
    rng: np.random.Generator,
) -> Tuple[float, float]:
    if iterations < 1:
        raise ValueError("bootstrap_iterations must be positive.")
    if statistic == "median":
        reducer = np.median
    elif statistic == "mean":
        reducer = np.mean
    else:
        raise ValueError(f"Unsupported bootstrap statistic: {statistic}")

    differences = np.empty(iterations, dtype=np.float64)
    batch_size = min(100, iterations)
    for start in range(0, iterations, batch_size):
        stop = min(start + batch_size, iterations)
        current_size = stop - start
        reference_indices = rng.integers(
            0,
            len(reference),
            size=(current_size, len(reference)),
        )
        generated_indices = rng.integers(
            0,
            len(generated),
            size=(current_size, len(generated)),
        )
        reference_centers = reducer(reference[reference_indices], axis=1)
        generated_centers = reducer(generated[generated_indices], axis=1)
        differences[start:stop] = generated_centers - reference_centers
    lower, upper = np.quantile(differences, (0.025, 0.975))
    return float(lower), float(upper)


def _summary_row(
    *,
    metric: str,
    statistic: str,
    reference: np.ndarray,
    generated: np.ndarray,
    bootstrap_iterations: int,
    rng: np.random.Generator,
) -> Dict[str, object]:
    reducer = np.median if statistic == "median" else np.mean
    reference_center = float(reducer(reference))
    generated_center = float(reducer(generated))
    reference_q1, reference_q3 = np.quantile(reference, (0.25, 0.75))
    generated_q1, generated_q3 = np.quantile(generated, (0.25, 0.75))
    ci_lower, ci_upper = _bootstrap_difference_ci(
        reference,
        generated,
        statistic=statistic,
        iterations=bootstrap_iterations,
        rng=rng,
    )
    return {
        "metric": metric,
        "statistic": statistic,
        "real_amp_n": len(reference),
        "real_amp_center": reference_center,
        "real_amp_q1": float(reference_q1),
        "real_amp_q3": float(reference_q3),
        "ourmethod_n": len(generated),
        "ourmethod_center": generated_center,
        "ourmethod_q1": float(generated_q1),
        "ourmethod_q3": float(generated_q3),
        "difference_ourmethod_minus_real_amp": generated_center - reference_center,
        "ci95_lower": ci_lower,
        "ci95_upper": ci_upper,
        "cliffs_delta_ourmethod_minus_real_amp": _cliffs_delta(
            reference,
            generated,
        ),
    }


def _build_reference_summary(
    value_rows: Sequence[Mapping[str, object]],
    *,
    bootstrap_iterations: int,
    random_seed: int,
) -> List[Dict[str, object]]:
    rng = np.random.default_rng(random_seed)
    summary: List[Dict[str, object]] = []
    for column in PROPERTY_COLUMNS:
        reference = _matrix(value_rows, source="real-AMP", columns=(column,))[:, 0]
        generated = _matrix(value_rows, source="OurMethod", columns=(column,))[:, 0]
        summary.append(
            _summary_row(
                metric=column,
                statistic="median",
                reference=reference,
                generated=generated,
                bootstrap_iterations=bootstrap_iterations,
                rng=rng,
            )
        )
    for residue in AMINO_ACIDS:
        column = f"composition_{residue}"
        reference = (
            _matrix(value_rows, source="real-AMP", columns=(column,))[:, 0] * 100.0
        )
        generated = _matrix(value_rows, source="OurMethod", columns=(column,))[:, 0] * 100.0
        summary.append(
            _summary_row(
                metric=f"{column}_percent",
                statistic="mean",
                reference=reference,
                generated=generated,
                bootstrap_iterations=bootstrap_iterations,
                rng=rng,
            )
        )
    return summary


def _build_method_summary(
    value_rows: Sequence[Mapping[str, object]],
) -> List[Dict[str, object]]:
    """Summarize every generated method without pairwise significance claims."""

    summary: List[Dict[str, object]] = []
    for method in METHOD_ORDER:
        for column in PROPERTY_COLUMNS:
            values = _matrix(value_rows, source=method, columns=(column,))[:, 0]
            first_quartile, third_quartile = np.quantile(values, (0.25, 0.75))
            summary.append(
                {
                    "method": method,
                    "metric": column,
                    "statistic": "median",
                    "n": len(values),
                    "center": float(np.median(values)),
                    "q1": float(first_quartile),
                    "q3": float(third_quartile),
                }
            )
        for residue in AMINO_ACIDS:
            column = f"composition_{residue}"
            values = (
                _matrix(value_rows, source=method, columns=(column,))[:, 0]
                * 100.0
            )
            first_quartile, third_quartile = np.quantile(values, (0.25, 0.75))
            summary.append(
                {
                    "method": method,
                    "metric": f"{column}_percent",
                    "statistic": "mean",
                    "n": len(values),
                    "center": float(np.mean(values)),
                    "q1": float(first_quartile),
                    "q3": float(third_quartile),
                }
            )
    return summary


def _figure_style() -> Dict[str, object]:
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }


def _save_figure(figure: object, stem: Path, *, dpi: int) -> Tuple[Path, Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    temporary_pdf = pdf_path.with_suffix(".pdf.tmp")
    temporary_png = png_path.with_suffix(".png.tmp")
    figure.savefig(temporary_pdf, format="pdf", dpi=dpi, facecolor="white")
    figure.savefig(temporary_png, format="png", dpi=dpi, facecolor="white")
    temporary_pdf.replace(pdf_path)
    temporary_png.replace(png_path)
    plt.close(figure)
    return pdf_path, png_path


def _plot_real_amp_composition(
    value_rows: Sequence[Mapping[str, object]],
    *,
    output_stem: Path,
    dpi: int,
) -> Tuple[Path, Path]:
    """Plot residue fractions for real-AMP and all raw STCH-AMP candidates."""

    columns = tuple(f"composition_{residue}" for residue in AMINO_ACIDS)
    reference = _matrix(value_rows, source="real-AMP", columns=columns).mean(axis=0)
    generated = _matrix(value_rows, source="OurMethod", columns=columns).mean(axis=0)
    counts = {
        source: sum(row["source"] == source for row in value_rows)
        for source in REFERENCE_SOURCES
    }
    positions = np.arange(len(AMINO_ACIDS), dtype=np.float64)
    with plt.rc_context(_figure_style()):
        figure, axis = plt.subplots(figsize=(7.2, 3.6))
        bar_width = 0.36
        axis.bar(
            positions - bar_width / 2.0,
            reference,
            color=REFERENCE_COLORS["real-AMP"],
            width=bar_width,
            label=f"real-AMP (n={counts['real-AMP']:,})",
        )
        axis.bar(
            positions + bar_width / 2.0,
            generated,
            color=REFERENCE_COLORS["OurMethod"],
            width=bar_width,
            label=f"{REFERENCE_LABELS['OurMethod']} (n={counts['OurMethod']:,})",
        )
        axis.set_xticks(positions, AMINO_ACIDS)
        axis.set_ylabel("Fraction")
        axis.set_xlim(-0.65, len(AMINO_ACIDS) - 0.35)
        axis.set_ylim(bottom=0.0)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        legend = axis.legend(frameon=False, ncols=2, loc="upper right")
        for text in legend.get_texts():
            if text.get_text().startswith("STCH-AMP"):
                text.set_color(REFERENCE_COLORS["OurMethod"])
                text.set_fontweight("bold")
        figure.subplots_adjust(left=0.10, right=0.99, bottom=0.12, top=0.98)
        return _save_figure(figure, output_stem, dpi=dpi)


def _plot_real_amp_properties(
    value_rows: Sequence[Mapping[str, object]],
    *,
    output_stem: Path,
    raw_points_per_group: int,
    random_seed: int,
    dpi: int,
) -> Tuple[Path, Path]:
    if raw_points_per_group < 0:
        raise ValueError("raw_points_per_group must be non-negative.")
    rng = np.random.default_rng(random_seed)
    positions = np.arange(len(REFERENCE_SOURCES), dtype=np.float64)
    counts = {
        source: sum(row["source"] == source for row in value_rows)
        for source in REFERENCE_SOURCES
    }
    with plt.rc_context(_figure_style()):
        figure, axes = plt.subplots(2, 3, figsize=(9.6, 5.7))
        for axis, column in zip(axes.flat, PROPERTY_COLUMNS):
            datasets = [
                _matrix(value_rows, source=source, columns=(column,))[:, 0]
                for source in REFERENCE_SOURCES
            ]
            violins = axis.violinplot(
                datasets,
                positions=positions,
                widths=0.72,
                showmeans=False,
                showmedians=False,
                showextrema=False,
            )
            for body, position, source in zip(
                violins["bodies"],
                positions,
                REFERENCE_SOURCES,
            ):
                vertices = body.get_paths()[0].vertices
                vertices[:, 0] = np.minimum(vertices[:, 0], position - 0.03)
                body.set_facecolor(REFERENCE_COLORS[source])
                body.set_edgecolor("none")
                body.set_alpha(0.48)

            boxes = axis.boxplot(
                datasets,
                positions=positions,
                widths=0.12,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                medianprops={"color": "black", "linewidth": 1.0},
                whiskerprops={"color": "#444444", "linewidth": 0.75},
                capprops={"color": "#444444", "linewidth": 0.75},
            )
            for box, source in zip(boxes["boxes"], REFERENCE_SOURCES):
                box.set_facecolor("white")
                box.set_edgecolor(REFERENCE_COLORS[source])
                box.set_linewidth(1.0)

            for position, source, values in zip(
                positions,
                REFERENCE_SOURCES,
                datasets,
            ):
                point_count = min(raw_points_per_group, len(values))
                if point_count == 0:
                    continue
                selected = rng.choice(len(values), size=point_count, replace=False)
                x_values = position + rng.uniform(0.08, 0.28, size=point_count)
                axis.scatter(
                    x_values,
                    values[selected],
                    s=3.5,
                    color=REFERENCE_COLORS[source],
                    alpha=0.24,
                    linewidths=0.0,
                    rasterized=True,
                )

            axis.set_xticks(
                positions,
                [
                    f"{REFERENCE_LABELS.get(source, source)}\n(n={counts[source]:,})"
                    for source in REFERENCE_SOURCES
                ],
            )
            for tick_label, source in zip(axis.get_xticklabels(), REFERENCE_SOURCES):
                if source == "OurMethod":
                    tick_label.set_color(REFERENCE_COLORS[source])
                    tick_label.set_fontweight("bold")
            axis.set_ylabel(PROPERTY_LABELS[column])
            axis.set_xlim(-0.48, len(REFERENCE_SOURCES) - 0.55)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
        figure.subplots_adjust(
            left=0.12,
            right=0.99,
            bottom=0.10,
            top=0.98,
            wspace=0.36,
            hspace=0.34,
        )
        return _save_figure(figure, output_stem, dpi=dpi)


def _plot_method_composition(
    value_rows: Sequence[Mapping[str, object]],
    *,
    output_stem: Path,
    dpi: int,
    method_order: Sequence[str],
) -> Tuple[Path, Path]:
    """Plot mean amino-acid composition for all generated methods."""

    from matplotlib import font_manager

    font_manager.fontManager.addfont(str(Path(__file__).resolve().parents[7] / "Arial.ttf"))
    columns = tuple(f"composition_{residue}" for residue in AMINO_ACIDS)
    composition = np.asarray(
        [
            _matrix(value_rows, source=method, columns=columns).mean(axis=0)
            * 100.0
            for method in method_order
        ],
        dtype=np.float64,
    )
    style = _figure_style()
    style.update({
        "font.size": 15.0,
        "axes.labelsize": 19.0,
        "xtick.labelsize": 15.0,
        "ytick.labelsize": 15.0,
        "axes.linewidth": 1.5,
    })
    with plt.rc_context(style):
        figure, axis = plt.subplots(figsize=(12.0, 6.0))
        image = axis.imshow(
            composition,
            aspect="auto",
            cmap="Blues",
            vmin=0.0,
            vmax=float(np.max(composition)),
            interpolation="nearest",
        )
        axis.set_xticks(np.arange(len(AMINO_ACIDS)), AMINO_ACIDS)
        axis.set_yticks(
            np.arange(len(method_order)),
            [METHOD_LABELS.get(method, method) for method in method_order],
        )
        for tick_label, method in zip(axis.get_yticklabels(), method_order):
            if method == "OurMethod":
                tick_label.set_color(METHOD_COLORS[method])
                tick_label.set_fontweight("bold")
        colorbar = figure.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
        colorbar.set_label("Mean composition (%)")
        axis.set_xlabel("Amino acid")
        axis.tick_params(direction="in", length=4.0, width=1.5)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.5)
        colorbar.ax.tick_params(direction="in", length=4.0, width=1.5)
        colorbar.outline.set_linewidth(1.5)
        figure.subplots_adjust(left=0.20, right=0.89, bottom=0.14, top=0.98)
        output_stem.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(
            output_stem.with_suffix(".tiff"),
            dpi=500,
            facecolor="white",
            pil_kwargs={"compression": "tiff_lzw"},
        )
        return _save_figure(figure, output_stem, dpi=dpi)


def _plot_method_properties(
    value_rows: Sequence[Mapping[str, object]],
    *,
    output_stem: Path,
    dpi: int,
    method_order: Sequence[str],
) -> Tuple[Path, Path]:
    """Plot the four property distributions for all generated methods."""

    positions = np.arange(len(method_order), dtype=np.float64)
    labels = [METHOD_LABELS.get(method, method) for method in method_order]
    with plt.rc_context(_figure_style()):
        figure, axes = plt.subplots(2, 3, figsize=(9.8, 6.3))
        for axis, column in zip(axes.flat, PROPERTY_COLUMNS):
            datasets = [
                _matrix(value_rows, source=method, columns=(column,))[:, 0]
                for method in method_order
            ]
            violins = axis.violinplot(
                datasets,
                positions=positions,
                widths=0.78,
                showmeans=False,
                showmedians=False,
                showextrema=False,
            )
            for body, method in zip(violins["bodies"], method_order):
                body.set_facecolor(METHOD_COLORS[method])
                body.set_edgecolor("#404040")
                body.set_linewidth(0.45)
                body.set_alpha(0.95 if method == "OurMethod" else 0.62)
            boxes = axis.boxplot(
                datasets,
                positions=positions,
                widths=0.12,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                medianprops={"color": "#202020", "linewidth": 0.9},
                whiskerprops={"color": "#404040", "linewidth": 0.6},
                capprops={"color": "#404040", "linewidth": 0.6},
            )
            for box, method in zip(boxes["boxes"], method_order):
                box.set_facecolor("white")
                box.set_edgecolor(METHOD_COLORS[method])
                box.set_linewidth(0.95 if method == "OurMethod" else 0.65)
            axis.set_xticks(positions, labels, rotation=35, ha="right")
            for tick_label, method in zip(axis.get_xticklabels(), method_order):
                if method == "OurMethod":
                    tick_label.set_color(METHOD_COLORS[method])
                    tick_label.set_fontweight("bold")
            axis.set_ylabel(PROPERTY_LABELS[column])
            axis.set_xlim(-0.55, len(method_order) - 0.45)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
        figure.subplots_adjust(
            left=0.10,
            right=0.99,
            bottom=0.20,
            top=0.98,
            wspace=0.34,
            hspace=0.64,
        )
        return _save_figure(figure, output_stem, dpi=dpi)


def _write_csv_atomic(
    path: Path,
    *,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def run_analysis(
    *,
    config_path: Path,
    experiment: str,
    overwrite: bool,
) -> Tuple[Path, ...]:
    """Write generated-method and real-AMP-reference physicochemical results."""

    root = _project_root()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    figure_method_order = _figure_method_order(config)
    output_dir = (
        root / "versions/baseline/analysis/compare" / "results" / "physicochemical" / "output" / experiment
    )
    figure_dir = (
        root / "versions/baseline/analysis/compare" / "results" / "physicochemical" / "figures" / experiment
    )
    expected_paths = (
        output_dir / "methods_values.csv",
        output_dir / "methods_summary.csv",
        output_dir / "real_amp_values.csv",
        output_dir / "real_amp_summary.csv",
        output_dir / "run.json",
        figure_dir / "methods_properties.pdf",
        figure_dir / "methods_properties.png",
        figure_dir / "methods_composition.pdf",
        figure_dir / "methods_composition.png",
        figure_dir / "real_amp_properties.pdf",
        figure_dir / "real_amp_properties.png",
        figure_dir / "real_amp_composition.pdf",
        figure_dir / "real_amp_composition.png",
    )
    existing = [path for path in expected_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Physicochemical outputs already exist; use --overwrite to replace: "
            + ", ".join(str(path) for path in existing)
        )

    real_amp_sequences, real_amp_reports = load_real_amp_sequences(
        config,
        root=root,
    )
    method_cohorts, method_reports, our_method_path = _load_method_cohorts(
        config,
        root=root,
        experiment=experiment,
    )
    our_method_reference_path, our_method_reference_sequences = (
        _load_ourmethod_reference_sequences(
            config,
            root=root,
            experiment=experiment,
        )
    )
    method_value_rows = [
        _sequence_values(method, sequence)
        for method in METHOD_ORDER
        for sequence in method_cohorts[method]
    ]
    real_amp_value_rows = [
        _sequence_values("real-AMP", sequence) for sequence in real_amp_sequences
    ]
    real_amp_value_rows.extend(
        _sequence_values("OurMethod", sequence)
        for sequence in our_method_reference_sequences
    )

    statistics_config = dict(config["statistics"])
    bootstrap_iterations = int(statistics_config["bootstrap_iterations"])
    random_seed = int(statistics_config["random_seed"])
    real_amp_summary_rows = _build_reference_summary(
        real_amp_value_rows,
        bootstrap_iterations=bootstrap_iterations,
        random_seed=random_seed,
    )
    method_summary_rows = _build_method_summary(method_value_rows)
    figures_config = dict(config["figures"])
    dpi = int(figures_config["dpi"])
    if dpi < 1:
        raise ValueError("figures.dpi must be positive.")
    descriptor_path = root / "versions/baseline/analysis/compare" / "evaluation" / "properties.py"

    _write_csv_atomic(
        output_dir / "methods_values.csv",
        fieldnames=VALUE_COLUMNS,
        rows=method_value_rows,
    )
    _write_csv_atomic(
        output_dir / "methods_summary.csv",
        fieldnames=METHOD_SUMMARY_COLUMNS,
        rows=method_summary_rows,
    )
    _write_csv_atomic(
        output_dir / "real_amp_values.csv",
        fieldnames=VALUE_COLUMNS,
        rows=real_amp_value_rows,
    )
    _write_csv_atomic(
        output_dir / "real_amp_summary.csv",
        fieldnames=REFERENCE_SUMMARY_COLUMNS,
        rows=real_amp_summary_rows,
    )
    method_property_paths = _plot_method_properties(
        method_value_rows,
        output_stem=figure_dir / "methods_properties",
        dpi=dpi,
        method_order=figure_method_order,
    )
    method_composition_paths = _plot_method_composition(
        method_value_rows,
        output_stem=figure_dir / "methods_composition",
        dpi=dpi,
        method_order=figure_method_order,
    )
    real_amp_property_paths = _plot_real_amp_properties(
        real_amp_value_rows,
        output_stem=figure_dir / "real_amp_properties",
        raw_points_per_group=int(figures_config["raw_points_per_group"]),
        random_seed=random_seed,
        dpi=dpi,
    )
    real_amp_composition_paths = _plot_real_amp_composition(
        real_amp_value_rows,
        output_stem=figure_dir / "real_amp_composition",
        dpi=dpi,
    )
    _write_json_atomic(
        output_dir / "run.json",
        {
            "experiment": experiment,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "inputs": {
                "generated_methods": method_reports,
                "real_amp": {
                    "sources": real_amp_reports,
                    "filter": {
                        "minimum_length": int(config["real_amp"]["minimum_length"]),
                        "maximum_length": int(config["real_amp"]["maximum_length"]),
                        "uppercase_only": True,
                        "canonical_amino_acids_only": True,
                        "cross_source_sequence_deduplication": True,
                    },
                    "n_sequences": len(real_amp_sequences),
                },
                "our_method": {
                    "path": str(our_method_path.relative_to(root)),
                    "sha256": _sha256(our_method_path),
                    "ranking_column": str(config["our_method"]["ranking_column"]),
                    "ranking_direction": "ascending",
                    "n_sequences": len(method_cohorts["OurMethod"]),
                },
                "our_method_reference": {
                    "path": str(our_method_reference_path.relative_to(root)),
                    "sha256": _sha256(our_method_reference_path),
                    "selection": "all_unique_raw_candidates",
                    "n_sequences": len(our_method_reference_sequences),
                },
            },
            "calculation": {
                "implementation_path": str(descriptor_path.relative_to(root)),
                "implementation_sha256": _sha256(descriptor_path),
                "amino_acid_composition": "per-sequence residue count divided by sequence length",
                "length": "number of amino-acid residues",
                "charge_ph7": "Henderson-Hasselbalch estimate for an unmodified linear peptide",
                "isoelectric_point": "pH at which the fixed-pKa charge estimate is zero",
                "hydrophobicity": "mean Eisenberg consensus hydrophobicity",
                "hydrophobic_fraction": "fraction of A, I, L, M, F, W, Y, and V residues",
                "hydrophobic_moment": "Eisenberg scale; 100-degree alpha-helical residue angle",
            },
            "statistics": {
                "generated_method_summary": (
                    "median and IQR for physicochemical properties; mean and "
                    "per-sequence IQR for amino-acid percentages"
                ),
                "bootstrap_iterations": bootstrap_iterations,
                "random_seed": random_seed,
                "confidence_interval": (
                    "percentile 95% bootstrap CI for STCH-AMP minus real-AMP center"
                ),
                "effect_size": "exact Cliff's delta; positive means larger in STCH-AMP",
                "hypothesis_tests": None,
            },
            "figure_methods": list(figure_method_order),
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "matplotlib": matplotlib.__version__,
            },
        },
    )
    return (
        expected_paths[:5]
        + method_property_paths
        + method_composition_paths
        + real_amp_property_paths
        + real_amp_composition_paths
    )


def plot_raw_decoder_panels(*, overwrite: bool = False) -> Tuple[Path, ...]:
    """Export six descriptors for the exact Figure 2d length-matched cohort."""
    from matplotlib import font_manager
    import pandas as pd
    from amp_iterative_gen.versions.baseline.analysis.picture.F2.figure_09_amino_acid_composition import plot as aac

    root = _project_root()
    output = root / "versions/baseline/analysis/compare/results/physicochemical/output/experiment_16"
    figures = root / "versions/baseline/analysis/compare/results/physicochemical/figures/experiment_16"
    specs = (
        ("charge_ph7", "charge_ph7", "Net charge (pH 7)"),
        ("charge_density", "charge_density", "Charge per residue (pH 7)"),
        ("isoelectric_point", "isoelectric_point", "Isoelectric point"),
        ("hydrophobicity_eisenberg", "hydrophobicity", "Hydrophobicity (Eisenberg)"),
        ("hydrophobic_fraction", "hydrophobic_fraction", "Hydrophobic fraction"),
        ("hydrophobic_moment_eisenberg", "hydrophobic_moment", "Hydrophobic moment"),
    )
    paths = tuple(figures / f"raw_decoder_{stem}.{ext}"
                  for _, stem, _ in specs for ext in ("pdf", "tiff"))
    tables = tuple(output / name for name in (
        "raw_decoder_matched_values.csv", "raw_decoder_matched_summary.csv",
        "raw_decoder_matched_run.json",
    ))
    if not overwrite and any(path.exists() for path in paths + tables):
        raise FileExistsError("Raw-decoder panels already exist; use --overwrite.")
    reference = pd.read_csv(output / "real_amp_values.csv")
    reference = reference.loc[reference.source == "real-AMP"].copy()
    if len(reference) != 14670 or reference.sequence.duplicated().any():
        raise ValueError("Expected 14,670 unique real-AMP sequences.")
    raw = aac._load_raw_decoder_sequences(root)
    by_length: Dict[int, List[str]] = {}
    for sequence in raw:
        by_length.setdefault(len(sequence), []).append(sequence)
    rng = np.random.default_rng(aac.RAW_DECODER_RANDOM_SEED)
    matched: List[str] = []
    for length, count in reference.length.value_counts().sort_index().items():
        group = by_length[int(length)]
        indices = rng.choice(len(group), size=int(count), replace=False)
        matched.extend(group[index] for index in indices)
    if Counter(map(len, matched)) != Counter(reference.length):
        raise ValueError("Length distributions differ.")
    expected_aac, expected_count = aac._load_raw_decoder_length_matched_compositions(root)
    if expected_count != len(matched) or not np.allclose(
        aac._mean_sequence_composition(matched), expected_aac["OurMethod"], atol=1e-12
    ):
        raise ValueError("AAC differs from the Figure 2d cohort.")
    rows = [_sequence_values(source, sequence)
            for source, sequences in (("real-AMP", reference.sequence), ("OurMethod", matched))
            for sequence in sequences]
    values = pd.DataFrame(rows)
    values["charge_density"] = values.charge_ph7 / values.length
    metrics = [column for column, _, _ in specs]
    if not np.isfinite(values[metrics].to_numpy()).all():
        raise ValueError("Non-finite descriptor values.")
    font_manager.fontManager.addfont(str(root / "Arial.ttf"))
    colors = ("#999999", "#CC79A7")
    summaries = []
    with plt.rc_context({"font.family": "Arial", "font.size": 15,
                         "axes.labelsize": 19, "xtick.labelsize": 15,
                         "ytick.labelsize": 15, "pdf.fonttype": 42}):
        for column, stem, label in specs:
            datasets = [values.loc[values.source == source, column].to_numpy()
                        for source in REFERENCE_SOURCES]
            figure, axis = plt.subplots(figsize=(5.6, 4.8))
            try:
                violin = axis.violinplot(datasets, positions=(0, 1), widths=0.72,
                                        showextrema=False, points=200)
                for body, color in zip(violin["bodies"], colors):
                    body.set_facecolor(color)
                    body.set_edgecolor(color)
                    body.set_alpha(0.6)
                axis.boxplot(datasets, positions=(0, 1), widths=0.13,
                             patch_artist=True, showfliers=False, manage_ticks=False,
                             boxprops={"facecolor": "white", "linewidth": 1.2},
                             medianprops={"color": "black", "linewidth": 1.5},
                             whiskerprops={"linewidth": 1.2}, capprops={"linewidth": 1.2})
                axis.set_xticks((0, 1), ("real-AMP", "STCH-AMP"))
                axis.set_ylabel(label)
                axis.set_xlim(-0.6, 1.6)
                axis.tick_params(direction="in", length=6, width=1.5)
                for spine in axis.spines.values():
                    spine.set_visible(True)
                    spine.set_linewidth(1.5)
                figure.subplots_adjust(left=0.23, right=0.97, bottom=0.16, top=0.96)
                for ext in ("pdf", "tiff"):
                    kwargs = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
                    figure.savefig(figures / f"raw_decoder_{stem}.{ext}",
                                   dpi=500, facecolor="white", **kwargs)
            finally:
                plt.close(figure)
            for source, data in zip(REFERENCE_SOURCES, datasets):
                q1, median, q3 = np.quantile(data, (0.25, 0.5, 0.75))
                summaries.append({"source": source, "metric": column, "n": len(data),
                                  "median": median, "q1": q1, "q3": q3})
    values.to_csv(tables[0], index=False)
    pd.DataFrame(summaries).to_csv(tables[1], index=False)
    _write_json_atomic(tables[2], {
        "raw_pool_count": len(raw), "matched_count_per_group": len(matched),
        "seed": aac.RAW_DECODER_RANDOM_SEED, "aac_matches_figure_2d": True,
        "stage": "cross-iteration unfiltered decoder proposals, length matched",
        "sequence_order_sha256": hashlib.sha256("\n".join(matched).encode()).hexdigest(),
        "reference_values_sha256": _sha256(output / "real_amp_values.csv"),
        "hydrophobic_moment_assumption": "ideal alpha helix, 100 degrees per residue",
        "dpi": 500,
    })
    return paths + tables


def plot_three_group_panels(*, overwrite: bool = False, separate_only: bool = False) -> Tuple[Path, ...]:
    """Add DBAASP without changing cohorts; optionally export only separate panels."""
    from matplotlib import font_manager
    import pandas as pd

    root = _project_root()
    output = root / "versions/baseline/analysis/compare/results/physicochemical/output/experiment_16"
    figures = root / "versions/baseline/analysis/compare/results/physicochemical/figures/experiment_16"
    specs = (
        ("charge_ph7", "charge_ph7", "Net charge (pH 7)"),
        ("charge_density", "charge_density", "Charge per residue (pH 7)"),
        ("isoelectric_point", "isoelectric_point", "Isoelectric point"),
        ("hydrophobicity_eisenberg", "hydrophobicity", "Hydrophobicity (Eisenberg)"),
        ("hydrophobic_fraction", "hydrophobic_fraction", "Hydrophobic fraction"),
        ("hydrophobic_moment_eisenberg", "hydrophobic_moment", "Hydrophobic moment"),
    )
    axis_labels = {"charge_ph7": "Charge", "charge_density": "Net charge per residue",
                   "hydrophobic_fraction": "Hydrophobic ratio"}
    specs = tuple((column, stem, axis_labels.get(column, label)) for column, stem, label in specs)
    stems = [f"raw_decoder_three_groups_{stem}" for _, stem, _ in specs]
    if not separate_only:
        stems.append("raw_decoder_three_groups_combined")
    paths = tuple(figures / f"{stem}.{ext}" for stem in stems for ext in ("pdf", "tiff"))
    summary_path = output / "raw_decoder_three_groups_summary.csv"
    if not overwrite and any(path.exists() for path in paths + (summary_path,)):
        raise FileExistsError("Three-group figures exist; use --overwrite.")
    values = pd.read_csv(output / "raw_decoder_matched_values.csv")
    if values.groupby("source").size().to_dict() != {"OurMethod": 14670, "real-AMP": 14670}:
        raise ValueError("Unexpected saved matched cohort sizes.")
    sequences, _ = load_dbaasp_sequences(
        root / "data/raw/properties/qmap/dbaasp.json", sequence_field="sequence",
        minimum_length=11, maximum_length=40,
    )
    reference = values.loc[values.source == "real-AMP"]
    if len(sequences) != 5416 or not set(sequences).issubset(set(reference.sequence)):
        raise ValueError("DBAASP must be the 5,416-sequence real-AMP subset.")
    dbaasp = reference.loc[reference.sequence.isin(sequences)].copy()
    dbaasp["source"] = "DBAASP"
    values = pd.concat([values, dbaasp], ignore_index=True)
    sources = ("real-AMP", "DBAASP", "OurMethod")
    labels = ("real-AMP", "DBAASP", "STCH-AMP")
    colors = ("#999999", "#58539F", "#CC79A7")
    font_manager.fontManager.addfont(str(root / "Arial.ttf"))

    def draw(axis: object, column: str, label: str) -> None:
        datasets = [values.loc[values.source == source, column].to_numpy() for source in sources]
        violin = axis.violinplot(datasets, positions=(0, 1, 2), widths=0.72,
                                showextrema=False, points=200)
        for body, color in zip(violin["bodies"], colors):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.6)
        axis.boxplot(datasets, positions=(0, 1, 2), widths=0.13,
                     patch_artist=True, showfliers=False, manage_ticks=False,
                     boxprops={"facecolor": "white", "linewidth": 1.2},
                     medianprops={"color": "black", "linewidth": 1.5},
                     whiskerprops={"linewidth": 1.2}, capprops={"linewidth": 1.2})
        axis.set_xticks((0, 1, 2), labels)
        axis.set_ylabel(label)
        axis.set_xlim(-0.6, 2.6)
        axis.tick_params(direction="in", length=6, width=1.5)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.5)

    def save(figure: object, stem: str) -> None:
        for ext in ("pdf", "tiff"):
            kwargs = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
            figure.savefig(figures / f"{stem}.{ext}", dpi=500, facecolor="white", **kwargs)

    with plt.rc_context({"font.family": "Arial", "font.size": 15,
                         "axes.labelsize": 19, "pdf.fonttype": 42}):
        for (column, _, label), stem in zip(specs, stems):
            figure, axis = plt.subplots(figsize=(5.6, 4.8))
            try:
                draw(axis, column, label)
                figure.subplots_adjust(left=0.23, right=0.97, bottom=0.16, top=0.96)
                save(figure, stem)
            finally:
                plt.close(figure)
        if separate_only:
            return paths
        with plt.rc_context({"font.size": 11, "axes.labelsize": 13}):
            figure, axes = plt.subplots(2, 3, figsize=(12.6, 7.2))
            try:
                for axis, (column, _, label) in zip(axes.flat, specs):
                    draw(axis, column, label)
                figure.tight_layout(pad=1.2, w_pad=1.4, h_pad=1.2)
                save(figure, stems[-1])
            finally:
                plt.close(figure)
    summary = []
    for source in sources:
        for column, _, _ in specs:
            data = values.loc[values.source == source, column]
            summary.append({"source": source, "metric": column, "n": len(data),
                            "median": data.median(), "q1": data.quantile(0.25),
                            "q3": data.quantile(0.75)})
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    return paths + (summary_path,)


def _parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.json"),
    )
    parser.add_argument("--experiment")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--raw-decoder-panels", action="store_true")
    parser.add_argument("--three-group-panels", action="store_true")
    arguments = parser.parse_args(argv)
    if (
        arguments.experiment
        and re.fullmatch(r"experiment_[0-9]+", arguments.experiment) is None
    ):
        parser.error("--experiment must have the form experiment_NN.")
    return arguments


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    if arguments.three_group_panels:
        if arguments.raw_decoder_panels or arguments.experiment not in (None, "experiment_16"):
            raise ValueError("Use --three-group-panels alone for experiment_16.")
        for path in plot_three_group_panels(overwrite=arguments.overwrite):
            print(path)
        return 0
    if arguments.raw_decoder_panels:
        if arguments.experiment not in (None, "experiment_16"):
            raise ValueError("Figure 2d matching is defined only for experiment_16.")
        for path in plot_raw_decoder_panels(overwrite=arguments.overwrite):
            print(path)
        return 0
    with arguments.config.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    experiment = arguments.experiment or str(config["default_experiment"])
    output_paths = run_analysis(
        config_path=arguments.config.resolve(),
        experiment=experiment,
        overwrite=bool(arguments.overwrite),
    )
    for path in output_paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
