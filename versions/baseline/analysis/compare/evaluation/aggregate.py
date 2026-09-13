"""Aggregate native final sequence sets into two publication-oriented tables."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..configuration import (
    load_comparison_config,
    require_mapping,
    resolve_project_path,
)
from .evaluate import build_evaluation_context, evaluate_final_sequences
from .pareto import equal_size_hypervolume, hypervolume_2d, nondominated_mask


FINAL_SEQUENCE_COLUMNS = (
    "method",
    "sequence",
    "evaluable",
    "length",
    "molecular_weight_da",
    "charge_ph7",
    "isoelectric_point",
    "hydrophobicity_eisenberg",
    "hydrophobic_moment_eisenberg",
    "in_project_domain",
    "robust_broad_mic_um",
    "robust_hc50_um",
    "F1",
    "F2",
    "common_mic_target_met",
    "common_hc50_target_met",
    "common_both_targets_met",
    "audit_broad_mic_um",
    "audit_hc50_um",
)

SUMMARY_COLUMNS = (
    "method",
    "final_count",
    "valid_count",
    "unique_fraction",
    "novelty_fraction",
    "mic_pass_fraction",
    "hc50_pass_fraction",
    "both_pass_fraction",
    "median_robust_mic_um",
    "median_robust_hc50_um",
    "evaluated_pareto_size",
    "evaluated_hypervolume",
    "equal_size_hypervolume",
)


def read_sequence_csv(path: Path, *, column: str = "sequence") -> list[str]:
    """Read a required sequence column while preserving native row order."""

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or column not in reader.fieldnames:
            raise ValueError(f"{path} is missing required column {column!r}.")
        sequences = [str(row[column]).strip().upper() for row in reader]
    if not sequences:
        raise ValueError(f"No sequences were found in {path}.")
    return sequences


def load_reference_sequences(path: Path, *, column: str) -> set[str]:
    """Load exact training sequences used for the common novelty statistic."""

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or column not in reader.fieldnames:
            raise ValueError(f"{path} is missing reference column {column!r}.")
        return {
            str(row[column]).strip().upper()
            for row in reader
            if str(row[column]).strip()
        }


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, object]],
    columns: Sequence[str],
    *,
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(columns),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def _valid_rows(rows: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    return [row for row in rows if bool(row.get("evaluable"))]


def summarize_method(
    method: str,
    rows: Sequence[Mapping[str, object]],
    reference_sequences: set[str],
    hypervolume_reference: Sequence[float],
    *,
    mic_target_um: float = 16.0,
    hc50_target_um: float = 100.0,
) -> tuple[dict[str, object], np.ndarray]:
    """Summarize one fixed-size comparison cohort under the shared evaluator."""

    valid = _valid_rows(rows)
    normalized = [str(row["sequence"]) for row in rows]
    unique_sequences = set(normalized)
    valid_unique = {str(row["sequence"]) for row in valid}
    mic_values = np.asarray(
        [float(row["robust_broad_mic_um"]) for row in valid],
        dtype=np.float64,
    )
    hc50_values = np.asarray(
        [float(row["robust_hc50_um"]) for row in valid],
        dtype=np.float64,
    )
    if mic_target_um <= 0.0 or hc50_target_um <= 0.0:
        raise ValueError("MIC and HC50 targets must be positive.")
    objectives = np.column_stack(
        (
            np.log10(mic_values / mic_target_um),
            np.log10(hc50_target_um / hc50_values),
        )
    ) if len(valid) else np.empty((0, 2), dtype=np.float64)
    valid_count = len(valid)
    denominator = max(valid_count, 1)
    summary: dict[str, object] = {
        "method": method,
        "final_count": len(rows),
        "valid_count": valid_count,
        "unique_fraction": len(unique_sequences) / max(len(rows), 1),
        "novelty_fraction": (
            sum(sequence not in reference_sequences for sequence in valid_unique)
            / max(len(valid_unique), 1)
        ),
        "mic_pass_fraction": (
            sum(bool(row["common_mic_target_met"]) for row in valid) / denominator
        ),
        "hc50_pass_fraction": (
            sum(bool(row["common_hc50_target_met"]) for row in valid) / denominator
        ),
        "both_pass_fraction": (
            sum(bool(row["common_both_targets_met"]) for row in valid)
            / denominator
        ),
        "median_robust_mic_um": (
            float(np.median(mic_values)) if valid_count else None
        ),
        "median_robust_hc50_um": (
            float(np.median(hc50_values)) if valid_count else None
        ),
        "evaluated_pareto_size": (
            int(np.sum(nondominated_mask(objectives))) if valid_count else 0
        ),
        "evaluated_hypervolume": (
            hypervolume_2d(objectives, hypervolume_reference)
            if valid_count
            else 0.0
        ),
        "equal_size_hypervolume": None,
    }
    return summary, objectives


def run_comparison(config_path: str | Path, *, overwrite: bool) -> dict[str, object]:
    """Evaluate configured native final sets and write the two result tables."""

    config, project_root = load_comparison_config(config_path)
    evaluation = require_mapping(config.get("evaluation"), "evaluation")
    experiment_root = resolve_project_path(
        project_root,
        evaluation.get("experiment_root"),
        "evaluation.experiment_root",
    )
    resolved_config = resolve_project_path(
        project_root,
        evaluation.get("resolved_config"),
        "evaluation.resolved_config",
    )
    context = build_evaluation_context(
        project_root=project_root,
        experiment_root=experiment_root,
        resolved_config_path=resolved_config,
        batch_size=int(evaluation.get("batch_size", 512)),
    )
    reference_path = resolve_project_path(
        project_root,
        evaluation.get("training_reference_csv"),
        "evaluation.training_reference_csv",
    )
    reference_sequences = load_reference_sequences(
        reference_path,
        column=str(evaluation.get("training_reference_sequence_column", "sequence")),
    )
    hypervolume_reference = evaluation.get("hypervolume_reference", [3.0, 3.0])
    if not isinstance(hypervolume_reference, list):
        raise ValueError("evaluation.hypervolume_reference must be a list.")
    methods = config.get("methods")
    if not isinstance(methods, list) or not methods:
        raise ValueError("methods must be a non-empty list.")
    configured_count = config.get("comparison_candidate_count")
    comparison_candidate_count = (
        int(configured_count) if configured_count is not None else None
    )
    if comparison_candidate_count is not None and comparison_candidate_count < 1:
        raise ValueError("comparison_candidate_count must be positive.")

    all_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    objectives_by_method: dict[str, np.ndarray] = {}
    for method_index, raw_method in enumerate(methods):
        method = require_mapping(raw_method, f"methods[{method_index}]")
        name = str(method.get("method", "")).strip()
        if not name:
            raise ValueError(f"methods[{method_index}].method must not be empty.")
        sequence_path = resolve_project_path(
            project_root,
            method.get("final_sequences_csv"),
            f"methods[{method_index}].final_sequences_csv",
        )
        sequences = read_sequence_csv(sequence_path)
        if (
            comparison_candidate_count is not None
            and len(sequences) != comparison_candidate_count
        ):
            raise ValueError(
                f"Method {name!r} contains {len(sequences)} sequences; "
                f"exactly {comparison_candidate_count} are required."
            )
        rows = evaluate_final_sequences(sequences, context)
        for row in rows:
            row["method"] = name
        summary, objectives = summarize_method(
            name,
            rows,
            reference_sequences,
            hypervolume_reference,
            mic_target_um=context.mic_target_um,
            hc50_target_um=context.hc50_target_um,
        )
        all_rows.extend(rows)
        summary_rows.append(summary)
        objectives_by_method[name] = objectives

    non_empty_sizes = [
        len(values) for values in objectives_by_method.values() if len(values)
    ]
    common_size = min(non_empty_sizes) if non_empty_sizes else 0
    repeats = int(evaluation.get("equal_size_hypervolume_repeats", 100))
    seed = int(evaluation.get("equal_size_hypervolume_seed", 2025))
    if common_size:
        for method_index, summary in enumerate(summary_rows):
            values = objectives_by_method[str(summary["method"])]
            summary["equal_size_hypervolume"] = equal_size_hypervolume(
                values,
                hypervolume_reference,
                sample_size=common_size,
                repeats=repeats,
                seed=seed + method_index,
            )

    results_dir = resolve_project_path(
        project_root,
        config.get("results_dir"),
        "results_dir",
    )
    final_path = results_dir / "final_sequences.csv"
    summary_path = results_dir / "summary.csv"
    _write_csv(
        final_path,
        all_rows,
        FINAL_SEQUENCE_COLUMNS,
        overwrite=overwrite,
    )
    _write_csv(
        summary_path,
        summary_rows,
        SUMMARY_COLUMNS,
        overwrite=overwrite,
    )
    return {
        "method_count": len(summary_rows),
        "sequence_count": len(all_rows),
        "equal_size_hypervolume_sample_size": common_size,
        "final_sequences_csv": str(final_path),
        "summary_csv": str(summary_path),
    }


__all__ = [
    "FINAL_SEQUENCE_COLUMNS",
    "SUMMARY_COLUMNS",
    "read_sequence_csv",
    "run_comparison",
    "summarize_method",
]
