"""Apply one frozen MIC/HC50 evaluator to every pipeline's final sequences."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from amp_iterative_gen.versions.baseline.amp_iterative_gen.predictors.property_model import (
    DifferentiablePropertyPredictor,
    RobustObjectiveConfig,
)
from amp_iterative_gen.versions.baseline.amp_iterative_gen.sequence.fasta_utils import is_standard_sequence, normalize_sequence
from amp_iterative_gen.versions.baseline.amp_iterative_gen.sequence.sequence_constraints import (
    ConstraintConfig,
    evaluate_sequence,
)
from .properties import calculate_properties


@dataclass(frozen=True)
class EvaluationContext:
    """Frozen predictors and thresholds shared by every comparison method."""

    primary: DifferentiablePropertyPredictor
    audit: DifferentiablePropertyPredictor
    constraints: ConstraintConfig
    mic_target_um: float
    hc50_target_um: float
    batch_size: int


def _known_dataclass_values(
    cls: type,
    values: Mapping[str, Any],
) -> dict[str, Any]:
    names = {field.name for field in fields(cls)}
    unknown = sorted(set(values).difference(names))
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {unknown}")
    return dict(values)


def _resolve_artifact(
    project_root: Path,
    experiment_root: Path,
    value: object,
) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Predictor artifact paths must be non-empty strings.")
    raw = value.replace("${AMP_OUTPUT_ROOT}", str(experiment_root), 1)
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def build_evaluation_context(
    *,
    project_root: Path,
    experiment_root: Path,
    resolved_config_path: Path,
    batch_size: int,
) -> EvaluationContext:
    """Load the primary and independent-audit models for one experiment."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    with resolved_config_path.open("r", encoding="utf-8") as handle:
        resolved = json.load(handle)
    predictor_values = resolved.get("predictor")
    constraint_values = resolved.get("constraints", {})
    if not isinstance(predictor_values, Mapping):
        raise ValueError("Resolved config is missing predictor settings.")
    if not isinstance(constraint_values, Mapping):
        raise ValueError("Resolved config constraints must be an object.")
    objective_values = predictor_values.get("robust_objectives", {})
    if not isinstance(objective_values, Mapping):
        raise ValueError("predictor.robust_objectives must be an object.")
    objective_config = RobustObjectiveConfig(
        **_known_dataclass_values(RobustObjectiveConfig, objective_values)
    )
    constraints = ConstraintConfig(
        **_known_dataclass_values(ConstraintConfig, constraint_values)
    )
    mic_paths = predictor_values.get("mic_model_paths")
    hc50_paths = predictor_values.get("hc50_model_paths")
    audit_values = predictor_values.get("audit")
    if not isinstance(mic_paths, list) or not mic_paths:
        raise ValueError("predictor.mic_model_paths must be a non-empty list.")
    if not isinstance(hc50_paths, list) or not hc50_paths:
        raise ValueError("predictor.hc50_model_paths must be a non-empty list.")
    if not isinstance(audit_values, Mapping):
        raise ValueError("An independent audit predictor is required for comparison.")

    mic_metadata = _resolve_artifact(
        project_root,
        experiment_root,
        predictor_values["mic_metadata_path"],
    )
    hc50_metadata = _resolve_artifact(
        project_root,
        experiment_root,
        predictor_values["hc50_metadata_path"],
    )
    primary = DifferentiablePropertyPredictor(
        mic_model_paths=[
            _resolve_artifact(project_root, experiment_root, value)
            for value in mic_paths
        ],
        mic_metadata_path=mic_metadata,
        hc50_model_paths=[
            _resolve_artifact(project_root, experiment_root, value)
            for value in hc50_paths
        ],
        hc50_metadata_path=hc50_metadata,
        support_path=_resolve_artifact(
            project_root,
            experiment_root,
            predictor_values["support_path"],
        ),
        objective_config=objective_config,
    )
    audit = DifferentiablePropertyPredictor(
        mic_model_paths=[
            _resolve_artifact(
                project_root,
                experiment_root,
                audit_values["mic_model_path"],
            )
        ],
        mic_metadata_path=mic_metadata,
        hc50_model_paths=[
            _resolve_artifact(
                project_root,
                experiment_root,
                audit_values["hc50_model_path"],
            )
        ],
        hc50_metadata_path=hc50_metadata,
        objective_config=replace(
            objective_config,
            uncertainty_weight=0.0,
            ood_penalty_weight=0.0,
        ),
    )
    return EvaluationContext(
        primary=primary,
        audit=audit,
        constraints=constraints,
        mic_target_um=float(objective_config.mic_target_um),
        hc50_target_um=float(objective_config.hc50_target_um),
        batch_size=batch_size,
    )


def _concentration(log10_value: float) -> float:
    return float(10.0 ** np.clip(log10_value, -8.0, 8.0))


def evaluate_final_sequences(
    sequences: Sequence[str],
    context: EvaluationContext,
) -> list[dict[str, object]]:
    """Annotate final sequences without applying project-specific deletion."""

    normalized = [normalize_sequence(sequence) for sequence in sequences]
    rows: list[dict[str, object]] = []
    valid_indices: list[int] = []
    valid_sequences: list[str] = []
    for index, sequence in enumerate(normalized):
        evaluable = bool(
            sequence
            and is_standard_sequence(sequence)
            and len(sequence) <= context.primary.max_length
        )
        domain = evaluate_sequence(sequence, context.constraints)
        row: dict[str, object] = {
            "sequence": sequence,
            "evaluable": evaluable,
            "in_project_domain": bool(domain.feasible),
        }
        if evaluable:
            row.update(calculate_properties(sequence).to_dict())
            valid_indices.append(index)
            valid_sequences.append(sequence)
        rows.append(row)
    if not valid_sequences:
        return rows

    primary = context.primary.predict(
        valid_sequences,
        batch_size=context.batch_size,
    )
    audit = context.audit.predict(
        valid_sequences,
        batch_size=context.batch_size,
    )
    mic_threshold = math.log10(context.mic_target_um)
    hc50_threshold = math.log10(context.hc50_target_um)
    for prediction_index, row_index in enumerate(valid_indices):
        robust_mic_log = float(primary.robust_broad_log10_mic[prediction_index])
        robust_hc50_log = float(primary.robust_log10_hc50[prediction_index])
        mic_met = robust_mic_log <= mic_threshold
        hc50_met = robust_hc50_log >= hc50_threshold
        rows[row_index].update(
            {
                "robust_broad_mic_um": _concentration(robust_mic_log),
                "robust_hc50_um": _concentration(robust_hc50_log),
                "F1": float(primary.objectives[prediction_index, 0]),
                "F2": float(primary.objectives[prediction_index, 1]),
                "common_mic_target_met": bool(mic_met),
                "common_hc50_target_met": bool(hc50_met),
                "common_both_targets_met": bool(mic_met and hc50_met),
                "audit_broad_mic_um": _concentration(
                    float(audit.broad_log10_mic_score[prediction_index])
                ),
                "audit_hc50_um": float(audit.hc50_um[prediction_index]),
            }
        )
    return rows


__all__ = [
    "EvaluationContext",
    "build_evaluation_context",
    "evaluate_final_sequences",
]
