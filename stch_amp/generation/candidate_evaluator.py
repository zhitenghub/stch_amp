"""Evaluate peptide candidates with two frozen sequence-property objectives."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, is_dataclass
from inspect import getfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..sequence import fasta_utils, sequence_constraints
from ..sequence.fasta_utils import normalize_sequence
from .prediction_cache import PredictionCache


@dataclass(frozen=True)
class EvaluationBatch:
    sequences: tuple[str, ...]
    objectives: np.ndarray
    constraint_violation: np.ndarray
    feasible: np.ndarray
    records: tuple[dict[str, object], ...]


def _value(result: object, *names: str) -> Any:
    for name in names:
        if isinstance(result, Mapping) and name in result:
            return result[name]
        if hasattr(result, name):
            return getattr(result, name)
    raise KeyError(
        f"None of {names!r} was present in {type(result).__name__}."
    )


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if is_dataclass(value):
        return _to_jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


def _source_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CandidateEvaluator:
    """Frozen two-objective evaluator independent of the VAE.

    Both objectives are minimized target losses. Ensemble uncertainty and
    representation-space extrapolation are already included in each objective.
    Sequence validity remains a separate constraint.
    """

    def __init__(
        self,
        *,
        property_predictor: object,
        constraint_config: object,
        rank_corrector: object | None = None,
        cache_path: str | Path | None = None,
        cache_namespace: str = "robust-mic-hc50-property-model-v3",
        infeasible_objective: float = 1_000.0,
    ) -> None:
        self.property_predictor = property_predictor
        self.constraint_config = constraint_config
        self.rank_corrector = rank_corrector
        self.infeasible_objective = float(infeasible_objective)
        if not np.isfinite(self.infeasible_objective):
            raise ValueError("infeasible_objective must be finite.")
        signature = getattr(property_predictor, "cache_signature", None)
        if callable(signature):
            signature = signature()
        sources = (
            Path(__file__).resolve(),
            Path(sequence_constraints.__file__).resolve(),
            Path(fasta_utils.__file__).resolve(),
        )
        if rank_corrector is not None:
            sources = (*sources, Path(getfile(type(rank_corrector))))
        payload = {
            "namespace": cache_namespace,
            "objective_count": 2,
            "evaluator_sources_sha256": {
                path.name: _source_sha256(path) for path in sources
            },
            "property_predictor": {
                "module": type(property_predictor).__module__,
                "class": type(property_predictor).__qualname__,
                "artifacts_and_parameters": _to_jsonable(signature),
            },
            "constraints": _to_jsonable(constraint_config),
            "rank_corrector": _to_jsonable(
                getattr(rank_corrector, "signature", None)
            ),
            "infeasible_objective": self.infeasible_objective,
        }
        self.cache_key_payload = payload
        self.evaluator_key = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        self.cache = PredictionCache(cache_path)
        self.last_cache_stats: dict[str, int] = {}

    def close(self) -> None:
        self.cache.close()

    def _basic_constraint(
        self,
        sequence: str,
    ) -> tuple[bool, float, list[str], dict[str, float]]:
        result = sequence_constraints.evaluate_sequence(
            sequence,
            self.constraint_config,
        )
        metrics = {
            str(key): float(value)
            for key, value in result.metrics.items()
            if isinstance(value, (int, float, np.number))
        }
        return (
            bool(result.feasible),
            float(result.violation),
            [str(reason) for reason in result.reasons],
            metrics,
        )

    def _evaluate_missing(
        self,
        sequences: Sequence[str],
    ) -> dict[str, dict[str, object]]:
        records: dict[str, dict[str, object]] = {}
        valid_sequences: list[str] = []
        for sequence in sequences:
            feasible, violation, reasons, metrics = self._basic_constraint(sequence)
            penalty = max(0.0, violation)
            record: dict[str, object] = {
                "sequence": sequence,
                "length": len(sequence),
                "basic_feasible": feasible,
                "filter_reasons": reasons,
                "constraint_violation": penalty,
                "F1": self.infeasible_objective + penalty,
                "F2": self.infeasible_objective + penalty,
            }
            record.update({f"rule_{key}": value for key, value in metrics.items()})
            records[sequence] = record
            if feasible:
                valid_sequences.append(sequence)
        if not valid_sequences:
            return records

        prediction = self.property_predictor.predict(valid_sequences)
        objectives = np.asarray(_value(prediction, "objectives"), dtype=np.float64)
        broad_mic = np.asarray(
            _value(prediction, "broad_log10_mic_score"),
            dtype=np.float64,
        )
        hc50 = np.asarray(_value(prediction, "hc50_um"), dtype=np.float64)
        log10_hc50 = np.asarray(
            _value(prediction, "log10_hc50"),
            dtype=np.float64,
        )
        mic_um = np.asarray(
            _value(prediction, "mic_um_by_species"),
            dtype=np.float64,
        )
        log10_mic = np.asarray(
            _value(prediction, "log10_mic_by_species"),
            dtype=np.float64,
        )
        standardized_mic = np.asarray(
            _value(prediction, "standardized_log10_mic_by_species"),
            dtype=np.float64,
        )
        mic_uncertainty = np.asarray(
            _value(prediction, "log10_mic_uncertainty_by_species"),
            dtype=np.float64,
        )
        robust_mic = np.asarray(
            _value(prediction, "robust_log10_mic_by_species"),
            dtype=np.float64,
        )
        broad_uncertainty = np.asarray(
            _value(prediction, "broad_log10_mic_uncertainty"),
            dtype=np.float64,
        )
        robust_broad_mic = np.asarray(
            _value(prediction, "robust_broad_log10_mic"),
            dtype=np.float64,
        )
        hc50_uncertainty = np.asarray(
            _value(prediction, "log10_hc50_uncertainty"),
            dtype=np.float64,
        )
        robust_hc50 = np.asarray(
            _value(prediction, "robust_log10_hc50"),
            dtype=np.float64,
        )
        mic_target_loss = np.asarray(
            _value(prediction, "mic_target_loss"),
            dtype=np.float64,
        )
        hc50_target_loss = np.asarray(
            _value(prediction, "hc50_target_loss"),
            dtype=np.float64,
        )
        mic_support_distance = np.asarray(
            _value(prediction, "mic_support_distance"),
            dtype=np.float64,
        )
        hc50_support_distance = np.asarray(
            _value(prediction, "hc50_support_distance"),
            dtype=np.float64,
        )
        mic_ood_penalty = np.asarray(
            _value(prediction, "mic_ood_penalty"),
            dtype=np.float64,
        )
        hc50_ood_penalty = np.asarray(
            _value(prediction, "hc50_ood_penalty"),
            dtype=np.float64,
        )
        species = tuple(str(value) for value in _value(prediction, "species"))
        count = len(valid_sequences)
        if objectives.shape != (count, 2):
            raise RuntimeError("Property predictor returned invalid objective shape.")
        expected_species_shape = (count, len(species))
        if any(
            values.shape != expected_species_shape
            for values in (
                mic_um,
                log10_mic,
                standardized_mic,
                mic_uncertainty,
                robust_mic,
            )
        ):
            raise RuntimeError("Property predictor returned invalid species shape.")
        scalar_arrays = (
            broad_mic,
            broad_uncertainty,
            robust_broad_mic,
            hc50,
            log10_hc50,
            hc50_uncertainty,
            robust_hc50,
            mic_target_loss,
            hc50_target_loss,
            mic_support_distance,
            hc50_support_distance,
            mic_ood_penalty,
            hc50_ood_penalty,
        )
        if any(values.shape != (count,) for values in scalar_arrays):
            raise RuntimeError("Property predictor returned an invalid scalar shape.")
        arrays = (
            objectives,
            mic_um,
            log10_mic,
            standardized_mic,
            mic_uncertainty,
            robust_mic,
            *scalar_arrays,
        )
        if not all(np.all(np.isfinite(values)) for values in arrays):
            raise RuntimeError("Property predictor returned a non-finite value.")
        if np.any(hc50 <= 0.0) or np.any(mic_um <= 0.0):
            raise RuntimeError("Property predictor returned a non-positive concentration.")

        for index, sequence in enumerate(valid_sequences):
            records[sequence].update(
                {
                    "broad_log10_mic_score": float(broad_mic[index]),
                    "broad_log10_mic_uncertainty": float(
                        broad_uncertainty[index]
                    ),
                    "robust_broad_log10_mic": float(
                        robust_broad_mic[index]
                    ),
                    "mic_semantics": "MIC in uM; lower is stronger",
                    "F1": float(objectives[index, 0]),
                    "mic_target_loss": float(mic_target_loss[index]),
                    "mic_support_distance": float(
                        mic_support_distance[index]
                    ),
                    "mic_ood_penalty": float(mic_ood_penalty[index]),
                    "hc50_um": float(hc50[index]),
                    "log10_hc50": float(log10_hc50[index]),
                    "log10_hc50_uncertainty": float(
                        hc50_uncertainty[index]
                    ),
                    "robust_log10_hc50": float(robust_hc50[index]),
                    "F2": float(objectives[index, 1]),
                    "hc50_target_loss": float(hc50_target_loss[index]),
                    "hc50_support_distance": float(
                        hc50_support_distance[index]
                    ),
                    "hc50_ood_penalty": float(hc50_ood_penalty[index]),
                    "mic_um_by_species": {
                        name: float(mic_um[index, column])
                        for column, name in enumerate(species)
                    },
                    "log10_mic_by_species": {
                        name: float(log10_mic[index, column])
                        for column, name in enumerate(species)
                    },
                    "standardized_log10_mic_by_species": {
                        name: float(standardized_mic[index, column])
                        for column, name in enumerate(species)
                    },
                    "log10_mic_uncertainty_by_species": {
                        name: float(mic_uncertainty[index, column])
                        for column, name in enumerate(species)
                    },
                    "robust_log10_mic_by_species": {
                        name: float(robust_mic[index, column])
                        for column, name in enumerate(species)
                    },
                }
            )
        if self.rank_corrector is not None:
            self.rank_corrector.annotate_records(
                [records[sequence] for sequence in valid_sequences]
            )
        return records

    def evaluate(self, sequences: Sequence[str]) -> EvaluationBatch:
        normalized = tuple(normalize_sequence(sequence) for sequence in sequences)
        self.last_cache_stats = {
            "input_count": len(normalized), "unique_count": 0,
            "cache_hits": 0, "cache_misses": 0,
        }
        if not normalized:
            return EvaluationBatch(
                (),
                np.empty((0, 2), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=bool),
                (),
            )
        unique = list(dict.fromkeys(normalized))
        records_by_sequence = self.cache.get_many(self.evaluator_key, unique)
        missing = [
            sequence for sequence in unique if sequence not in records_by_sequence
        ]
        self.last_cache_stats.update(
            unique_count=len(unique), cache_hits=len(records_by_sequence),
            cache_misses=len(missing),
        )
        if missing:
            new_records = self._evaluate_missing(missing)
            serializable = {
                sequence: _to_jsonable(record)
                for sequence, record in new_records.items()
            }
            self.cache.set_many(self.evaluator_key, serializable)
            records_by_sequence.update(serializable)
        records = tuple(dict(records_by_sequence[sequence]) for sequence in normalized)
        objectives = np.asarray(
            [[record["F1"], record["F2"]] for record in records],
            dtype=np.float64,
        )
        violations = np.asarray(
            [record["constraint_violation"] for record in records],
            dtype=np.float64,
        )
        feasible = violations <= 1e-12
        for index, record in enumerate(records):
            record["feasible"] = bool(feasible[index])
        return EvaluationBatch(
            normalized,
            objectives,
            violations,
            feasible,
            records,
        )

    __call__ = evaluate


__all__ = ["CandidateEvaluator", "EvaluationBatch"]
