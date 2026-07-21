from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..sequence import fasta_utils, peptide_features, sequence_constraints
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
    raise KeyError(f"None of {names!r} was present in predictor output {type(result).__name__}.")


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


def _predictor_cache_signature(predictor: object) -> dict[str, object]:
    """Return a stable cache identity, preferring an artifact-level signature."""

    signature = getattr(predictor, "cache_signature", None)
    if callable(signature):
        signature = signature()
    identity: dict[str, object] = {
        "module": type(predictor).__module__,
        "class": type(predictor).__qualname__,
    }
    if signature is not None:
        identity["artifacts_and_parameters"] = _to_jsonable(signature)
    return identity


def _source_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CandidateEvaluator:
    """Frozen three-objective evaluator with toxicity and rule constraints.

    The property models are deliberately independent of the VAE.  Updating the
    generator therefore cannot move the scoring coordinate system or thresholds.
    Every objective is expressed for minimization:

    ``F1=-broad_Activity``, ``F2=-log10(HC50_uM)``, ``F3=1-P(soluble)``.
    """

    def __init__(
        self,
        *,
        mic_predictor: object,
        hemopi2_predictor: object,
        solrnn_predictor: object,
        toxinpred3_predictor: object,
        constraint_config: object,
        cache_path: str | Path | None = None,
        cache_namespace: str = "three-objective-v1",
        require_solrnn_in_domain: bool = True,
        infeasible_objective: float = 1_000.0,
    ) -> None:
        self.mic_predictor = mic_predictor
        self.hemopi2_predictor = hemopi2_predictor
        self.solrnn_predictor = solrnn_predictor
        self.toxinpred3_predictor = toxinpred3_predictor
        self.constraint_config = constraint_config
        self.require_solrnn_in_domain = bool(require_solrnn_in_domain)
        self.infeasible_objective = float(infeasible_objective)
        if not np.isfinite(self.infeasible_objective):
            raise ValueError("infeasible_objective must be finite.")
        evaluator_sources = (
            Path(__file__).resolve(),
            Path(sequence_constraints.__file__).resolve(),
            Path(peptide_features.__file__).resolve(),
            Path(fasta_utils.__file__).resolve(),
        )
        key_payload = {
            "namespace": cache_namespace,
            "evaluator_sources_sha256": {
                path.name: _source_sha256(path) for path in evaluator_sources
            },
            "mic": _predictor_cache_signature(mic_predictor),
            "hemopi2": _predictor_cache_signature(hemopi2_predictor),
            "solrnn": _predictor_cache_signature(solrnn_predictor),
            "toxinpred3": _predictor_cache_signature(toxinpred3_predictor),
            "constraints": _to_jsonable(constraint_config),
            "require_solrnn_in_domain": self.require_solrnn_in_domain,
            "infeasible_objective": self.infeasible_objective,
        }
        self.cache_key_payload = key_payload
        self.evaluator_key = hashlib.sha256(
            json.dumps(key_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        self.cache = PredictionCache(cache_path)

    def close(self) -> None:
        self.cache.close()

    def _basic_constraint(self, sequence: str) -> tuple[bool, float, list[str], dict[str, float]]:
        result = sequence_constraints.evaluate_sequence(sequence, self.constraint_config)
        feasible = bool(_value(result, "feasible"))
        violation = float(_value(result, "violation", "constraint_violation"))
        reasons = [str(reason) for reason in _value(result, "reasons")]
        try:
            raw_metrics = _value(result, "metrics")
        except KeyError:
            raw_metrics = {}
        metrics = {
            str(key): float(value)
            for key, value in dict(raw_metrics).items()
            if isinstance(value, (int, float, np.number))
        }
        return feasible, violation, reasons, metrics

    def _evaluate_missing(self, sequences: Sequence[str]) -> dict[str, dict[str, object]]:
        records: dict[str, dict[str, object]] = {}
        basic_feasible: list[str] = []
        for sequence in sequences:
            feasible, violation, reasons, metrics = self._basic_constraint(sequence)
            record: dict[str, object] = {
                "sequence": sequence,
                "length": len(sequence),
                "basic_feasible": feasible,
                "filter_reasons": reasons,
                "constraint_violation": max(0.0, violation),
                "solrnn_in_domain": False,
                "toxic": False,
                "toxicity_score": None,
                "F1": self.infeasible_objective + max(0.0, violation),
                "F2": self.infeasible_objective + max(0.0, violation),
                "F3": self.infeasible_objective + max(0.0, violation),
            }
            record.update({f"rule_{key}": value for key, value in metrics.items()})
            records[sequence] = record
            if feasible:
                basic_feasible.append(sequence)

        if not basic_feasible:
            return records
        toxicity = self.toxinpred3_predictor.predict(basic_feasible)
        toxicity_scores = np.asarray(_value(toxicity, "score", "toxicity_score"), dtype=float)
        toxic_flags = np.asarray(_value(toxicity, "toxic"), dtype=bool)
        if toxicity_scores.shape != (len(basic_feasible),) or toxic_flags.shape != (
            len(basic_feasible),
        ):
            raise RuntimeError("ToxinPred3 returned a batch with the wrong shape.")
        target_sequences: list[str] = []
        threshold = float(getattr(self.toxinpred3_predictor, "threshold", 0.38))
        for index, sequence in enumerate(basic_feasible):
            record = records[sequence]
            score = float(toxicity_scores[index])
            toxic = bool(toxic_flags[index])
            record["toxicity_score"] = score
            record["toxic"] = toxic
            if toxic:
                record["filter_reasons"] = [*record["filter_reasons"], "toxinpred3_toxic"]
                record["constraint_violation"] = float(record["constraint_violation"]) + max(
                    1e-6, score - threshold
                )
            else:
                target_sequences.append(sequence)

        if not target_sequences:
            return records
        mic = self.mic_predictor.predict(target_sequences)
        f1 = np.asarray(_value(mic, "F1", "f1", "f1_mic"), dtype=float)
        broad = np.asarray(
            _value(mic, "broad_score", "broad_spectrum_score"), dtype=float
        )
        pmic = np.asarray(_value(mic, "pMIC_by_species", "pmic"), dtype=float)
        species = tuple(str(item) for item in _value(mic, "species_order", "species"))
        hemo = self.hemopi2_predictor.predict(target_sequences)
        hc50 = np.asarray(_value(hemo, "hc50_um"), dtype=float)
        f2 = np.asarray(getattr(hemo, "f2", -np.log10(hc50)), dtype=float)
        solubility = self.solrnn_predictor.predict(target_sequences)
        p_soluble = np.asarray(_value(solubility, "p_soluble"), dtype=float)
        f3 = np.asarray(_value(solubility, "f3"), dtype=float)
        sol_in_domain = np.asarray(_value(solubility, "in_domain"), dtype=bool)
        expected = len(target_sequences)
        arrays = (f1, broad, hc50, f2, p_soluble, f3, sol_in_domain)
        if any(array.shape != (expected,) for array in arrays):
            raise RuntimeError("At least one property predictor returned the wrong batch shape.")
        if pmic.shape != (expected, len(species)):
            raise RuntimeError("MIC-CNN returned a matrix inconsistent with species_order.")
        if not all(np.all(np.isfinite(array)) for array in arrays[:-1]):
            raise RuntimeError("At least one property predictor returned a non-finite value.")
        if np.any(hc50 <= 0.0) or np.any((p_soluble < 0.0) | (p_soluble > 1.0)):
            raise RuntimeError("A property predictor returned a value outside its valid range.")

        for index, sequence in enumerate(target_sequences):
            record = records[sequence]
            record.update(
                {
                    "broad_activity_score": float(broad[index]),
                    "broad_mic_score": float(broad[index]),
                    "F1": float(f1[index]),
                    "hc50_um": float(hc50[index]),
                    "F2": float(f2[index]),
                    "p_soluble": float(p_soluble[index]),
                    "F3": float(f3[index]),
                    "solrnn_in_domain": bool(sol_in_domain[index]),
                    "pmic_by_species": {
                        name: float(pmic[index, column])
                        for column, name in enumerate(species)
                    },
                }
            )
            if self.require_solrnn_in_domain and not sol_in_domain[index]:
                record["filter_reasons"] = [
                    *record["filter_reasons"],
                    "solrnn_out_of_domain",
                ]
                record["constraint_violation"] = float(record["constraint_violation"]) + 1.0

        return records

    def predict_property_records(
        self,
        sequences: Sequence[str],
    ) -> tuple[dict[str, object], ...]:
        """Score all sequences with the three frozen property predictors.

        This method deliberately omits rule and toxicity filtering.  It is used
        only to label candidate-Decoder calibration pairs for g(z); final
        candidates still pass through :meth:`evaluate` and all hard filters.
        """

        normalized = tuple(normalize_sequence(sequence) for sequence in sequences)
        if not normalized:
            return ()
        mic = self.mic_predictor.predict(normalized)
        broad = np.asarray(
            _value(mic, "broad_score", "broad_spectrum_score"),
            dtype=float,
        )
        hemo = self.hemopi2_predictor.predict(normalized)
        hc50 = np.asarray(_value(hemo, "hc50_um"), dtype=float)
        solubility = self.solrnn_predictor.predict(normalized)
        p_soluble = np.asarray(_value(solubility, "p_soluble"), dtype=float)
        sol_in_domain = np.asarray(
            _value(solubility, "in_domain"),
            dtype=bool,
        )
        expected_shape = (len(normalized),)
        if any(
            values.shape != expected_shape
            for values in (broad, hc50, p_soluble, sol_in_domain)
        ):
            raise RuntimeError(
                "A calibration property predictor returned the wrong batch shape."
            )
        if not all(
            np.all(np.isfinite(values)) for values in (broad, hc50, p_soluble)
        ):
            raise RuntimeError(
                "A calibration property predictor returned a non-finite value."
            )
        if np.any(hc50 <= 0.0) or np.any(
            (p_soluble < 0.0) | (p_soluble > 1.0)
        ):
            raise RuntimeError(
                "A calibration property predictor returned an invalid value."
            )
        return tuple(
            {
                "broad_activity_score": float(broad[index]),
                "broad_mic_score": float(broad[index]),
                "hc50_um": float(hc50[index]),
                "p_soluble": float(p_soluble[index]),
                "solrnn_in_domain": bool(sol_in_domain[index]),
            }
            for index in range(len(normalized))
        )

    def evaluate(self, sequences: Sequence[str]) -> EvaluationBatch:
        normalized = tuple(normalize_sequence(sequence) for sequence in sequences)
        if not normalized:
            return EvaluationBatch(
                (),
                np.empty((0, 3), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=bool),
                (),
            )
        unique = list(dict.fromkeys(normalized))
        records_by_sequence = self.cache.get_many(self.evaluator_key, unique)
        missing = [sequence for sequence in unique if sequence not in records_by_sequence]
        if missing:
            new_records = self._evaluate_missing(missing)
            serializable = {
                sequence: _to_jsonable(record) for sequence, record in new_records.items()
            }
            self.cache.set_many(self.evaluator_key, serializable)
            records_by_sequence.update(serializable)
        records = tuple(dict(records_by_sequence[sequence]) for sequence in normalized)
        objectives = np.asarray(
            [[record["F1"], record["F2"], record["F3"]] for record in records],
            dtype=np.float64,
        )
        violation = np.asarray(
            [record["constraint_violation"] for record in records], dtype=np.float64
        )
        feasible = violation <= 1e-12
        for index, record in enumerate(records):
            record["feasible"] = bool(feasible[index])
        return EvaluationBatch(normalized, objectives, violation, feasible, records)

    __call__ = evaluate


__all__ = ["CandidateEvaluator", "EvaluationBatch"]
