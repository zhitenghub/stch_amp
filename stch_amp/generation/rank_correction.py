"""Frozen third-party score correction for generated peptide ranking.

The fitted trees operate on completed peptide records. Differentiable VAE
guidance continues to use the original sequence-property predictors.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from scipy.stats import spearmanr

from ..gen_iter import _flatten_record


TARGETS = (
    ("mic_sa_um", "rank_corrected_log10_MIC_Staphylococcus aureus"),
    ("mic_ec_um", "rank_corrected_log10_MIC_Escherichia coli"),
    ("mic_pa_um", "rank_corrected_log10_MIC_Pseudomonas aeruginosa"),
    ("hc50_um", "rank_corrected_log10_hc50"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RankCorrector:
    """Fit the validated four-target correction on fixed historical pairs."""

    def __init__(
        self,
        *,
        paired_scores_path: Path,
        method_path: Path,
        training_iterations: Sequence[int],
        training_records: Sequence[Mapping[str, object]],
        random_seed: int,
        objective_config: Mapping[str, float],
        mean_weight: float,
        weakest_weight: float,
    ) -> None:
        if not training_iterations or len(set(training_iterations)) != len(training_iterations):
            raise ValueError("Rank correction requires distinct training iterations.")
        if not 0 <= mean_weight <= 1 or not 0 <= weakest_weight <= 1:
            raise ValueError("Rank correction MIC weights must be in [0, 1].")
        if not math.isclose(mean_weight + weakest_weight, 1.0):
            raise ValueError("Rank correction MIC weights must sum to one.")
        self.mean_weight = float(mean_weight)
        self.weakest_weight = float(weakest_weight)
        self.objective_config = dict(objective_config)
        required_objectives = (
            "mic_target_um", "hc50_target_um", "mic_scale", "hc50_scale",
            "target_softplus_temperature",
        )
        if any(float(self.objective_config[name]) <= 0 for name in required_objectives):
            raise ValueError("Rank correction objective scales and targets must be positive.")

        with method_path.open("r", encoding="utf-8") as handle:
            method = json.load(handle)
        features = method.get("features")
        if not isinstance(features, list) or not features or len(set(features)) != len(features):
            raise ValueError("Rank correction method requires unique feature names.")
        self.features = tuple(features)
        parameters = method["model_parameters"]
        pairs = pd.read_csv(paired_scores_path)
        required_pairs = {"iteration", "sequence", *(target for target, _ in TARGETS)}
        missing_pairs = required_pairs.difference(pairs.columns)
        if missing_pairs:
            raise ValueError(f"Rank correction pairs lack columns: {sorted(missing_pairs)}")
        observed_iterations = set(pairs["iteration"].astype(int))
        if observed_iterations != set(training_iterations):
            raise ValueError(
                "Rank correction training iterations differ from the frozen config."
            )
        if (
            pairs.duplicated(["iteration", "sequence"]).any()
            or pairs["sequence"].duplicated().any()
        ):
            raise ValueError("Rank correction training sequences must be unique.")
        self.training_sequences = frozenset(pairs["sequence"])
        if len(training_records) != len(pairs):
            raise ValueError("Rank correction records must align with paired sequences.")
        flat_records = [_flatten_record(record) for record in training_records]
        for pair, record in zip(pairs.itertuples(index=False), flat_records):
            if pair.sequence != record.get("sequence") or not record.get("basic_feasible"):
                raise ValueError("Rank correction record order or feasibility differs from pairs.")
            missing_features = set(self.features).difference(record)
            if missing_features:
                raise ValueError(
                    f"Rank correction features are missing: {sorted(missing_features)}"
                )
        training_features = pd.DataFrame(flat_records).loc[:, list(self.features)]
        training_features = training_features.apply(pd.to_numeric, errors="raise")
        if np.isinf(training_features.to_numpy(dtype=float)).any():
            raise ValueError("Rank correction training features contain infinity.")

        self.models: dict[str, Pipeline] = {}
        for target, _ in TARGETS:
            concentrations = pd.to_numeric(pairs[target], errors="raise").to_numpy(dtype=float)
            if not np.all(np.isfinite(concentrations)) or np.any(concentrations <= 0):
                raise ValueError(f"Rank correction target {target} must be positive and finite.")
            model = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("trees", ExtraTreesRegressor(
                    n_estimators=int(parameters["n_estimators"]),
                    max_depth=int(parameters["max_depth"]),
                    min_samples_leaf=int(parameters["min_samples_leaf"]),
                    max_features=float(parameters["max_features"]),
                    random_state=int(random_seed),
                    n_jobs=-1,
                )),
            ])
            model.fit(training_features, np.log10(concentrations))
            self.models[target] = model

        self.signature = {
            "method_sha256": _sha256(method_path),
            "paired_scores_sha256": _sha256(paired_scores_path),
            "training_iterations": sorted(int(value) for value in training_iterations),
            "training_count": len(pairs),
            "training_sequence_sha256": hashlib.sha256(
                "\n".join(sorted(pairs["sequence"])).encode("utf-8")
            ).hexdigest(),
            "training_feature_sha256": hashlib.sha256(
                training_features.to_numpy(dtype=np.float64).tobytes()
            ).hexdigest(),
            "features": list(self.features),
            "model_parameters": {
                "n_estimators": int(parameters["n_estimators"]),
                "max_depth": int(parameters["max_depth"]),
                "min_samples_leaf": int(parameters["min_samples_leaf"]),
                "max_features": float(parameters["max_features"]),
                "random_seed": int(random_seed),
            },
            "objective_config": self.objective_config,
            "mean_weight": self.mean_weight,
            "weakest_weight": self.weakest_weight,
            "scikit_learn_version": sklearn.__version__,
        }

    def annotate_records(self, records: Sequence[dict[str, object]]) -> None:
        """Add corrected log scores and selection losses to feasible records in place."""

        if not records:
            return
        flat_records = [_flatten_record(record) for record in records]
        for record in flat_records:
            missing = set(self.features).difference(record)
            if missing:
                raise ValueError(f"Candidate lacks rank correction features: {sorted(missing)}")
        frame = pd.DataFrame(flat_records).loc[:, list(self.features)]
        frame = frame.apply(pd.to_numeric, errors="raise")
        if np.isinf(frame.to_numpy(dtype=float)).any():
            raise ValueError("Candidate rank correction features contain infinity.")
        predicted = {
            target: model.predict(frame)
            for target, model in self.models.items()
        }
        if not all(np.all(np.isfinite(values)) for values in predicted.values()):
            raise RuntimeError("Rank corrector returned a non-finite score.")
        mic = np.column_stack([predicted[target] for target, _ in TARGETS[:3]])
        broad_mic = (
            self.mean_weight * np.mean(mic, axis=1)
            + self.weakest_weight * np.max(mic, axis=1)
        )
        hc50 = predicted["hc50_um"]
        config = self.objective_config
        tau = float(config["target_softplus_temperature"])
        mic_scale = float(config["mic_scale"])
        hc50_scale = float(config["hc50_scale"])
        mic_gap = broad_mic - math.log10(float(config["mic_target_um"]))
        hc50_gap = math.log10(float(config["hc50_target_um"])) - hc50
        mic_loss = tau * np.logaddexp(0.0, mic_gap / mic_scale / tau)
        hc50_loss = tau * np.logaddexp(0.0, hc50_gap / hc50_scale / tau)
        for index, record in enumerate(records):
            record.update({
                output_name: float(predicted[target][index])
                for target, output_name in TARGETS
            })
            record["rank_corrected_broad_log10_mic"] = float(broad_mic[index])
            record["rank_corrected_F1"] = float(
                mic_loss[index] + float(record["mic_ood_penalty"]) / mic_scale
            )
            record["rank_corrected_F2"] = float(
                hc50_loss[index] + float(record["hc50_ood_penalty"]) / hc50_scale
            )

    def validate_holdout(
        self,
        records: Sequence[Mapping[str, object]],
        *,
        scores_path: Path,
    ) -> dict[str, object]:
        """Check improvement on the frozen, unseen iteration before generation."""

        scores = pd.read_csv(scores_path)
        needed = {"sequence", *(target for target, _ in TARGETS)}
        missing = needed.difference(scores.columns)
        if missing or scores["sequence"].duplicated().any():
            raise ValueError("Rank correction holdout scores are incomplete or duplicated.")
        sequences = [str(record["sequence"]) for record in records]
        if len(sequences) != 200 or len(set(sequences)) != 200:
            raise ValueError("Rank correction holdout requires 200 unique sequences.")
        if set(sequences) & self.training_sequences:
            raise ValueError("Rank correction holdout overlaps training sequences.")
        if set(scores["sequence"]) != set(sequences):
            raise ValueError("Rank correction holdout scores do not match sequences.")
        aligned = scores.set_index("sequence").loc[sequences]
        flat_records = [_flatten_record(record) for record in records]
        corrected_records = [dict(record) for record in records]
        self.annotate_records(corrected_records)
        raw_columns = (
            "robust_log10_MIC_Staphylococcus aureus",
            "robust_log10_MIC_Escherichia coli",
            "robust_log10_MIC_Pseudomonas aeruginosa",
            "robust_log10_hc50",
        )
        metrics: dict[str, object] = {}
        all_passed = True
        for (target, corrected_column), raw_column in zip(TARGETS, raw_columns):
            reference = aligned[target].to_numpy(dtype=float)
            if not np.all(np.isfinite(reference)) or np.any(reference <= 0):
                raise ValueError("Rank correction holdout concentrations must be positive.")
            reference_log = np.log10(reference)
            raw = np.asarray([float(record[raw_column]) for record in flat_records])
            corrected = np.asarray([
                float(record[corrected_column]) for record in corrected_records
            ])
            raw_rho = float(spearmanr(raw, reference_log).statistic)
            corrected_rho = float(spearmanr(corrected, reference_log).statistic)
            if target == "hc50_um":
                raw_top = np.argsort(-raw)[:20]
                corrected_top = np.argsort(-corrected)[:20]
                external_pass = reference >= 100.0
            else:
                raw_top = np.argsort(raw)[:20]
                corrected_top = np.argsort(corrected)[:20]
                external_pass = reference <= 10.0
            raw_hits = int(np.count_nonzero(external_pass[raw_top]))
            corrected_hits = int(np.count_nonzero(external_pass[corrected_top]))
            passed = bool(
                math.isfinite(raw_rho) and math.isfinite(corrected_rho)
                and corrected_rho > raw_rho
                and corrected_hits >= raw_hits
            )
            all_passed &= passed
            metrics[target] = {
                "raw_spearman": raw_rho,
                "corrected_spearman": corrected_rho,
                "raw_top20_pass_count": raw_hits,
                "corrected_top20_pass_count": corrected_hits,
                "passed": passed,
            }
        return {
            "passed": all_passed,
            "sample_count": len(records),
            "external_scores_sha256": _sha256(scores_path),
            "properties": metrics,
        }


__all__ = ["RankCorrector"]
