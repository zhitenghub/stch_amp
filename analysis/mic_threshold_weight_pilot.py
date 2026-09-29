"""Isolated MIC training-weight pilot against an existing single ensemble member.

Only experimental MIC labels determine training weights. The published
esAMPMIC predictor is not loaded or called by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
import tensorflow as tf
from tensorflow import keras

from stch_amp.predictors.property_model import build_mic_model
from stch_amp.reproducibility import configure_visible_gpus, set_global_determinism
from stch_amp.train_properties import (
    _bootstrap_similarity_groups,
    _initialize_trainable_weights,
    _mic_physicochemical_statistics,
    _predict_standardized_ensemble,
    _prepare_mic_splits,
    _training_arguments,
    load_mic_rows,
    train_regressor,
)


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "outputs/experiment_01"
CONFIG_PATH = BASELINE / "intermediate/reproducibility/input_configs/property_model.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _add_potency_weights(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Upweight short potent labels without changing each species' total weight."""
    weighted = rows.copy()
    lengths = weighted["Sequence"].str.len().to_numpy(dtype=np.int32)
    mic = weighted["MIC_uM"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(mic)) or np.any(mic <= 0.0):
        raise ValueError("MIC training labels must be finite and positive.")
    short = (lengths >= 15) & (lengths <= 30)
    factors = np.ones(len(weighted), dtype=np.float64)
    factors[short & (mic <= 17.8)] = 1.5
    factors[short & (mic <= 10.0)] = 2.0
    species_values = weighted["Species"].astype(str).to_numpy()
    counts: dict[str, object] = {}
    for species in sorted(set(species_values)):
        selected = species_values == species
        factors[selected] /= factors[selected].mean()
        counts[species] = {
            "all": int(selected.sum()),
            "short_mic_le_10": int((selected & short & (mic <= 10.0)).sum()),
            "short_mic_10_to_17_8": int(
                (selected & short & (mic > 10.0) & (mic <= 17.8)).sum()
            ),
            "short_mic_gt_17_8": int((selected & short & (mic > 17.8)).sum()),
        }
    original = weighted["SampleWeight"].to_numpy(dtype=np.float64)
    weighted["SampleWeight"] = original * factors
    for species in counts:
        selected = species_values == species
        if not np.isclose(
            weighted.loc[selected, "SampleWeight"].sum(),
            float(original[selected].sum()),
        ):
            raise RuntimeError(f"Species weight total changed: {species}")
    return weighted, counts


def _predicted_log_mic(
    model: keras.Model,
    rows: pd.DataFrame,
    *,
    species: tuple[str, ...],
    means: np.ndarray,
    scales: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    species_to_index = {name: index for index, name in enumerate(species)}
    standardized, _ = _predict_standardized_ensemble(
        [model], rows, max_length=40, batch_size=batch_size,
        species_to_index=species_to_index,
    )
    indices = np.asarray(
        [species_to_index[name] for name in rows["Species"].astype(str)],
        dtype=np.int32,
    )
    return standardized * scales[indices] + means[indices]


def _metrics(rows: pd.DataFrame, predictions: np.ndarray) -> dict[str, object]:
    observed = rows["Log10MIC_uM"].to_numpy(dtype=np.float64)
    result: dict[str, object] = {}
    species_values = rows["Species"].astype(str).to_numpy()
    lengths = rows["Sequence"].str.len().to_numpy(dtype=np.int32)
    for species in sorted(set(species_values)):
        for length_name, length_mask in (
            ("all_lengths", np.ones(len(rows), dtype=bool)),
            ("15_to_30_aa", (lengths >= 15) & (lengths <= 30)),
        ):
            mask = (species_values == species) & length_mask
            truth = observed[mask]
            predicted = predictions[mask]
            if len(truth) < 2:
                raise ValueError(f"Insufficient evaluation rows: {species}, {length_name}")
            selected_count = max(1, math.ceil(0.1 * len(truth)))
            selected = np.argsort(predicted, kind="mergesort")[:selected_count]
            row: dict[str, object] = {
                "n": int(len(truth)),
                "spearman": float(spearmanr(truth, predicted).statistic),
                "mae_log10_um": float(np.mean(np.abs(truth - predicted))),
            }
            for threshold_um in (10.0, 17.8):
                positive = truth <= math.log10(threshold_um)
                name = "10" if threshold_um == 10.0 else "17_8"
                row[f"true_pass_{name}"] = int(positive.sum())
                row[f"average_precision_{name}"] = (
                    float(average_precision_score(positive, -predicted))
                    if positive.any() and not positive.all() else None
                )
                row[f"top_10pct_pass_rate_{name}"] = float(positive[selected].mean())
            result[f"{species}/{length_name}"] = row
    return result


def _evaluate_ensemble(output: Path) -> None:
    report_path = output / "ensemble_official_test_report.json"
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite ensemble report: {report_path}")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data_config = config["data"]
    species = tuple(data_config["species"])
    rows = load_mic_rows(ROOT / data_config["mic_csv"], species, max_length=40)
    split_manifest = pd.read_csv(ROOT / data_config["split_manifest"])
    splits = _prepare_mic_splits(
        rows, species=species, benchmark_manifest=split_manifest,
        split_config=config["split"]["mic"],
    )
    means, scales = splits["train"].attrs["normalization"]
    test_rows = splits["test"]
    species_to_index = {name: index for index, name in enumerate(species)}
    row_species = np.asarray(
        [species_to_index[name] for name in test_rows["Species"].astype(str)],
        dtype=np.int32,
    )
    model_paths = {
        "baseline": [
            BASELINE / f"training/properties/mic_model_seed_{seed}.keras"
            for seed in (29, 47, 71)
        ],
        "weighted": [
            output / "mic_model_seed_29.keras",
            output / "seed_47/mic_model_seed_47.keras",
            output / "seed_71/mic_model_seed_71.keras",
        ],
    }
    for paths in model_paths.values():
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
    results: dict[str, object] = {}
    for name, paths in model_paths.items():
        models = [keras.models.load_model(path, compile=False) for path in paths]
        standardized, _ = _predict_standardized_ensemble(
            models, test_rows, max_length=40,
            batch_size=int(config["training"]["batch_size"]),
            species_to_index=species_to_index,
        )
        predictions = standardized * scales[row_species] + means[row_species]
        results[name] = _metrics(test_rows, predictions)
        del models
        keras.backend.clear_session()
    report = {
        "purpose": "three-member ensemble threshold-weight ablation; not production",
        "evaluation": "esAMPMIC official held-out experimental test",
        "model_sha256": {
            name: {str(path): _sha256(path) for path in paths}
            for name, paths in model_paths.items()
        },
        "test_rows": int(len(test_rows)),
        **results,
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print(f"Saved ensemble comparison: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(29, 47, 71))
    parser.add_argument("--evaluate-ensemble", action="store_true")
    args = parser.parse_args()
    if args.evaluate_ensemble:
        if args.seed is not None:
            parser.error("--seed cannot be combined with --evaluate-ensemble")
        configure_visible_gpus(tf)
        _evaluate_ensemble(args.output.resolve())
        return
    if args.seed is None:
        parser.error("--seed is required when training a member")
    seed = args.seed
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite pilot output: {output}")
    baseline_model = BASELINE / f"training/properties/mic_model_seed_{seed}.keras"
    initial_model = (
        BASELINE / f"training/properties/qmap_pretraining/mic_model_seed_{seed}.keras"
    )
    for path in (CONFIG_PATH, baseline_model, initial_model):
        if not path.is_file():
            raise FileNotFoundError(path)
    configure_visible_gpus(tf)
    set_global_determinism(seed, tf)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data_config = config["data"]
    model_config = config["model"]
    training_config = config["training"]
    if training_config.get("balanced_mic_batches", False):
        raise ValueError("This pilot requires ordinary batches with sample weights.")
    species = tuple(data_config["species"])
    if int(model_config["max_length"]) != 40:
        raise ValueError("This pilot requires the existing 40-aa MIC model.")
    rows = load_mic_rows(ROOT / data_config["mic_csv"], species, max_length=40)
    split_manifest = pd.read_csv(ROOT / data_config["split_manifest"])
    splits = _prepare_mic_splits(
        rows, species=species, benchmark_manifest=split_manifest,
        split_config=config["split"]["mic"],
    )
    means, scales = splits["train"].attrs["normalization"]
    statistics = _mic_physicochemical_statistics(splits["train"], max_length=40)
    model = build_mic_model(
        max_length=40, species_count=len(species), pretrained_encoder=None,
        physicochemical_mean=statistics["mean"],
        physicochemical_variance=statistics["variance"],
        **model_config["mic"],
    )
    initialization = _initialize_trainable_weights(model, initial_model)
    bootstrap = _bootstrap_similarity_groups(
        splits["train"], seed=seed, required_column="Species",
    )
    weighted, weight_counts = _add_potency_weights(bootstrap)
    output.mkdir(parents=True, exist_ok=True)
    train_arguments = _training_arguments(training_config)
    train_arguments["seed"] = seed
    train_arguments["verbose"] = 1
    history = train_regressor(
        model, weighted, splits["validation"], max_length=40,
        species_to_index={name: index for index, name in enumerate(species)},
        **train_arguments,
    )
    candidate_path = output / f"mic_model_seed_{seed}.keras"
    model.save(candidate_path)
    baseline = keras.models.load_model(baseline_model, compile=False)
    test_rows = splits["test"]
    baseline_prediction = _predicted_log_mic(
        baseline, test_rows, species=species, means=means, scales=scales,
        batch_size=int(training_config["batch_size"]),
    )
    candidate_prediction = _predicted_log_mic(
        model, test_rows, species=species, means=means, scales=scales,
        batch_size=int(training_config["batch_size"]),
    )
    report = {
        "purpose": "isolated single-member threshold-weight ablation; not production",
        "member_seed": seed,
        "training_labels": "esAMPMIC official train experimental MIC only",
        "validation_use": "original unweighted validation loss for early stopping",
        "evaluation": "official held-out test; no third-party model scores used",
        "weight_rule": {
            "15_to_30_aa_mic_le_10": 2.0,
            "15_to_30_aa_mic_10_to_17_8": 1.5,
            "other": 1.0,
            "normalization": "preserve each species' total sample weight after bootstrap",
        },
        "weight_counts": weight_counts,
        "initialization": initialization,
        "source_sha256": {
            str(path): _sha256(path)
            for path in (CONFIG_PATH, baseline_model, initial_model)
        },
        "epochs_completed": len(history),
        "baseline": _metrics(test_rows, baseline_prediction),
        "weighted": _metrics(test_rows, candidate_prediction),
    }
    (output / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8",
    )
    (output / "official_test_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print(f"Saved official-test comparison: {output / 'official_test_report.json'}")


if __name__ == "__main__":
    main()
