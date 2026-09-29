"""Isolated PA MIC threshold-weighting pilot; never changes production models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import average_precision_score
from tensorflow import keras

from stch_amp.predictors.property_model import load_mic_rows
from stch_amp.reproducibility import set_global_determinism
from stch_amp.train_properties import (
    _predict_standardized,
    _prepare_mic_splits,
    _training_arguments,
    train_regressor,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PA = "Pseudomonas aeruginosa"
THRESHOLD_UM = 10.0
NEAR_THRESHOLD_LOW_UM = 5.0
NEAR_THRESHOLD_HIGH_UM = 20.0
WEIGHT_MULTIPLIER = 2.0


def _metrics(
    model: keras.Model,
    rows: pd.DataFrame,
    *,
    species: tuple[str, ...],
    means: np.ndarray,
    scales: np.ndarray,
    batch_size: int,
    max_length: int,
) -> dict[str, dict[str, float | int]]:
    species_to_index = {name: index for index, name in enumerate(species)}
    standardized = _predict_standardized(
        model,
        rows,
        max_length=max_length,
        batch_size=batch_size,
        species_to_index=species_to_index,
    )
    indices = rows["Species"].map(species_to_index).to_numpy(dtype=np.int32)
    predicted = standardized * scales[indices] + means[indices]
    observed = rows["Log10MIC_uM"].to_numpy(dtype=np.float64)
    result: dict[str, dict[str, float | int]] = {}
    for name in species:
        mask = rows["Species"].eq(name).to_numpy()
        actual_positive = observed[mask] <= np.log10(THRESHOLD_UM)
        predicted_positive = predicted[mask] <= np.log10(THRESHOLD_UM)
        true_positive = int(np.count_nonzero(actual_positive & predicted_positive))
        selected = int(np.count_nonzero(predicted_positive))
        decile_count = max(1, int(np.ceil(np.count_nonzero(mask) * 0.1)))
        top_indices = np.argsort(predicted[mask])[:decile_count]
        result[name] = {
            "n": int(np.count_nonzero(mask)),
            "actual_pass_10": int(np.count_nonzero(actual_positive)),
            "predicted_pass_10": selected,
            "precision_10": true_positive / selected if selected else 0.0,
            "recall_10": true_positive / int(np.count_nonzero(actual_positive)),
            "average_precision": float(
                average_precision_score(actual_positive, -predicted[mask])
            ),
            "top_decile_precision": float(np.mean(actual_positive[top_indices])),
            "log10_mae": float(np.mean(np.abs(observed[mask] - predicted[mask]))),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs/experiment_01/analysis/pa_mic_threshold_pilot",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite pilot output: {args.output}")
    if args.epochs < 1 or args.learning_rate <= 0:
        raise ValueError("epochs and learning-rate must be positive")

    snapshot = PROJECT_ROOT / (
        "data/experiment_01/intermediate/reproducibility/"
        "input_configs/property_model.json"
    )
    config = json.loads(snapshot.read_text(encoding="utf-8"))
    model_path = PROJECT_ROOT / (
        f"outputs/experiment_01/training/properties/mic_model_seed_{args.seed}.keras"
    )
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    species = tuple(config["data"]["species"])
    max_length = int(config["model"]["max_length"])
    rows = load_mic_rows(
        PROJECT_ROOT / config["data"]["mic_csv"], species, max_length=max_length
    )
    manifest = pd.read_csv(PROJECT_ROOT / config["data"]["split_manifest"])
    splits = _prepare_mic_splits(
        rows,
        species=species,
        benchmark_manifest=manifest,
        split_config=config["split"]["mic"],
    )
    means, scales = splits["train"].attrs["normalization"]
    baseline = keras.models.load_model(model_path, compile=False)
    batch_size = int(config["training"]["batch_size"])
    metric_args = dict(
        species=species, means=means, scales=scales,
        batch_size=batch_size, max_length=max_length,
    )
    baseline_validation = _metrics(baseline, splits["validation"], **metric_args)
    baseline_test = _metrics(baseline, splits["test"], **metric_args)

    train_rows = splits["train"].copy()
    near_pa = train_rows["Species"].eq(PA) & train_rows["MIC_uM"].between(
        NEAR_THRESHOLD_LOW_UM, NEAR_THRESHOLD_HIGH_UM
    )
    weighted_count = int(near_pa.sum())
    if weighted_count == 0:
        raise ValueError("No PA training examples are near the MIC threshold")
    train_rows.loc[near_pa, "SampleWeight"] *= WEIGHT_MULTIPLIER
    training_args = _training_arguments(config["training"])
    training_args.update(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        patience=min(5, args.epochs),
        verbose=0,
        seed=args.seed,
    )
    set_global_determinism(args.seed, tf)
    candidate = keras.models.load_model(model_path, compile=False)
    history = train_regressor(
        candidate, train_rows, splits["validation"],
        max_length=max_length,
        species_to_index={name: index for index, name in enumerate(species)},
        **training_args,
    )
    candidate_validation = _metrics(candidate, splits["validation"], **metric_args)
    candidate_test = _metrics(candidate, splits["test"], **metric_args)
    report = {
        "status": "isolated_pilot_not_integrated",
        "source_model": str(model_path),
        "config_snapshot": str(snapshot),
        "seed": args.seed,
        "training": {
            "epochs_requested": args.epochs,
            "epochs_completed": len(history),
            "learning_rate": args.learning_rate,
            "pa_near_threshold_train_rows": weighted_count,
            "pa_near_threshold_range_um": [
                NEAR_THRESHOLD_LOW_UM, NEAR_THRESHOLD_HIGH_UM
            ],
            "sample_weight_multiplier": WEIGHT_MULTIPLIER,
        },
        "baseline": {"validation": baseline_validation, "test": baseline_test},
        "candidate": {"validation": candidate_validation, "test": candidate_test},
        "note": (
            "Experimental MIC labels only. Official validation selected epochs; "
            "official test is reported once. QMAP pretraining may overlap "
            "official test sequences and is not a sequence-unseen evaluation."
        ),
    }
    args.output.mkdir(parents=True)
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    candidate.save(args.output / f"mic_model_seed_{args.seed}_pilot.keras")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
