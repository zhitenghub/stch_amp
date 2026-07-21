from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config_io import load_config, resolve_path
from .predictors.mic_model import (
    DEFAULT_SPECIES,
    build_species_conditioned_mic_cnn,
    compute_species_statistics,
    encode_mic_frame,
    grouped_sequence_split,
    load_mic_dataset,
    species_sample_weights,
)
from .reproducibility import set_global_determinism


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train one species-conditioned CNN on six source Activity tables."
        )
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_DIR / "configs" / "mic_cnn.json"),
        help="Path to config JSON.",
    )
    return parser.parse_args()


def regression_metrics(
    target: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, float | int | None]:
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if target.shape != prediction.shape:
        raise ValueError("Target and prediction shapes do not match.")
    if not np.all(np.isfinite(target)) or not np.all(np.isfinite(prediction)):
        raise ValueError("Target and prediction values must be finite.")
    if target.size == 0:
        return {"n": 0, "mae": None, "rmse": None, "pearson_r": None}
    residual = prediction - target
    pearson: float | None = None
    if target.size >= 2 and target.std() > 0.0 and prediction.std() > 0.0:
        value = float(np.corrcoef(target, prediction)[0, 1])
        pearson = value if math.isfinite(value) else None
    return {
        "n": int(target.size),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "pearson_r": pearson,
    }


def evaluate_split(
    model,
    frame: pd.DataFrame,
    *,
    max_length: int,
    species_to_id: dict[str, int],
    batch_size: int,
):
    inputs, targets = encode_mic_frame(
        frame, max_length=max_length, species_to_id=species_to_id
    )
    predictions = np.asarray(
        model.predict(inputs, batch_size=batch_size, verbose=0), dtype=np.float64
    ).reshape(-1)
    result: dict[str, object] = {"overall": regression_metrics(targets, predictions)}
    for species_id in species_to_id:
        mask = frame["Species"].to_numpy() == species_id
        result[species_id] = regression_metrics(targets[mask], predictions[mask])
    return result


def main() -> None:
    args = parse_args()
    config, base_dir = load_config(args.config)
    data_config = config["data"]
    split_config = config["split"]
    model_config = config["model"]
    train_config = config["training"]

    try:
        import tensorflow as tf
        from tensorflow import keras
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "TensorFlow is required. Activate the conda environment 'iter' before training."
        ) from exc

    seed = int(train_config.get("seed", 17))
    set_global_determinism(seed, tf)
    species = tuple(data_config.get("species", DEFAULT_SPECIES))
    if len(species) != len(set(species)):
        raise ValueError("data.species contains duplicate identifiers.")
    species_to_id = {name: index for index, name in enumerate(species)}
    max_length = int(model_config["max_length"])

    frame = load_mic_dataset(
        resolve_path(base_dir, data_config["data_dir"]),
        species,
        min_length=int(data_config.get("min_length", 1)),
        max_length=max_length,
        drop_invalid=bool(data_config.get("drop_invalid", False)),
    )
    splits = grouped_sequence_split(
        frame,
        train_fraction=float(split_config.get("train_fraction", 0.8)),
        validation_fraction=float(split_config.get("validation_fraction", 0.1)),
        test_fraction=float(split_config.get("test_fraction", 0.1)),
        seed=int(split_config.get("seed", seed)),
        similarity_kmer_size=int(split_config.get("similarity_kmer_size", 3)),
        similarity_jaccard_threshold=float(
            split_config.get("similarity_jaccard_threshold", 0.5)
        ),
    )
    for split_name, split_frame in splits.items():
        if split_frame.empty:
            raise RuntimeError(f"The grouped {split_name} split is empty.")
    train_inputs, train_targets = encode_mic_frame(
        splits["train"], max_length=max_length, species_to_id=species_to_id
    )
    validation_inputs, validation_targets = encode_mic_frame(
        splits["validation"], max_length=max_length, species_to_id=species_to_id
    )
    train_weights = species_sample_weights(splits["train"]["Species"], species)
    validation_weights = species_sample_weights(splits["validation"]["Species"], species)

    model = build_species_conditioned_mic_cnn(
        max_length=max_length,
        num_species=len(species),
        aa_embedding_dim=int(model_config.get("aa_embedding_dim", 32)),
        species_embedding_dim=int(model_config.get("species_embedding_dim", 8)),
        conv_filters=int(model_config.get("conv_filters", 96)),
        kernel_sizes=tuple(int(value) for value in model_config.get("kernel_sizes", [3, 5, 7])),
        dense_units=int(model_config.get("dense_units", 128)),
        dropout=float(model_config.get("dropout", 0.2)),
    )
    model.compile(
        optimizer=keras.optimizers.Adam(float(train_config.get("learning_rate", 1e-3))),
        loss=keras.losses.Huber(delta=float(train_config.get("huber_delta", 1.0))),
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )

    output_dir = resolve_path(base_dir, train_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(train_config.get("early_stopping_patience", 12)),
            min_delta=float(train_config.get("early_stopping_min_delta", 1e-4)),
            restore_best_weights=True,
        ),
        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.CSVLogger(str(output_dir / "training_log.csv")),
    ]
    history = model.fit(
        train_inputs,
        train_targets,
        sample_weight=train_weights,
        validation_data=(validation_inputs, validation_targets, validation_weights),
        epochs=int(train_config.get("epochs", 100)),
        batch_size=int(train_config.get("batch_size", 128)),
        shuffle=True,
        callbacks=callbacks,
        verbose=int(train_config.get("verbose", 1)),
    )
    recorded_history = {
        name: [float(value) for value in values]
        for name, values in history.history.items()
    }
    if any(
        not math.isfinite(value)
        for values in recorded_history.values()
        for value in values
    ):
        raise RuntimeError(
            "MIC-CNN training produced a non-finite metric; the model was not saved."
        )

    means, standard_deviations = compute_species_statistics(splits["train"], species)
    metrics = {
        split_name: evaluate_split(
            model,
            split_frame,
            max_length=max_length,
            species_to_id=species_to_id,
            batch_size=int(train_config.get("batch_size", 128)),
        )
        for split_name, split_frame in splits.items()
    }
    model.save(output_dir / "mic_cnn.keras")
    species_statistics = {
        name: {"mean": float(means[index]), "std": float(standard_deviations[index])}
        for index, name in enumerate(species)
    }
    grouping_metadata = dict(
        splits["train"].attrs.get("similarity_grouping", {})
    )
    total_unique_sequences = int(frame["Sequence"].nunique())
    metadata = {
        "model_type": "species_conditioned_mic_cnn",
        "target_column": "Activity",
        "target_interpretation": data_config.get(
            "activity_interpretation", "source Activity; larger values mean stronger activity"
        ),
        "species": list(species),
        "species_order": list(species),
        "species_to_id": species_to_id,
        "max_length": max_length,
        "species_statistics": species_statistics,
        "species_mean": [float(value) for value in means],
        "species_std": [float(value) for value in standard_deviations],
        "broad_spectrum_aggregation": {
            "mean_weight": float(config.get("aggregation", {}).get("mean_weight", 0.7)),
            "weakest_weight": float(config.get("aggregation", {}).get("weakest_weight", 0.3)),
            "formula": (
                "score = mean_weight * mean(z_Activity) + weakest_weight * "
                "min(z_Activity); F1 = -score"
            ),
        },
        "split": {
            "method": "connected amino-acid k-mer Jaccard similarity groups",
            "seed": int(split_config.get("seed", seed)),
            "similarity_kmer_size": int(
                split_config.get("similarity_kmer_size", 3)
            ),
            "similarity_jaccard_threshold": float(
                split_config.get("similarity_jaccard_threshold", 0.5)
            ),
            **grouping_metadata,
            "requested_sequence_fractions": {
                "train": float(split_config.get("train_fraction", 0.8)),
                "validation": float(
                    split_config.get("validation_fraction", 0.1)
                ),
                "test": float(split_config.get("test_fraction", 0.1)),
            },
            "actual_sequence_fractions": {
                name: float(value["Sequence"].nunique() / total_unique_sequences)
                for name, value in splits.items()
            },
            "rows": {name: int(len(value)) for name, value in splits.items()},
            "unique_sequences": {
                name: int(value["Sequence"].nunique()) for name, value in splits.items()
            },
            "similarity_groups": {
                name: int(value["SimilarityGroup"].nunique())
                for name, value in splits.items()
            },
        },
        "training": {
            "seed": seed,
            "tensorflow_deterministic_ops": True,
            "epochs_requested": int(train_config.get("epochs", 100)),
            "epochs_completed": int(len(history.history["loss"])),
            "best_validation_loss": float(min(history.history["val_loss"])),
            "loss": "Huber",
            "species_balancing": (
                "inverse row frequency, normalized to mean one for train and "
                "validation"
            ),
        },
        "metrics": metrics,
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            metadata,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    split_manifest = pd.concat(
        [value.assign(Split=name) for name, value in splits.items()], ignore_index=True
    )
    split_manifest.to_csv(output_dir / "split_manifest.csv", index=False)
    print(
        f"Loaded {len(frame)} aggregated Activity measurements from "
        f"{frame['Sequence'].nunique()} peptides."
    )
    print(f"Saved MIC-CNN to {output_dir / 'mic_cnn.keras'}")
    print(f"Saved metrics and normalization statistics to {output_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
