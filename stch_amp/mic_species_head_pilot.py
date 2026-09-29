"""Evaluate small SA/PA MIC residual heads without replacing the predictor."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from tensorflow import keras

from .predictors.property_model import one_hot_inputs


MEMBER_SEEDS = (29, 47, 71)
TARGET_SPECIES = ("Staphylococcus aureus", "Pseudomonas aeruginosa")
MAX_EPOCHS = 60
MIC_THRESHOLD_LOG10_UM = 1.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract(
    models: list[keras.Model],
    rows: pd.DataFrame,
    *,
    species_index: int,
    max_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return mean frozen features and standardized MIC predictions."""

    extractors = [
        keras.Model(
            model.inputs,
            [model.output, model.get_layer("mic_conditioned_features").output],
        )
        for model in models
    ]
    feature_batches: list[np.ndarray] = []
    prediction_batches: list[np.ndarray] = []
    for start in range(0, len(rows), 256):
        sequences = rows["Sequence"].iloc[start : start + 256].astype(str).tolist()
        probabilities, lengths = one_hot_inputs(sequences, max_length)
        inputs = [
            tf.convert_to_tensor(probabilities, dtype=tf.float32),
            tf.convert_to_tensor(lengths, dtype=tf.int32),
            tf.fill([len(sequences)], species_index),
        ]
        member_results = [extractor(inputs, training=False) for extractor in extractors]
        prediction_batches.append(
            np.mean(
                [np.asarray(result[0]).reshape(-1) for result in member_results],
                axis=0,
            ).astype(np.float32)
        )
        feature_batches.append(
            np.mean(
                [np.asarray(result[1]) for result in member_results], axis=0
            ).astype(np.float32)
        )
    if not feature_batches:
        raise ValueError("MIC split must contain sequences.")
    return np.concatenate(feature_batches), np.concatenate(prediction_batches)


def _metrics(rows: pd.DataFrame, prediction: np.ndarray) -> dict[str, float | int]:
    observed = rows["Log10MIC_uM"].to_numpy(dtype=np.float64)
    if len(observed) != len(prediction) or len(observed) < 5:
        raise ValueError("MIC observations and predictions must align.")
    active = observed <= MIC_THRESHOLD_LOG10_UM
    if np.unique(active).size != 2:
        raise ValueError("MIC metric subset must contain both threshold classes.")
    top_count = max(1, int(round(0.2 * len(observed))))
    top = np.argsort(prediction, kind="stable")[:top_count]
    return {
        "n": int(len(observed)),
        "auc_mic_le_10": float(roc_auc_score(active, -prediction)),
        "top_20_percent_pass_rate": float(np.mean(active[top])),
        "spearman": float(spearmanr(observed, prediction).statistic),
    }


def _length_metrics(rows: pd.DataFrame, prediction: np.ndarray) -> dict[str, float | int]:
    mask = rows["Sequence"].astype(str).str.len().between(15, 30).to_numpy()
    return _metrics(rows.loc[mask].reset_index(drop=True), prediction[mask])


def _build_head(feature_count: int) -> keras.Model:
    """Correct standardized MIC by at most 0.5 using frozen model features."""

    inputs = keras.Input(shape=(feature_count + 1,), dtype="float32")
    hidden = keras.layers.Dense(16, activation="gelu")(inputs)
    correction = keras.layers.Dense(
        1,
        activation="tanh",
        kernel_initializer="zeros",
        bias_initializer="zeros",
    )(hidden)
    predictions = inputs[:, -1:] + 0.5 * correction
    return keras.Model(inputs, predictions, name="species_mic_residual_head")


def _head_inputs(
    features: np.ndarray,
    baseline: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    normalized = (features - mean) / scale
    return np.column_stack((normalized, baseline)).astype(np.float32)


def _train_head(
    train: tuple[pd.DataFrame, np.ndarray, np.ndarray],
    validation: tuple[pd.DataFrame, np.ndarray, np.ndarray],
    *,
    threshold_standardized: float,
    seed: int,
) -> tuple[keras.Model, dict[str, object], np.ndarray, np.ndarray]:
    train_rows, train_features, train_baseline = train
    validation_rows, validation_features, validation_baseline = validation
    mean = train_features.mean(axis=0)
    scale = np.maximum(train_features.std(axis=0), 1e-3)
    train_inputs = _head_inputs(train_features, train_baseline, mean, scale)
    validation_inputs = _head_inputs(validation_features, validation_baseline, mean, scale)
    targets = train_rows["StandardizedTarget"].to_numpy(dtype=np.float32)
    tf.keras.utils.set_random_seed(seed)
    head = _build_head(train_features.shape[1])
    optimizer = keras.optimizers.Adam(learning_rate=0.001)

    baseline_length = _length_metrics(validation_rows, validation_baseline)
    baseline_all = _metrics(validation_rows, validation_baseline)
    best_weights = head.get_weights()
    best_epoch = 0
    best_auc = float(baseline_length["auc_mic_le_10"])
    best_top = float(baseline_length["top_20_percent_pass_rate"])
    best_rho = float(baseline_length["spearman"])
    rng = np.random.default_rng(seed)

    for epoch in range(1, MAX_EPOCHS + 1):
        for batch in np.array_split(
            rng.permutation(len(train_inputs)),
            max(1, int(np.ceil(len(train_inputs) / 64))),
        ):
            inputs = tf.convert_to_tensor(train_inputs[batch])
            observed = tf.convert_to_tensor(targets[batch])
            with tf.GradientTape() as tape:
                prediction = tf.reshape(head(inputs, training=True), [-1])
                huber = tf.reduce_mean(keras.losses.huber(observed, prediction))
                labels = tf.cast(observed <= threshold_standardized, tf.float32)
                logits = (threshold_standardized - prediction) / 0.25
                threshold_loss = tf.reduce_mean(
                    tf.nn.sigmoid_cross_entropy_with_logits(
                        labels=labels, logits=logits
                    )
                )
                loss = huber + 0.3 * threshold_loss
            gradients = tape.gradient(loss, head.trainable_variables)
            optimizer.apply_gradients(zip(gradients, head.trainable_variables))
        if epoch % 5:
            continue
        current = np.asarray(head(validation_inputs, training=False)).reshape(-1)
        length = _length_metrics(validation_rows, current)
        auc = float(length["auc_mic_le_10"])
        top = float(length["top_20_percent_pass_rate"])
        rho = float(length["spearman"])
        if auc >= best_auc + 0.005 and top >= best_top and rho >= best_rho - 0.02:
            best_weights = head.get_weights()
            best_auc, best_top, best_rho = auc, top, rho
            best_epoch = epoch

    head.set_weights(best_weights)
    chosen = np.asarray(head(validation_inputs, training=False)).reshape(-1)
    record: dict[str, object] = {
        "selected_epoch": best_epoch,
        "validation_baseline_all": baseline_all,
        "validation_pilot_all": _metrics(validation_rows, chosen),
        "validation_baseline_length_15_30": baseline_length,
        "validation_pilot_length_15_30": _length_metrics(validation_rows, chosen),
    }
    return head, record, mean, scale


def run_pilot(properties_dir: Path, output_dir: Path) -> dict[str, object]:
    """Test SA/PA-only corrections on experimental MIC splits."""

    report_path = output_dir / "report.json"
    if report_path.exists():
        raise FileExistsError(f"Pilot report already exists: {report_path}")
    metadata_path = properties_dir / "mic_metadata.json"
    manifest_path = properties_dir / "mic_split_manifest.csv"
    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    species = tuple(metadata["species_order"])
    if not set(TARGET_SPECIES) <= set(species) or "Escherichia coli" not in species:
        raise ValueError("MIC model metadata lacks required species.")
    rows = pd.read_csv(manifest_path)
    required = {"Sequence", "Species", "Split", "Log10MIC_uM", "StandardizedTarget"}
    if not required <= set(rows):
        raise ValueError(f"MIC split manifest lacks: {sorted(required - set(rows))}")
    split_sequences = {
        split: set(rows.loc[rows["Split"].eq(split), "Sequence"])
        for split in ("train", "validation", "test")
    }
    global_split_overlap = {
        "train_validation": len(
            split_sequences["train"] & split_sequences["validation"]
        ),
        "train_test": len(split_sequences["train"] & split_sequences["test"]),
        "validation_test": len(
            split_sequences["validation"] & split_sequences["test"]
        ),
    }
    model_paths = [
        properties_dir / f"mic_model_seed_{seed}.keras" for seed in MEMBER_SEEDS
    ]
    models = [keras.models.load_model(path, compile=False) for path in model_paths]
    for model in models:
        model.trainable = False
    records: dict[str, object] = {}
    selected: dict[str, tuple[keras.Model, np.ndarray, np.ndarray]] = {}
    for name in TARGET_SPECIES:
        split_data = {}
        for split in ("train", "validation", "test"):
            frame = rows.loc[
                rows["Species"].eq(name) & rows["Split"].eq(split)
            ].reset_index(drop=True)
            if frame.empty:
                raise ValueError(f"No {name} MIC rows in {split} split.")
            features, baseline = _extract(
                models,
                frame,
                species_index=species.index(name),
                max_length=int(metadata["max_length"]),
            )
            split_data[split] = (frame, features, baseline)
        index = species.index(name)
        normalization = metadata["normalization"]
        threshold_z = (
            MIC_THRESHOLD_LOG10_UM - normalization["mean_by_species"][index]
        ) / normalization["std_by_species"][index]
        head, record, mean, scale = _train_head(
            split_data["train"],
            split_data["validation"],
            threshold_standardized=float(threshold_z),
            seed=2029 + index,
        )
        test_rows, test_features, test_baseline = split_data["test"]
        test_inputs = _head_inputs(test_features, test_baseline, mean, scale)
        test_pilot = np.asarray(head(test_inputs, training=False)).reshape(-1)
        record["test_baseline_all"] = _metrics(test_rows, test_baseline)
        record["test_pilot_all"] = _metrics(test_rows, test_pilot)
        record["test_baseline_length_15_30"] = _length_metrics(
            test_rows, test_baseline
        )
        record["test_pilot_length_15_30"] = _length_metrics(
            test_rows, test_pilot
        )
        records[name] = record
        selected[name] = (head, mean, scale)

    passes = all(
        records[name]["test_pilot_length_15_30"]["auc_mic_le_10"]
        >= records[name]["test_baseline_length_15_30"]["auc_mic_le_10"] + 0.01
        and records[name]["test_pilot_length_15_30"]["top_20_percent_pass_rate"]
        >= records[name]["test_baseline_length_15_30"]["top_20_percent_pass_rate"]
        and records[name]["test_pilot_all"]["auc_mic_le_10"]
        >= records[name]["test_baseline_all"]["auc_mic_le_10"]
        for name in TARGET_SPECIES
    )
    report: dict[str, object] = {
        "source": str(properties_dir.resolve()),
        "model_sha256": {str(path): _sha256(path) for path in model_paths},
        "manifest_sha256": _sha256(manifest_path),
        "metadata_sha256": _sha256(metadata_path),
        "global_cross_species_sequence_overlap": global_split_overlap,
        "split_limitation": (
            "Sequences are isolated within each species, but not globally "
            "across species; this is not a globally sequence-isolated test."
        ),
        "training_labels": "experimental esAMPMIC dataset; no esAMPMIC predictor outputs",
        "correction_limit_standardized_log_mic": 0.5,
        "ec_and_hc50_models_modified": False,
        "species": records,
        "passes_experimental_test_gate": passes,
        "external_generated_pool_test": "not run; requires experimental gate and a new untouched cohort",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    if passes:
        for name, (head, mean, scale) in selected.items():
            key = "sa" if name == "Staphylococcus aureus" else "pa"
            head.save(output_dir / f"{key}_head.keras")
            np.savez(output_dir / f"{key}_normalization.npz", mean=mean, scale=scale)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--properties-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    report = run_pilot(args.properties_dir, args.output_dir)
    print(json.dumps({"passes_experimental_test_gate": report["passes_experimental_test_gate"]}))


if __name__ == "__main__":
    main()
