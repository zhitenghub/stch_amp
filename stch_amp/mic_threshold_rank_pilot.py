"""Test species-only MIC threshold ranking without changing production models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from tensorflow import keras

from .predictors.property_model import one_hot_inputs
from .train_properties import _predict_standardized


TARGET_SPECIES = ("Staphylococcus aureus", "Pseudomonas aeruginosa")
MEMBER_SEEDS = (29, 47, 71)
CHECKPOINT_STEPS = (0, 25, 50, 100, 200)
THRESHOLD_LOG10_UM = 1.0


def _predict_member(
    model: keras.Model,
    rows: pd.DataFrame,
    species_to_index: dict[str, int],
    max_length: int,
) -> np.ndarray:
    return _predict_standardized(
        model,
        rows,
        max_length=max_length,
        batch_size=256,
        species_to_index=species_to_index,
    )


def _metrics(rows: pd.DataFrame, prediction: np.ndarray) -> dict[str, float | int]:
    observed = rows["Log10MIC_uM"].to_numpy(dtype=np.float64)
    if len(observed) != len(prediction) or len(observed) < 5:
        raise ValueError("MIC metric rows and predictions must align and be nonempty.")
    active = observed <= THRESHOLD_LOG10_UM
    count = max(1, int(round(0.2 * len(observed))))
    top = np.argsort(prediction, kind="stable")[:count]
    lengths = rows["Sequence"].astype(str).str.len().to_numpy()
    length_mask = (lengths >= 15) & (lengths <= 30)
    return {
        "n": int(len(observed)),
        "auc_mic_le_10": float(roc_auc_score(active, -prediction)),
        "spearman": float(spearmanr(observed, prediction).statistic),
        "top_20_percent_pass_rate": float(np.mean(active[top])),
        "length_15_30_n": int(np.count_nonzero(length_mask)),
        "length_15_30_auc": float(
            roc_auc_score(active[length_mask], -prediction[length_mask])
        ),
    }


def _train_species_embedding(
    model: keras.Model,
    train_rows: pd.DataFrame,
    validation_rows: pd.DataFrame,
    *,
    species_index: int,
    species_to_index: dict[str, int],
    max_length: int,
    seed: int,
) -> dict[str, float | int]:
    """Update one embedding row using experimental threshold-crossing pairs."""

    frame = train_rows.reset_index(drop=True)
    active = np.flatnonzero(frame["Log10MIC_uM"].to_numpy() <= THRESHOLD_LOG10_UM)
    inactive = np.flatnonzero(frame["Log10MIC_uM"].to_numpy() > THRESHOLD_LOG10_UM)
    if not len(active) or not len(inactive):
        raise ValueError("Both MIC threshold classes are required for training.")
    probabilities, lengths = one_hot_inputs(
        frame["Sequence"].astype(str).tolist(), max_length
    )
    probabilities = tf.convert_to_tensor(probabilities, dtype=tf.float32)
    lengths = tf.convert_to_tensor(lengths, dtype=tf.int32)
    targets = tf.convert_to_tensor(
        frame["StandardizedTarget"].to_numpy(dtype=np.float32)
    )
    embedding = model.get_layer("mic_species_embedding").embeddings
    original = tf.identity(embedding)
    species_count = len(species_to_index)
    row_mask = tf.one_hot(species_index, species_count, dtype=tf.float32)[:, None]
    optimizer = keras.optimizers.SGD(learning_rate=0.02)
    rng = np.random.default_rng(seed + species_index)
    validation_baseline = _metrics(
        validation_rows,
        _predict_member(model, validation_rows, species_to_index, max_length),
    )
    best_auc = float(validation_baseline["auc_mic_le_10"])
    best_top = float(validation_baseline["top_20_percent_pass_rate"])
    best_row = tf.identity(embedding[species_index])
    best_step = 0

    for step in range(1, max(CHECKPOINT_STEPS) + 1):
        positive = rng.choice(active, size=32, replace=True)
        negative = rng.choice(inactive, size=32, replace=True)
        selected = np.concatenate((positive, negative))
        batch_species = tf.fill([len(selected)], species_index)
        with tf.GradientTape() as tape:
            predicted = tf.reshape(
                model(
                    [
                        tf.gather(probabilities, selected),
                        tf.gather(lengths, selected),
                        batch_species,
                    ],
                    training=False,
                ),
                [-1],
            )
            paired_loss = tf.reduce_mean(
                tf.nn.softplus(predicted[:32] - predicted[32:] + 0.2)
            )
            regression = tf.reduce_mean(
                keras.losses.huber(tf.gather(targets, selected), predicted)
            )
            displacement = tf.reduce_sum(
                tf.square(embedding[species_index] - original[species_index])
            )
            loss = paired_loss + 0.2 * regression + 0.02 * displacement
        gradient = tape.gradient(loss, embedding)
        if gradient is None:
            raise RuntimeError("MIC species embedding received no gradient.")
        optimizer.apply_gradients(
            [(tf.convert_to_tensor(gradient) * row_mask, embedding)]
        )
        if step not in CHECKPOINT_STEPS:
            continue
        current = _metrics(
            validation_rows,
            _predict_member(model, validation_rows, species_to_index, max_length),
        )
        auc = float(current["auc_mic_le_10"])
        top = float(current["top_20_percent_pass_rate"])
        if auc > best_auc + 0.005 and top >= best_top:
            best_auc = auc
            best_top = top
            best_row = tf.identity(embedding[species_index])
            best_step = step

    selected_embedding = tf.tensor_scatter_nd_update(
        original, [[species_index]], [best_row]
    )
    embedding.assign(selected_embedding)
    if not np.array_equal(embedding.numpy()[0], original.numpy()[0]):
        raise RuntimeError("EC embedding changed during SA/PA fine-tuning.")
    return {
        "selected_step": best_step,
        "baseline_validation_auc": float(validation_baseline["auc_mic_le_10"]),
        "selected_validation_auc": best_auc,
        "baseline_validation_top20": float(
            validation_baseline["top_20_percent_pass_rate"]
        ),
        "selected_validation_top20": best_top,
    }


def run_pilot(properties_dir: Path, output_dir: Path) -> dict[str, object]:
    """Evaluate threshold ranking on held-out MIC data; do not replace models."""

    with (properties_dir / "mic_metadata.json").open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    species = tuple(metadata["species_order"])
    species_to_index = {name: index for index, name in enumerate(species)}
    if species[0] != "Escherichia coli" or not set(TARGET_SPECIES) <= set(species):
        raise ValueError("Unexpected MIC species order; EC protection must be reviewed.")
    max_length = int(metadata["max_length"])
    rows = pd.read_csv(properties_dir / "mic_split_manifest.csv")
    required = {"Sequence", "Species", "Split", "Log10MIC_uM", "StandardizedTarget"}
    if not required <= set(rows.columns):
        raise ValueError(f"MIC split manifest lacks columns: {sorted(required - set(rows))}")
    splits = {
        name: rows.loc[rows["Split"].eq(name)].reset_index(drop=True)
        for name in ("train", "validation", "test")
    }
    if any(frame.empty for frame in splits.values()):
        raise ValueError("MIC train, validation and test splits must be nonempty.")
    models = [
        keras.models.load_model(
            properties_dir / f"mic_model_seed_{seed}.keras", compile=False
        )
        for seed in MEMBER_SEEDS
    ]
    baseline = {
        name: np.mean(
            [_predict_member(model, frame, species_to_index, max_length) for model in models],
            axis=0,
        )
        for name, frame in splits.items() if name != "train"
    }
    selection: dict[str, dict[str, float | int]] = {}
    for member_seed, model in zip(MEMBER_SEEDS, models):
        for name in TARGET_SPECIES:
            train = splits["train"].loc[
                splits["train"]["Species"].eq(name)
            ].reset_index(drop=True)
            validation = splits["validation"].loc[
                splits["validation"]["Species"].eq(name)
            ].reset_index(drop=True)
            selection[f"{member_seed}:{name}"] = _train_species_embedding(
                model,
                train,
                validation,
                species_index=species_to_index[name],
                species_to_index=species_to_index,
                max_length=max_length,
                seed=member_seed,
            )
    updated = {
        name: np.mean(
            [_predict_member(model, frame, species_to_index, max_length) for model in models],
            axis=0,
        )
        for name, frame in splits.items() if name != "train"
    }
    metrics: dict[str, dict[str, dict[str, dict[str, float | int]]]] = {}
    for split in ("validation", "test"):
        metrics[split] = {}
        for name in species:
            mask = splits[split]["Species"].eq(name).to_numpy()
            subset = splits[split].loc[mask].reset_index(drop=True)
            metrics[split][name] = {
                "baseline": _metrics(subset, baseline[split][mask]),
                "pilot": _metrics(subset, updated[split][mask]),
            }
    ec_same = all(
        np.array_equal(
            baseline[split][splits[split]["Species"].eq("Escherichia coli")],
            updated[split][splits[split]["Species"].eq("Escherichia coli")],
        )
        for split in ("validation", "test")
    )
    passes = ec_same and all(
        metrics["test"][name]["pilot"]["auc_mic_le_10"]
        >= metrics["test"][name]["baseline"]["auc_mic_le_10"] + 0.005
        and metrics["test"][name]["pilot"]["top_20_percent_pass_rate"]
        >= metrics["test"][name]["baseline"]["top_20_percent_pass_rate"]
        for name in TARGET_SPECIES
    )
    report: dict[str, object] = {
        "source": str(properties_dir.resolve()),
        "member_seeds": list(MEMBER_SEEDS),
        "threshold_mic_um": 10.0,
        "checkpoint_steps": list(CHECKPOINT_STEPS),
        "selection": selection,
        "metrics": metrics,
        "ec_predictions_identical": ec_same,
        "passes_test_gate": passes,
        "production_models_changed": False,
        "note": "Experimental MIC labels only; esAMPMIC model outputs are not training targets."
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.json"
    if report_path.exists():
        raise FileExistsError(f"Pilot report already exists: {report_path}")
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    if passes:
        for seed, model in zip(MEMBER_SEEDS, models):
            model.save(output_dir / f"mic_model_seed_{seed}.keras")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--properties-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = run_pilot(args.properties_dir, args.output_dir)
    print(json.dumps({"passes_test_gate": report["passes_test_gate"]}))


if __name__ == "__main__":
    main()
