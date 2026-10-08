"""Prepare a leakage-resistant MIC-only pilot without changing production data."""

from __future__ import annotations

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import pandas as pd
import numpy as np

import tensorflow as tf
from tensorflow import keras

from .predictors.property_model import (
    build_mic_audit_model,
    build_mic_model,
    load_mic_rows,
    regression_metrics,
    similarity_group_split,
)
from .reproducibility import configure_visible_gpus, set_global_determinism
from .train_properties import (
    _bootstrap_similarity_groups,
    _mic_physicochemical_statistics,
    _prepare_mic_splits,
    _predict_standardized,
    _training_arguments,
    train_regressor,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE_CONFIG = ROOT / "stch_amp/configs/property_model.json"
ESAMPMIC_MIC = ROOT / "data/property_predictor/labels_esampmic/mic.csv"
QMAP_MIC = ROOT / "data/property_predictor/labels/mic.csv"
DEFAULT_OUTPUT = ROOT / "outputs/mic_main_predictor_pilot/grouped_split"
BASELINE_ROOT = ROOT / "outputs/mic_main_predictor_pilot/baseline"
FOCUSED_ROOT = ROOT / "outputs/mic_main_predictor_pilot/focused"
CNN_ROOT = ROOT / "outputs/mic_main_predictor_pilot/cnn"
NO_QMAP_ROOT = ROOT / "outputs/mic_main_predictor_pilot/no_qmap"


def _digest(path: Path) -> str:
    result = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def prepare(output: Path) -> None:
    """Group esAMPMIC and QMAP sequences together before assigning MIC roles."""
    if output.exists():
        raise FileExistsError(f"Pilot output already exists: {output}")
    experimental = pd.read_csv(ESAMPMIC_MIC)
    qmap = pd.read_csv(QMAP_MIC)
    for name, frame in (("esAMPMIC", experimental), ("QMAP", qmap)):
        if not {"Sequence", "Species", "MIC_uM"}.issubset(frame.columns):
            raise ValueError(f"{name} MIC labels are missing required columns")
        if frame["Sequence"].isna().any() or frame["Sequence"].eq("").any():
            raise ValueError(f"{name} MIC labels contain empty sequences")
    if experimental.duplicated(["Sequence", "Species"]).any():
        raise ValueError("esAMPMIC has duplicate sequence/species labels")
    sequences = sorted(set(experimental.Sequence) | set(qmap.Sequence))
    union = pd.DataFrame({"Sequence": sequences})
    groups = similarity_group_split(
        union,
        fractions={"train": 0.70, "validation": 0.15, "test": 0.15},
        seed=29,
        kmer_size=3,
        jaccard_threshold=0.5,
    )
    roles = pd.concat(groups.values(), ignore_index=True)
    if len(roles) != len(sequences) or not roles.Sequence.is_unique:
        raise RuntimeError("Global similarity split lost or duplicated sequences")
    manifest = experimental[["Sequence", "Species"]].merge(
        roles[["Sequence", "Split", "SimilarityGroup"]],
        on="Sequence", validate="many_to_one",
    ).rename(columns={"Split": "Role"})
    permitted_qmap = qmap.merge(
        roles[["Sequence", "Split"]], on="Sequence", validate="many_to_one",
    )
    permitted_qmap = permitted_qmap.loc[
        permitted_qmap.Split.eq("train")
    ].drop(columns="Split")
    if manifest.isna().any().any() or permitted_qmap.empty:
        raise RuntimeError("Pilot split has missing roles or no QMAP pretraining rows")
    # The manifest omits MIC labels; join the truth only for split diagnostics.
    labeled = manifest.merge(
        experimental[["Sequence", "Species", "MIC_uM"]],
        on=["Sequence", "Species"], validate="one_to_one",
    )
    counts = {}
    for role, frame in labeled.groupby("Role"):
        by_species = {}
        for species, part in frame.groupby("Species"):
            focused = part.loc[part.Sequence.str.len().between(15, 30)]
            pass_count = int((focused.MIC_uM <= 10).sum())
            by_species[str(species)] = {
                "rows": len(part), "length_15_30": len(focused),
                "length_15_30_mic_pass": pass_count,
            }
            if len(focused) < 30 or pass_count < 5 or len(focused) - pass_count < 5:
                raise ValueError(
                    f"Insufficient 15-30 aa positive/negative labels: {role}, {species}"
                )
        counts[str(role)] = by_species
    source_config = json.loads(SOURCE_CONFIG.read_text(encoding="utf-8"))
    manifest_path = output / "mic_grouped_split.csv"
    qmap_path = output / "qmap_training_allowed.csv"
    source_config["project_root"] = str(ROOT)
    source_config["data"]["split_manifest"] = str(manifest_path)
    source_config["model"]["mic_pretraining"] = {
        "mic_csv": str(qmap_path),
        "split_manifest": str(ROOT / "data/property_predictor/splits/qmap_split_0.csv"),
    }
    source_config["model"]["mic_initial_model_paths"] = {
        str(seed): str(
            BASELINE_ROOT / f"training/properties/qmap_pretraining/mic_model_seed_{seed}.keras"
        )
        for seed in (29, 47, 71)
    }
    output.mkdir(parents=True)
    manifest.to_csv(manifest_path, index=False)
    permitted_qmap.to_csv(qmap_path, index=False)
    config_path = output / "property_model_grouped_baseline.json"
    config_path.write_text(
        json.dumps(source_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report = {
        "purpose": "MIC pilot only; production config and datasets unchanged",
        "split": "global across esAMPMIC and QMAP; 3-mer Jaccard >= 0.5 components",
        "fractions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "counts": counts,
        "unique_sequences": len(sequences),
        "permitted_qmap_rows": len(permitted_qmap),
        "source_sha256": {
            "esampmic": _digest(ESAMPMIC_MIC),
            "qmap": _digest(QMAP_MIC),
            "config": _digest(SOURCE_CONFIG),
        },
        "output_sha256": {
            path.name: _digest(path)
            for path in (manifest_path, qmap_path, config_path)
        },
    }
    (output / "split_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"counts": counts, "permitted_qmap_rows": len(permitted_qmap)}, indent=2))


def write_focused_config(output: Path) -> None:
    """Reuse the locked split and baseline QMAP weights for a focused MIC arm."""
    report = json.loads((output / "split_report.json").read_text(encoding="utf-8"))
    for name, expected in report["output_sha256"].items():
        if _digest(output / name) != expected:
            raise ValueError(f"Pilot split artifact changed: {name}")
    baseline = output / "property_model_grouped_baseline.json"
    config = json.loads(baseline.read_text(encoding="utf-8"))
    config["model"]["mic_pretraining"] = None
    config["model"]["mic_initial_model_paths"] = {
        str(seed): str(
            BASELINE_ROOT / f"training/properties/qmap_pretraining/mic_model_seed_{seed}.keras"
        )
        for seed in (29, 47, 71)
    }
    config["training"].update({
        "verbose": 0,
        "mic_focus_species": ["Staphylococcus aureus", "Pseudomonas aeruginosa"],
        "mic_focus_min_length": 15,
        "mic_focus_max_length": 30,
        "mic_focus_repeat_count": 1,
        "checkpoint_metric": "focused_spearman",
    })
    destination = output / "property_model_grouped_focused.json"
    if destination.exists():
        raise FileExistsError(f"Focused config already exists: {destination}")
    destination.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved focused MIC pilot config: {destination}")


def _metrics_for_split(
    model: keras.Model,
    rows: pd.DataFrame,
    *,
    species: tuple[str, ...],
    means: np.ndarray,
    scales: np.ndarray,
    max_length: int,
    batch_size: int,
) -> dict[str, dict[str, float | int]]:
    """Evaluate 15-30 aa experimental MIC ranking independently per strain."""
    focused = rows.loc[rows.Sequence.str.len().between(15, 30)].reset_index(drop=True)
    species_to_index = {name: index for index, name in enumerate(species)}
    standardized = _predict_standardized(
        model, focused, max_length=max_length,
        batch_size=batch_size, species_to_index=species_to_index,
    )
    results = {}
    for name in species:
        mask = focused.Species.to_numpy() == name
        part = focused.loc[mask]
        observed = part.Log10MIC_uM.to_numpy(float)
        prediction = standardized[mask] * scales[species_to_index[name]]
        prediction += means[species_to_index[name]]
        correlation = regression_metrics(observed, prediction)["spearman_r"]
        if correlation is None or len(part) < 20:
            raise ValueError(f"Insufficient MIC ranking observations for {name}")
        top_count = math.ceil(len(part) * 0.2)
        top_indices = np.argsort(prediction, kind="stable")[:top_count]
        results[name] = {
            "n": len(part),
            "spearman": float(correlation),
            "top20_pass_rate": float(np.mean(observed[top_indices] <= 1.0)),
            "all_pass_rate": float(np.mean(observed <= 1.0)),
        }
    return results


def evaluate(output: Path) -> None:
    """Use the locked group validation first; open test only if gates pass."""
    destination = output / "validation_comparison.json"
    if destination.exists():
        raise FileExistsError(f"Pilot evaluation already exists: {destination}")
    report = json.loads((output / "split_report.json").read_text(encoding="utf-8"))
    for name, expected in report["output_sha256"].items():
        if _digest(output / name) != expected:
            raise ValueError(f"Pilot split artifact changed: {name}")
    baseline_config = json.loads(
        (output / "property_model_grouped_baseline.json").read_text(encoding="utf-8")
    )
    focused_config = json.loads(
        (output / "property_model_grouped_focused.json").read_text(encoding="utf-8")
    )
    if focused_config["data"]["split_manifest"] != baseline_config["data"]["split_manifest"]:
        raise ValueError("Pilot models must use the same locked MIC split")
    species = tuple(baseline_config["data"]["species"])
    max_length = int(baseline_config["model"]["max_length"])
    rows = load_mic_rows(ESAMPMIC_MIC, species, max_length=max_length)
    splits = _prepare_mic_splits(
        rows,
        species=species,
        benchmark_manifest=pd.read_csv(output / "mic_grouped_split.csv"),
        split_config=baseline_config["split"]["mic"],
    )
    means, scales = splits["train"].attrs["normalization"]
    batch_size = int(baseline_config["training"]["batch_size"])
    model_paths = {
        "baseline": BASELINE_ROOT / "training/properties/mic_model_seed_29.keras",
        "focused": FOCUSED_ROOT / "training/properties/mic_model_seed_29.keras",
    }
    if not all(path.is_file() for path in model_paths.values()):
        raise FileNotFoundError("Both MIC pilot models must finish training first")
    models = {
        name: keras.models.load_model(path, compile=False)
        for name, path in model_paths.items()
    }
    validation = {
        name: _metrics_for_split(
            model, splits["validation"], species=species,
            means=means, scales=scales, max_length=max_length,
            batch_size=batch_size,
        )
        for name, model in models.items()
    }
    target_species = ("Staphylococcus aureus", "Pseudomonas aeruginosa")
    target_improvement = all(
        validation["focused"][name]["spearman"]
        >= validation["baseline"][name]["spearman"] + 0.02
        and validation["focused"][name]["top20_pass_rate"]
        >= validation["baseline"][name]["top20_pass_rate"]
        for name in target_species
    )
    ec = "Escherichia coli"
    ec_preserved = (
        validation["focused"][ec]["spearman"]
        >= validation["baseline"][ec]["spearman"] - 0.02
        and validation["focused"][ec]["top20_pass_rate"]
        >= validation["baseline"][ec]["top20_pass_rate"] - 0.02
    )
    passed = target_improvement and ec_preserved
    result = {
        "purpose": "single-seed MIC pilot; no generator or HC50 model changed",
        "locked_split_sha256": _digest(output / "mic_grouped_split.csv"),
        "model_sha256": {name: _digest(path) for name, path in model_paths.items()},
        "validation": validation,
        "validation_gate": {
            "sa_pa_each_spearman_gain_min": 0.02,
            "sa_pa_each_top20_pass_rate_no_decrease": True,
            "ec_spearman_max_drop": 0.02,
            "ec_top20_pass_rate_max_drop": 0.02,
            "passed": passed,
        },
        "external_predictor_values_used": False,
    }
    if passed:
        result["group_heldout_test"] = {
            name: _metrics_for_split(
                model, splits["test"], species=species,
                means=means, scales=scales, max_length=max_length,
                batch_size=batch_size,
            )
            for name, model in models.items()
        }
    destination.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


def _locked_mic_data(output: Path) -> tuple[dict, tuple[str, ...], dict[str, pd.DataFrame]]:
    """Rebuild the experimental-label splits after checking locked inputs."""
    report = json.loads((output / "split_report.json").read_text(encoding="utf-8"))
    for name, expected in report["output_sha256"].items():
        if _digest(output / name) != expected:
            raise ValueError(f"Pilot split artifact changed: {name}")
    if _digest(ESAMPMIC_MIC) != report["source_sha256"]["esampmic"]:
        raise ValueError("Experimental MIC labels changed after split locking")
    config = json.loads(
        (output / "property_model_grouped_baseline.json").read_text(encoding="utf-8")
    )
    species = tuple(config["data"]["species"])
    rows = load_mic_rows(ESAMPMIC_MIC, species, max_length=int(config["model"]["max_length"]))
    splits = _prepare_mic_splits(
        rows,
        species=species,
        benchmark_manifest=pd.read_csv(output / "mic_grouped_split.csv"),
        split_config=config["split"]["mic"],
    )
    return config, species, splits


def train_cnn(output: Path) -> None:
    """Train the retained CNN on experimental MIC training labels only."""
    model_path = CNN_ROOT / "mic_cnn_seed_29.keras"
    if model_path.exists():
        raise FileExistsError(f"CNN pilot already trained: {model_path}")
    config, species, splits = _locked_mic_data(output)
    configure_visible_gpus(tf)
    set_global_determinism(29, tf)
    model = build_mic_audit_model(
        max_length=int(config["model"]["max_length"]),
        species_count=len(species),
    )
    train_rows = splits["train"]
    if config["training"].get("bootstrap_similarity_groups", False):
        train_rows = _bootstrap_similarity_groups(
            train_rows, seed=29, required_column="Species",
        )
    arguments = _training_arguments(config["training"])
    arguments.update(seed=29, verbose=0, checkpoint_metric="val_loss")
    history = train_regressor(
        model,
        train_rows,
        splits["validation"],
        max_length=int(config["model"]["max_length"]),
        species_to_index={name: index for index, name in enumerate(species)},
        **arguments,
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    pd.DataFrame(history).to_csv(CNN_ROOT / "training_history.csv", index=False)
    metadata = {
        "purpose": "independent CNN MIC pilot; no generator or feedback modification",
        "training_labels": "esAMPMIC experimental MIC train split only",
        "external_predictor_values_used": False,
        "seed": 29,
        "species": species,
        "locked_split_sha256": _digest(output / "mic_grouped_split.csv"),
        "model_sha256": _digest(model_path),
        "epochs_completed": len(history),
        "best_validation_loss": min(float(row["val_loss"]) for row in history),
    }
    (CNN_ROOT / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


def _mic_predictions(
    model: keras.Model,
    rows: pd.DataFrame,
    *,
    species: tuple[str, ...],
    means: np.ndarray,
    scales: np.ndarray,
    max_length: int,
    batch_size: int,
) -> np.ndarray:
    species_to_index = {name: index for index, name in enumerate(species)}
    standardized = _predict_standardized(
        model, rows, max_length=max_length,
        batch_size=batch_size, species_to_index=species_to_index,
    )
    indices = rows.Species.map(species_to_index).to_numpy(int)
    return standardized * scales[indices] + means[indices]


def _ranking_metrics(
    rows: pd.DataFrame,
    predictions: np.ndarray,
    species: tuple[str, ...],
) -> dict[str, dict[str, float | int]]:
    results = {}
    for name in species:
        mask = rows.Species.to_numpy() == name
        observed = rows.loc[mask, "Log10MIC_uM"].to_numpy(float)
        prediction = predictions[mask]
        top_count = math.ceil(len(observed) * 0.2)
        top_indices = np.argsort(prediction, kind="stable")[:top_count]
        correlation = regression_metrics(observed, prediction)["spearman_r"]
        if correlation is None or len(observed) < 20:
            raise ValueError(f"Insufficient MIC observations for {name}")
        results[name] = {
            "n": len(observed),
            "spearman": float(correlation),
            "top20_pass_rate": float(np.mean(observed[top_indices] <= 1.0)),
            "all_pass_rate": float(np.mean(observed <= 1.0)),
        }
    return results


def evaluate_cnn(output: Path) -> None:
    """Compare a fixed 1:1 CNN/main ensemble using validation before test."""
    destination = output / "cnn_validation_comparison.json"
    if destination.exists():
        raise FileExistsError(f"CNN pilot already evaluated: {destination}")
    config, species, splits = _locked_mic_data(output)
    paths = {
        "main": BASELINE_ROOT / "training/properties/mic_model_seed_29.keras",
        "cnn": CNN_ROOT / "mic_cnn_seed_29.keras",
    }
    if not all(path.is_file() for path in paths.values()):
        raise FileNotFoundError("Both locked main and CNN pilot weights are required")
    metadata = json.loads((CNN_ROOT / "training_metadata.json").read_text(encoding="utf-8"))
    if metadata["model_sha256"] != _digest(paths["cnn"]):
        raise ValueError("CNN pilot weights changed after training")
    models = {name: keras.models.load_model(path, compile=False) for name, path in paths.items()}
    means, scales = splits["train"].attrs["normalization"]

    def score(split: str) -> dict[str, dict[str, dict[str, float | int]]]:
        rows = splits[split]
        rows = rows.loc[rows.Sequence.str.len().between(15, 30)].reset_index(drop=True)
        predictions = {
            name: _mic_predictions(
                model, rows, species=species, means=means, scales=scales,
                max_length=int(config["model"]["max_length"]),
                batch_size=int(config["training"]["batch_size"]),
            )
            for name, model in models.items()
        }
        predictions["equal_average"] = (predictions["main"] + predictions["cnn"]) / 2.0
        return {
            name: _ranking_metrics(rows, values, species)
            for name, values in predictions.items()
        }

    validation = score("validation")
    target_species = ("Staphylococcus aureus", "Pseudomonas aeruginosa")
    targets_improved = all(
        validation["equal_average"][name]["spearman"]
        >= validation["main"][name]["spearman"]
        and validation["equal_average"][name]["top20_pass_rate"]
        >= validation["main"][name]["top20_pass_rate"] + 0.03
        for name in target_species
    )
    ec = "Escherichia coli"
    ec_preserved = (
        validation["equal_average"][ec]["spearman"]
        >= validation["main"][ec]["spearman"] - 0.02
        and validation["equal_average"][ec]["top20_pass_rate"]
        >= validation["main"][ec]["top20_pass_rate"] - 0.02
    )
    passed = targets_improved and ec_preserved
    result = {
        "purpose": "CNN complementarity pilot; no feedback or generator changes",
        "locked_split_sha256": _digest(output / "mic_grouped_split.csv"),
        "model_sha256": {name: _digest(path) for name, path in paths.items()},
        "validation": validation,
        "validation_gate": {
            "sa_pa_each_spearman_no_decrease": True,
            "sa_pa_each_top20_pass_rate_gain_min": 0.03,
            "ec_spearman_max_drop": 0.02,
            "ec_top20_pass_rate_max_drop": 0.02,
            "passed": passed,
        },
        "external_predictor_values_used": False,
    }
    if passed:
        result["group_heldout_test"] = score("test")
    destination.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


def train_no_qmap(output: Path) -> None:
    """Train the baseline MIC Transformer from random weights, without QMAP."""
    model_path = NO_QMAP_ROOT / "mic_model_seed_29.keras"
    if model_path.exists():
        raise FileExistsError(f"No-QMAP pilot already trained: {model_path}")
    config, species, splits = _locked_mic_data(output)
    max_length = int(config["model"]["max_length"])
    configure_visible_gpus(tf)
    set_global_determinism(29, tf)
    statistics = _mic_physicochemical_statistics(
        splits["train"], max_length=max_length,
    )
    model = build_mic_model(
        max_length=max_length,
        species_count=len(species),
        pretrained_encoder=None,
        physicochemical_mean=statistics["mean"],
        physicochemical_variance=statistics["variance"],
        **config["model"]["mic"],
    )
    train_rows = splits["train"]
    if config["training"].get("bootstrap_similarity_groups", False):
        train_rows = _bootstrap_similarity_groups(
            train_rows, seed=29, required_column="Species",
        )
    arguments = _training_arguments(config["training"])
    arguments.update(seed=29, verbose=0)
    history = train_regressor(
        model, train_rows, splits["validation"],
        max_length=max_length,
        species_to_index={name: index for index, name in enumerate(species)},
        **arguments,
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    pd.DataFrame(history).to_csv(
        NO_QMAP_ROOT / "training_history.csv", index=False,
    )
    metadata = {
        "purpose": "single-seed QMAP-pretraining ablation; production unchanged",
        "training_labels": "esAMPMIC experimental MIC train split only",
        "qmap_role": "included in global split construction, not training or initialization",
        "external_predictor_values_used": False,
        "seed": 29,
        "species": species,
        "locked_split_sha256": _digest(output / "mic_grouped_split.csv"),
        "model_sha256": _digest(model_path),
        "epochs_completed": len(history),
        "best_validation_loss": min(float(row["val_loss"]) for row in history),
    }
    (NO_QMAP_ROOT / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


def evaluate_no_qmap(output: Path) -> None:
    """Compare matched Transformers on validation; open test only if gated."""
    destination = output / "no_qmap_validation_comparison.json"
    if destination.exists():
        raise FileExistsError(f"No-QMAP pilot already evaluated: {destination}")
    config, species, splits = _locked_mic_data(output)
    paths = {
        "qmap_pretrained": BASELINE_ROOT / "training/properties/mic_model_seed_29.keras",
        "no_qmap": NO_QMAP_ROOT / "mic_model_seed_29.keras",
    }
    if not all(path.is_file() for path in paths.values()):
        raise FileNotFoundError("Both matched Transformer models are required")
    metadata = json.loads(
        (NO_QMAP_ROOT / "training_metadata.json").read_text(encoding="utf-8")
    )
    if metadata["model_sha256"] != _digest(paths["no_qmap"]):
        raise ValueError("No-QMAP pilot weights changed after training")
    models = {
        name: keras.models.load_model(path, compile=False)
        for name, path in paths.items()
    }
    means, scales = splits["train"].attrs["normalization"]

    def score(split: str) -> dict[str, dict[str, float | int]]:
        return {
            name: _metrics_for_split(
                model, splits[split], species=species,
                means=means, scales=scales,
                max_length=int(config["model"]["max_length"]),
                batch_size=int(config["training"]["batch_size"]),
            )
            for name, model in models.items()
        }

    validation = score("validation")
    targets = ("Staphylococcus aureus", "Pseudomonas aeruginosa")
    target_improvement = all(
        validation["no_qmap"][name]["spearman"]
        >= validation["qmap_pretrained"][name]["spearman"] + 0.02
        and validation["no_qmap"][name]["top20_pass_rate"]
        >= validation["qmap_pretrained"][name]["top20_pass_rate"]
        for name in targets
    )
    ec = "Escherichia coli"
    ec_preserved = (
        validation["no_qmap"][ec]["spearman"]
        >= validation["qmap_pretrained"][ec]["spearman"] - 0.02
        and validation["no_qmap"][ec]["top20_pass_rate"]
        >= validation["qmap_pretrained"][ec]["top20_pass_rate"] - 0.02
    )
    passed = target_improvement and ec_preserved
    result = {
        "purpose": "single-variable QMAP initialization ablation; no generator change",
        "locked_split_sha256": _digest(output / "mic_grouped_split.csv"),
        "model_sha256": {name: _digest(path) for name, path in paths.items()},
        "validation": validation,
        "validation_gate": {
            "sa_pa_each_spearman_gain_min": 0.02,
            "sa_pa_each_top20_pass_rate_no_decrease": True,
            "ec_spearman_max_drop": 0.02,
            "ec_top20_pass_rate_max_drop": 0.02,
            "passed": passed,
        },
        "external_predictor_values_used": False,
    }
    if passed:
        result["group_heldout_test"] = score("test")
    destination.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--focused-config-only", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--train-cnn", action="store_true")
    parser.add_argument("--evaluate-cnn", action="store_true")
    parser.add_argument("--train-no-qmap", action="store_true")
    parser.add_argument("--evaluate-no-qmap", action="store_true")
    args = parser.parse_args()
    phases = (
        args.focused_config_only, args.evaluate, args.train_cnn,
        args.evaluate_cnn, args.train_no_qmap, args.evaluate_no_qmap,
    )
    if sum(phases) > 1:
        parser.error("Choose only one pilot phase")
    if args.evaluate_no_qmap:
        evaluate_no_qmap(args.output.resolve())
    elif args.train_no_qmap:
        train_no_qmap(args.output.resolve())
    elif args.evaluate_cnn:
        evaluate_cnn(args.output.resolve())
    elif args.train_cnn:
        train_cnn(args.output.resolve())
    elif args.evaluate:
        evaluate(args.output.resolve())
    elif args.focused_config_only:
        write_focused_config(args.output.resolve())
    else:
        prepare(args.output.resolve())


if __name__ == "__main__":
    main()
