"""Evaluate frozen ProtT5 embeddings as MIC regressors on a locked split."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
PILOT_INPUT = ROOT / "outputs/mic_main_predictor_pilot/grouped_split"
OUTPUT = ROOT / "outputs/mic_prott5_pilot_01"
ESAMPMIC = ROOT / "data/property_predictor/labels_esampmic/mic.csv"
QMAP = ROOT / "data/property_predictor/labels/mic.csv"
MODEL = ROOT / "external/esampmic/prot_t5_xl_half_uniref50_enc"
LOGGER = logging.getLogger("mic_prott5_pilot")
SPECIES = (
    "Escherichia coli",
    "Staphylococcus aureus",
    "Pseudomonas aeruginosa",
)


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    split_path = PILOT_INPUT / "mic_grouped_split.csv"
    split_report_path = PILOT_INPUT / "split_report.json"
    split_report = json.loads(split_report_path.read_text(encoding="utf-8"))
    if digest(ESAMPMIC) != split_report["source_sha256"]["esampmic"]:
        raise ValueError("Experimental MIC data changed since the split was locked")
    if digest(QMAP) != split_report["source_sha256"]["qmap"]:
        raise ValueError("QMAP MIC data changed since the split was locked")
    split = pd.read_csv(split_path)
    if split.Role.isna().any():
        raise ValueError("Locked split has missing roles")
    role_counts = split.groupby("Sequence").Role.nunique()
    if role_counts.gt(1).any():
        raise ValueError("A sequence occurs in multiple roles in the locked split")
    split = split.drop_duplicates("Sequence")

    experimental = pd.read_csv(ESAMPMIC)
    qmap = pd.read_csv(QMAP)
    experimental = experimental.merge(
        split[["Sequence", "Role"]], on="Sequence", how="inner", validate="many_to_one"
    )
    allowed_qmap = pd.read_csv(PILOT_INPUT / "qmap_training_allowed.csv")
    expected_qmap_hash = split_report["output_sha256"]["qmap_training_allowed.csv"]
    if digest(PILOT_INPUT / "qmap_training_allowed.csv") != expected_qmap_hash:
        raise ValueError("QMAP train-only data changed since the split was locked")
    qmap_roles = allowed_qmap[["Sequence"]].drop_duplicates().merge(
        split[["Sequence", "Role"]], on="Sequence", how="inner", validate="one_to_one"
    )
    if qmap_roles.Role.ne("train").any():
        raise ValueError("QMAP training data overlap a held-out experimental split")
    experimental_train = experimental.loc[
        experimental.Role.eq("train"), ["Sequence", "Species", "MIC_uM"]
    ]
    train = pd.concat(
        [experimental_train, allowed_qmap[["Sequence", "Species", "MIC_uM"]]],
        ignore_index=True,
    ).drop_duplicates(["Sequence", "Species"], keep="first")
    train = train.loc[
        train.Species.isin(SPECIES)
        & train.Sequence.str.len().between(1, 40)
        & train.MIC_uM.gt(0)
    ].copy()
    validation = experimental.loc[
        experimental.Role.eq("validation")
        & experimental.Sequence.str.len().between(15, 30)
    ].copy()
    test = experimental.loc[
        experimental.Role.eq("test") & experimental.Sequence.str.len().between(15, 30)
    ].copy()
    if validation.empty or test.empty:
        raise ValueError("Locked validation or test split is empty")
    return train, validation, test, split_report


def extract_embeddings(sequences: list[str], batch_size: int) -> np.ndarray:
    """Mean-pool ProtT5 residue states; use only the locally pinned model."""
    try:
        import torch
        from transformers import T5EncoderModel, T5Tokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Run this pilot in the mic_hc50 environment with transformers and torch."
        ) from exc

    if not (MODEL / "config.json").is_file() or not (MODEL / "pytorch_model.bin").is_file():
        raise FileNotFoundError(f"Local ProtT5 model files are incomplete: {MODEL}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = T5Tokenizer.from_pretrained(str(MODEL), do_lower_case=False, local_files_only=True)
    model = T5EncoderModel.from_pretrained(str(MODEL), local_files_only=True).to(device)
    model.eval()
    batches: list[np.ndarray] = []
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size]
        text = [" ".join(sequence) for sequence in batch]
        encoded = tokenizer(
            text, add_special_tokens=True, padding=True, return_tensors="pt"
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        residue_mask = attention_mask.bool() & input_ids.ne(tokenizer.eos_token_id)
        with torch.inference_mode():
            hidden = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            weights = residue_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        batches.append(pooled.float().cpu().numpy())
        if (start // batch_size + 1) % 100 == 0:
            LOGGER.info("Embedded %d / %d sequences", min(start + batch_size, len(sequences)), len(sequences))
    return np.concatenate(batches, axis=0)


def metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    correlation = float(spearmanr(observed, predicted).statistic)
    top_count = max(1, math.ceil(len(observed) * 0.2))
    top_indices = np.argsort(predicted, kind="stable")[:top_count]
    return {
        "n": int(len(observed)),
        "spearman": correlation,
        "top20_pass_rate": float(np.mean(observed[top_indices] <= 1.0)),
        "mae_log10_um": float(np.mean(np.abs(observed - predicted))),
    }


def candidate_models() -> list[tuple[str, Ridge]]:
    """Use a small regularization sweep suitable for the available labels."""
    return [
        (f"ridge_alpha_{alpha:g}", Ridge(alpha=alpha))
        for alpha in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite pilot output: {args.output}")
    if not MODEL.is_dir():
        raise FileNotFoundError(f"ProtT5 directory does not exist: {MODEL}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train, validation, test, split_report = load_inputs()
    all_sequences = sorted(
        set(train.Sequence) | set(validation.Sequence) | set(test.Sequence)
    )
    LOGGER.info(
        "Training rows=%d, validation rows=%d, test rows=%d, unique sequences=%d",
        len(train), len(validation), len(test), len(all_sequences),
    )
    features = extract_embeddings(all_sequences, args.batch_size)
    if not np.isfinite(features).all():
        raise ValueError("ProtT5 produced non-finite embeddings")
    feature_by_sequence = {sequence: index for index, sequence in enumerate(all_sequences)}

    def feature_matrix(rows: pd.DataFrame) -> np.ndarray:
        indices = rows.Sequence.map(feature_by_sequence)
        if indices.isna().any():
            raise ValueError("A sequence is missing its ProtT5 embedding")
        return features[indices.to_numpy(dtype=int)]

    x_train_all = feature_matrix(train)
    x_validation_all = feature_matrix(validation)
    x_test_all = feature_matrix(test)
    train["log10MIC_uM"] = np.log10(train.MIC_uM.astype(float))
    validation["log10MIC_uM"] = np.log10(validation.MIC_uM.astype(float))
    test["log10MIC_uM"] = np.log10(test.MIC_uM.astype(float))

    baseline_path = PILOT_INPUT / "validation_comparison.json"
    baseline_report = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline_report["locked_split_sha256"] != digest(PILOT_INPUT / "mic_grouped_split.csv"):
        raise ValueError("Existing baseline metrics use a different MIC split")
    baseline = baseline_report["validation"]["baseline"]
    baseline_test = baseline_report.get("group_heldout_test", {}).get("baseline")

    validation_results: dict[str, Any] = {}
    test_results: dict[str, Any] = {}
    fitted_models: dict[str, Any] = {}
    for species in SPECIES:
        LOGGER.info("Fitting MIC model for %s", species)
        train_mask = train.Species.eq(species).to_numpy()
        validation_mask = validation.Species.eq(species).to_numpy()
        test_mask = test.Species.eq(species).to_numpy()
        x_train = x_train_all[train_mask]
        y_train = train.loc[train_mask, "log10MIC_uM"].to_numpy(float)
        x_validation = x_validation_all[validation_mask]
        y_validation = validation.loc[validation_mask, "log10MIC_uM"].to_numpy(float)
        if len(y_train) < 30 or len(y_validation) < 20:
            raise ValueError(f"Insufficient rows for {species}: train={len(y_train)} validation={len(y_validation)}")
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_validation = scaler.transform(x_validation)
        best: tuple[tuple[float, float, float], str, Any, np.ndarray] | None = None
        tried: list[dict[str, Any]] = []
        for name, estimator in candidate_models():
            estimator.fit(x_train, y_train)
            predicted = estimator.predict(x_validation)
            measured = metrics(y_validation, predicted)
            tried.append({"model": name, **measured})
            key = (float(measured["spearman"]), float(measured["top20_pass_rate"]), -float(measured["mae_log10_um"]))
            if best is None or key > best[0]:
                best = (key, name, estimator, predicted)
        assert best is not None
        _, model_name, estimator, predicted_validation = best
        validation_metrics = metrics(y_validation, predicted_validation)
        validation_results[species] = {
            "selected_model": model_name,
            "selected": validation_metrics,
            "existing_predictor": baseline[species],
            "candidate_count": len(tried),
            "best_candidates": sorted(
                tried,
                key=lambda row: (row["spearman"], row["top20_pass_rate"], -row["mae_log10_um"]),
                reverse=True,
            )[:3],
        }
        fitted_models[species] = (scaler, estimator)
        LOGGER.info("Selected %s for %s", model_name, species)

    improvement_pass = all(
        validation_results[name]["selected"]["spearman"]
        >= validation_results[name]["existing_predictor"]["spearman"] + 0.02
        and validation_results[name]["selected"]["top20_pass_rate"]
        >= validation_results[name]["existing_predictor"]["top20_pass_rate"]
        for name in ("Staphylococcus aureus", "Pseudomonas aeruginosa")
    )
    ec_preserved = all(
        validation_results["Escherichia coli"]["selected"][metric_name]
        >= validation_results["Escherichia coli"]["existing_predictor"][metric_name] - 0.02
        for metric_name in ("spearman", "top20_pass_rate")
    )
    gate_passed = improvement_pass and ec_preserved
    if gate_passed:
        if baseline_test is None:
            raise ValueError("Validation gate passed, but locked baseline test metrics are unavailable")
        for species in SPECIES:
            scaler, estimator = fitted_models[species]
            species_mask = test.Species.eq(species).to_numpy()
            predicted = estimator.predict(scaler.transform(x_test_all[species_mask]))
            y_test = test.loc[species_mask, "log10MIC_uM"].to_numpy(float)
            test_results[species] = {
                "selected": metrics(y_test, predicted),
                "existing_predictor": baseline_test[species],
            }

    args.output.mkdir(parents=True)
    np.savez_compressed(
        args.output / "prot_t5_embeddings.npz",
        sequences=np.asarray(all_sequences, dtype=str),
        embeddings=features.astype(np.float32),
    )
    result = {
        "purpose": "frozen ProtT5 embedding MIC pilot; no production model or generator changed",
        "model_path": str(MODEL),
        "model_sha256": digest(MODEL / "pytorch_model.bin"),
        "split_sha256": digest(PILOT_INPUT / "mic_grouped_split.csv"),
        "experimental_labels_sha256": digest(ESAMPMIC),
        "qmap_labels_sha256": digest(QMAP),
        "embedding_method": "mean pool ProtT5 residue states, excluding padding and EOS",
        "training_sources": ["experimental MIC train split", "QMAP training rows permitted by global similarity split"],
        "evaluation_length": "15-30 aa",
        "validation": validation_results,
        "validation_gate": {
            "sa_pa_each_spearman_gain_min": 0.02,
            "sa_pa_each_top20_pass_rate_no_decrease": True,
            "ec_spearman_max_drop": 0.02,
            "ec_top20_pass_rate_max_drop": 0.02,
            "passed": gate_passed,
        },
        "locked_test": test_results if gate_passed else "not opened because validation gate failed",
        "baseline_test_metrics_available": baseline_test is not None,
        "python_model_versions": {},
    }
    for package in ("torch", "transformers", "sklearn"):
        module = __import__(package)
        result["python_model_versions"][package] = module.__version__
    (args.output / "report.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    LOGGER.info("Pilot completed; validation gate passed=%s; report=%s", gate_passed, args.output / "report.json")


if __name__ == "__main__":
    main()
