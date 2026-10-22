"""Predict external MIC/HC50 for experiment cycles, harvest, or the final cohort."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Mapping

import numpy as np
import pandas as pd

from stch_amp.config_io import (
    file_digest as _file_digest,
    load_config,
    read_json as _read_json,
    resolve_path,
    write_json as _write_json,
)

ROOT = Path(__file__).resolve().parents[1]
ACTIVITY_CONFIG = ROOT / "stch_amp/configs/measured_activity.json"
DEFAULT_BASELINE_SUMMARY = ROOT / "outputs/experiment_05/analysis/figure_04_10000/comparison_summary.csv"
SCORE_COLUMNS = ("mic_sa_um", "mic_ec_um", "mic_pa_um", "hc50_um")

def _run(command: list[str], *, cwd: Path, env: Mapping[str, str] | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=dict(env) if env else None, check=True)

def _joint_pass(frame: pd.DataFrame) -> np.ndarray:
    return (
        (frame["mic_sa_um"] <= 10.0)
        & (frame["mic_ec_um"] <= 10.0)
        & (frame["mic_pa_um"] <= 10.0)
        & (frame["hc50_um"] >= 100.0)
    ).to_numpy()

def _external_command(arguments: list[str], *, environment: str = "mic_hc50") -> None:
    conda = os.environ.get("CONDA_EXE", "<redacted-local-path>")
    variables = os.environ.copy()
    variables.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        variables.setdefault(name, "2")
    _run([conda, "run", "--no-capture-output", "-n", environment, "python", *arguments], cwd=ROOT, env=variables)

def _external_assets(context: Mapping[str, Any], *, persist: bool = True) -> dict[str, Any]:
    preparation = context["config"]["external_evaluation"]
    base, root = context["base"], context["root"]
    model_dir = resolve_path(base, preparation["esampmic_model_dir"])
    paths = [model_dir / name for name in ("T5_Three_CNN_40.h5", "T5_Three_Bi_40.h5", "T5_Three_MB_40.h5")]
    paths += [resolve_path(base, preparation[key]) for key in
              ("prott5_weights_path", "prott5_tokenizer_path", "hemopi2_model_path")]
    paths += [model_dir.parent / "data" / f"{strain}_X_test_40.csv" for strain in ("SA", "EC", "PA")]
    paths += [ROOT / "analysis/compare/results/mic_hc50/analysis/esampmic.py",
              ROOT / "analysis/compare/results/mic_hc50/analysis/hemopi2.py",
              ROOT / "external/hemopi2/upstream/hemopi2_regression.py",
              ROOT / "external/hemopi2/upstream/Model/composition_calculate_hemopi2_2.py"]
    records = {str(p): _file_digest(p) for p in paths}
    fingerprint = sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    result = {"fingerprint": fingerprint, "assets": records}
    if not persist:
        return result
    path = root / "external_assets.json"
    if path.exists() and _read_json(path) != result:
        raise ValueError("External model assets changed. Resume is refused; use a new experiment directory.")
    _write_json(path, result)
    return result

def _external_hc_batches(context: Mapping[str, Any], sequences: list[str], batch_size: int) -> None:
    """Produce independent retained HC50 batches, bounding CPU concurrency."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    root, preparation = context["root"], context["config"]["external_evaluation"]
    chunks = [sequences[i:i + batch_size] for i in range(0, len(sequences), batch_size)]
    def run_batch(selected: list[str]) -> Path:
        key = sha256(("hc50\n" + "\n".join(selected)).encode()).hexdigest()[:20]
        job = root / "external_queries" / key
        job.mkdir(parents=True, exist_ok=True)
        input_path, output_path = job / "input.csv", job / "hc50.csv"
        if not output_path.exists():
            pd.DataFrame({"sequence": selected}).to_csv(input_path, index=False)
            _external_command(["-m", "analysis.compare.results.mic_hc50.analysis.hemopi2",
                              "--input", str(input_path), "--output", str(output_path), "--root",
                              str(resolve_path(context["base"], preparation["hemopi2_model_path"]).parents[1]),
                              "--work-dir", str(job / "hemopi2_work")])
        return output_path
    workers = min(int(preparation.get("query_workers", 8)), os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_batch, selected) for selected in chunks]
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            print(f"HC50 retained batches ready: {i}/{len(chunks)}", flush=True)

def _external_query(
    context: Mapping[str, Any], sequences: list[str], *, kind: str, purpose: str,
) -> pd.DataFrame:
    """Query unique valid sequences in resumable, retained subprocess batches."""
    root, config = context["root"], context["config"]
    canonical = set("ACDEFGHIKLMNPQRSTVWY")
    sequences = sorted(set(sequences))
    if any(not 3 <= len(s) <= 40 or not set(s).issubset(canonical) for s in sequences):
        raise ValueError("External query contains an invalid sequence; no truncation or replacement is allowed.")
    columns = list(SCORE_COLUMNS[:3]) if kind == "mic" else ["hc50_um"]
    cache_path = root / f"external_{kind}_cache.csv"
    cache = pd.read_csv(cache_path) if cache_path.exists() else pd.DataFrame(columns=["sequence", *columns])
    for column in columns:
        cache[column] = pd.to_numeric(cache[column], errors="raise").astype(float)
    cached_sequences = set(cache["sequence"])
    missing = [s for s in sequences if s not in cached_sequences]
    ledger_path = root / "query_ledger.json"
    ledger = _read_json(ledger_path) if ledger_path.exists() else {"queries": []}
    _write_json(ledger_path, ledger)
    batch_size = int(config["external_evaluation"]["query_batch_size"]) * (4 if kind == "mic" else 1)
    preparation = config["external_evaluation"]
    if kind == "hc50" and missing:
        _external_hc_batches(context, missing, batch_size)
    for start in range(0, len(missing), batch_size):
        selected = missing[start:start + batch_size]
        key = sha256((kind + "\n" + "\n".join(selected)).encode()).hexdigest()[:20]
        job = root / "external_queries" / key
        job.mkdir(parents=True, exist_ok=True)
        input_path, output_path = job / "input.csv", job / f"{kind}.csv"
        pd.DataFrame({"sequence": selected}).to_csv(input_path, index=False)
        if not output_path.exists():
            if kind == "mic":
                embed_path = job / "embeddings.npy"
                if not embed_path.exists():
                    _external_command(["-m", "analysis.compare.results.mic_hc50.analysis.esampmic", "embed",
                                      "--input", str(input_path), "--output", str(embed_path), "--model-dir",
                                      str(resolve_path(context["base"], preparation["prott5_weights_path"]).parent),
                                      "--batch-size", "64", "--device", "auto"])
                _external_command(["-m", "analysis.compare.results.mic_hc50.analysis.esampmic", "predict",
                                  "--input", str(input_path), "--output", str(output_path), "--embeddings", str(embed_path),
                                  "--esampmic-root", str(resolve_path(context["base"], preparation["esampmic_model_dir"]).parent),
                                  "--batch-size", "64"])
            elif kind == "hc50":
                _external_command(["-m", "analysis.compare.results.mic_hc50.analysis.hemopi2",
                                  "--input", str(input_path), "--output", str(output_path), "--root",
                                  str(resolve_path(context["base"], preparation["hemopi2_model_path"]).parents[1]),
                                  "--work-dir", str(job / "hemopi2_work")])
            else:
                raise ValueError("External model kind must be mic or hc50.")
        values = pd.read_csv(output_path)
        if values["sequence"].tolist() != selected or not set(columns).issubset(values):
            raise ValueError(f"Misaligned external model output: {output_path}")
        scores = values[columns].to_numpy(dtype=float)
        if not np.isfinite(scores).all() or np.any(scores <= 0):
            raise ValueError(f"Nonpositive/nonfinite external model output: {output_path}")
        cache = pd.concat([cache, values[["sequence", *columns]]], ignore_index=True).drop_duplicates("sequence")
        cache[columns] = cache[columns].astype(float)
        temporary = cache_path.with_suffix(".pending.csv")
        cache.to_csv(temporary, index=False)
        temporary.replace(cache_path)
        if not any(item["output"] == str(output_path) for item in ledger["queries"]):
            ledger["queries"].append({"kind": kind, "purpose": purpose, "n": len(selected), "output": str(output_path), "sha256": _file_digest(output_path)})
        _write_json(ledger_path, ledger)
        print(f"External {kind} {purpose}: {min(start + batch_size, len(missing))}/{len(missing)}", flush=True)
    return pd.DataFrame({"sequence": sequences}).merge(cache, on="sequence", validate="one_to_one")

def _external_score_rows(context: Mapping[str, Any], rows: pd.DataFrame, purpose: str) -> pd.DataFrame:
    """Cache unique external inferences, then backfill every sample_id including duplicates."""
    if rows["sample_id"].duplicated().any():
        raise ValueError("Audit sample_id must be unique.")
    valid = rows["sequence"].map(lambda s: isinstance(s, str) and 3 <= len(s) <= 40 and set(s).issubset(set("ACDEFGHIKLMNPQRSTVWY")))
    sequences = rows.loc[valid, "sequence"].tolist()
    if sequences:
        mic = _external_query(context, sequences, kind="mic", purpose=purpose)
        hc = _external_query(context, sequences, kind="hc50", purpose=purpose)
        lookup = mic.merge(hc, on="sequence", validate="one_to_one")
    else:
        lookup = pd.DataFrame(columns=["sequence", *SCORE_COLUMNS])
    if lookup["sequence"].duplicated().any():
        raise ValueError("External predictions must contain one row per unique sequence.")
    # Index only the scores; retain identity values, order and dtypes verbatim.
    values = lookup.set_index("sequence")[list(SCORE_COLUMNS)].reindex(rows["sequence"])
    result = rows.copy()
    for column in SCORE_COLUMNS:
        result[column] = pd.to_numeric(values[column], errors="raise").to_numpy(dtype=float)
    result["scoreable"] = valid.to_numpy()
    result["scored"] = result[list(SCORE_COLUMNS)].notna().all(axis=1)
    return result

def _copy_verified_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if _file_digest(destination) != _file_digest(source):
            raise ValueError(f"Refusing to overwrite a different experiment artifact: {destination}")
        return
    shutil.copy2(source, destination)

def _score_cohorts(context: Mapping[str, Any], rows: pd.DataFrame) -> pd.DataFrame:
    """Use unique query IDs across arms, then restore the unchanged pairing IDs."""
    queries = rows.copy()
    queries["paired_sample_id"] = queries["sample_id"]
    queries["sample_id"] = queries["arm"].astype(str) + ":" + queries["sample_id"].astype(str)
    result = _external_score_rows(context, queries, "iteration_diagnostic")
    result["sample_id"] = result.pop("paired_sample_id")
    return result


def _check_external(context: Mapping[str, Any]) -> dict[str, Any]:
    """Verify frozen evaluators and any explicitly enabled historical comparison."""
    config, base = context["config"], context["base"]
    preparation = config["external_evaluation"]
    assets = _external_assets(context, persist=False)
    if preparation.get("historical_comparison", True):
        for path in (DEFAULT_BASELINE_SUMMARY,
                     ROOT / "outputs/experiment_05/analysis/figure_04_10000/scoring/experiment_05/predictions.csv"):
            if not path.is_file():
                raise FileNotFoundError(f"Unified external comparison reference missing: {path}")
        if _read_json(resolve_path(base, preparation["reference_assets"]))["fingerprint"] != assets["fingerprint"]:
            raise ValueError("External models differ from the saved unified comparison.")
        for value in preparation["reference_caches"].values():
            if not resolve_path(base, value).is_file():
                raise FileNotFoundError("External score cache missing: " + value)
    executable = Path(os.environ.get("CONDA_EXE", "<redacted-local-path>")).resolve()
    if not (executable.parent.parent / "envs/mic_hc50/bin/python").is_file():
        raise FileNotFoundError("External scoring requires the existing mic_hc50 conda environment.")
    return assets


def _record_acceptance(source_dir: Path, output: Path, result: Mapping[str, Any]) -> bool:
    """Record final acceptance while preserving the iteration-best checkpoint."""
    if output != (source_dir / "analysis/measured_activity/full_10000").resolve():
        return False
    selected = _read_json(source_dir / "training/measured_activity/after_fine_tuning.json")
    generation_signature = _read_json(output / "input_signature.json")
    for kind in ("encoder", "decoder"):
        path = Path(selected[kind])
        digest = _file_digest(path)
        if selected[f"{kind}_sha256"] != digest or generation_signature["inputs"].get(str(path)) != digest:
            raise ValueError("Evaluated cohort does not use the predeclared terminal checkpoint.")
    passed = result["passed"]
    promoted = passed is True
    acceptance = {"status": "complete", "passed": passed, "promoted": promoted,
                  "report": str(output / "report.json"), "candidate_checkpoint": selected,
                  "interpretation": result["interpretation"]}
    _write_json(source_dir / "analysis/measured_activity/acceptance.json", acceptance)
    if promoted:
        _write_json(source_dir / "generation/measured_activity_checkpoint.json",
                    {**selected, "acceptance": str(output / "report.json")})
    return promoted


def _read_final_cohort(root: Path, model_fingerprint: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read the sealed cohort and verify its proposals and frozen checkpoint."""
    cohort_path = root / "final_10000.csv"
    if not cohort_path.is_file():
        cohort_path = root / "cohorts.csv"
    if not cohort_path.is_file():
        raise ValueError("Generate the full cohort with stch_amp.gen_iter before evaluating.")
    record = _read_json(root / "generation.json")
    for artifact, digest in record.get("proposal_artifacts", {}).items():
        if _file_digest(Path(artifact)) != digest:
            raise ValueError("Proposal audit artifact changed.")
    if _file_digest(cohort_path) != record["cohort_sha256"]:
        raise ValueError("Full cohort changed after generation.")
    rows = pd.read_csv(cohort_path, keep_default_na=False)
    compact = "sample_id" not in rows and {"sequence", "length", "F1", "F2", "mean_stch_score"}.issubset(rows)
    required = {"sample_id", "sequence", "scored_sequence"}
    if len(rows) != 10000 or (not compact and (
            not required.issubset(rows) or rows.sample_id.duplicated().any()
            or not rows.sequence.equals(rows.scored_sequence))):
        raise ValueError("Incomplete or mismatched full output cohort.")
    generated = _read_json(root / "input_signature.json")
    if compact:
        if record.get("input_sha256") != _file_digest(root / "input_signature.json"):
            raise ValueError("Final generation input signature changed.")
        fasta = cohort_path.with_suffix(".fasta")
        if _file_digest(fasta) != record.get("fasta_sha256"):
            raise ValueError("Final FASTA changed after generation.")
        for kind, path in record.get("model_paths", {}).items():
            if _file_digest(Path(path)) != record["model_sha256"][kind]:
                raise ValueError("Final best checkpoint changed.")
    if generated.get("external_models", model_fingerprint) != model_fingerprint:
        raise ValueError("External model version differs from the generation reference.")
    for artifact, digest in generated["inputs"].items():
        if Path(artifact).suffix == ".keras" and _file_digest(Path(artifact)) != digest:
            raise ValueError("Frozen generation checkpoint changed.")
        if compact and Path(artifact).name == "best_checkpoint.json" and _file_digest(Path(artifact)) != digest:
            raise ValueError("Final best-checkpoint record changed.")
    return rows, record


def evaluate_full_batch(
    source_dir: Path, output: Path, stage: str = "all", *, activity_config: Path | None = None,
) -> dict[str, Any]:
    """Score every sealed final row, optionally applying historical comparisons.

    Repeated sequences keep their original sample IDs and contribute to all statistics.
    This entry never trains, decodes, resamples, filters or changes sequence order.
    """
    if stage not in {"check", "score", "report", "all"}:
        raise ValueError("Evaluation supports check/score/report/all only.")
    source_dir, root = source_dir.resolve(), output.resolve()
    activity_config = activity_config.resolve() if activity_config is not None else ACTIVITY_CONFIG
    config, base = load_config(activity_config)
    historical_comparison = config["external_evaluation"].get("historical_comparison", True)
    context = {"config": config, "base": base, "root": root, "source_dir": source_dir}
    assets = _check_external(context)
    if stage == "check":
        return {"status": "ready", "stage": stage, "external_model_fingerprint": assets["fingerprint"]}
    rows, record = _read_final_cohort(root, assets["fingerprint"])
    cohort_path = root / "cohorts.csv"
    inputs = [Path(__file__), activity_config, ROOT / "stch_amp/config_io.py", cohort_path,
              root / "generation.json", root / "input_signature.json"]
    if historical_comparison:
        inputs += [DEFAULT_BASELINE_SUMMARY,
                   ROOT / "outputs/experiment_05/analysis/figure_04_10000/scoring/experiment_05/predictions.csv"]
    signature = {"protocol": "stch_external_evaluation_v1", "external_models": assets["fingerprint"],
                 "historical_comparison": historical_comparison,
                 "inputs": {str(p): _file_digest(p) for p in inputs}}
    signature_path = root / "evaluation_signature.json"
    if signature_path.exists() and _read_json(signature_path) != signature:
        raise ValueError("Evaluation inputs changed; use a new output directory.")
    _write_json(signature_path, signature)
    _external_assets(context)
    if stage in {"score", "all"}:
        if historical_comparison:
            for name in ("external_mic_cache.csv", "external_hc50_cache.csv"):
                if not (root / name).exists():
                    _copy_verified_file(resolve_path(base, config["external_evaluation"]["reference_caches"][name]), root / name)
        predictions = _score_cohorts(context, rows)
        predictions.to_csv(root / "predictions.csv", index=False)
        _write_json(root / "scoring.json", {"predictions_sha256": _file_digest(root / "predictions.csv")})
    if stage in {"report", "all"}:
        prediction_path = root / "predictions.csv"
        if _file_digest(prediction_path) != _read_json(root / "scoring.json")["predictions_sha256"]:
            raise ValueError("Prediction artifact changed.")
        scored = pd.read_csv(prediction_path, keep_default_na=False)
        pd.testing.assert_frame_equal(scored[rows.columns], rows)
        scores = scored[list(SCORE_COLUMNS)].to_numpy(dtype=float)
        if not scored.scored.all() or not np.isfinite(scores).all() or (scores <= 0).any():
            raise ValueError("All 10000 outputs must have complete positive external scores.")
        medians = {c: float(scored[c].median()) for c in SCORE_COLUMNS}
        joint = float(_joint_pass(scored).mean())
        unique_fraction = float(rows.sequence.nunique()/10000)
        result = {"status": "complete", "n_scored": 10000, "vae_updates": 0,
            "median_um": medians, "gates": {}, "passed": None,
            "historical_comparison": historical_comparison, "unique_fraction": unique_fraction,
            "joint_pass_fraction": joint, "hc50_pass_fraction": float((scored.hc50_um >= 100).mean()),
            "charge_above_8_fraction": float(rows.charge_above_8.mean()),
            "generation": record, "interpretation": "本次实验的冻结外部预测统计；未进行历史比较，不判定历史性能验收"}
        summary = pd.DataFrame([{"method": "STCH-AMP_activity_ep6_charge_descriptive", "n_scored": 10000,
            **{f"median_{c}": medians[c] for c in SCORE_COLUMNS}, "n_joint_pass": int(_joint_pass(scored).sum()),
            "joint_pass_percent": joint*100}])
        if historical_comparison:
            baseline = pd.read_csv(DEFAULT_BASELINE_SUMMARY)
            old = baseline.loc[baseline.method.eq("OurMethod")].iloc[0]
            third = baseline.loc[~baseline.method.isin(["OurMethod", "Random", "HMAMP", "SoftPrompt-MCLAMP"])]
            best = {c: {"method": str(third.loc[third[f"median_{c}"].idxmin(), "method"]),
                        "median_um": float(third[f"median_{c}"].min())} for c in SCORE_COLUMNS[:3]}
            original = pd.read_csv(ROOT / "outputs/experiment_05/analysis/figure_04_10000/scoring/experiment_05/predictions.csv")
            original = original.loc[original.method.eq("OurMethod")]
            gates = {"unique_fraction_at_least_baseline": unique_fraction >= original.sequence.nunique()/len(original),
                     "all_mic_better_than_best_third_party": all(medians[c] < best[c]["median_um"] for c in best),
                     "hc50_median_at_least_100": medians["hc50_um"] >= 100.,
                     "joint_rate_at_least_baseline": joint >= float(old.joint_pass_percent)/100.}
            result.update(best_third_party_per_species=best, gates=gates, passed=all(gates.values()),
                          interpretation="外部预测下的开发比较；电荷上限仅记录，其他基础规则保留")
            summary = pd.concat([baseline, summary], ignore_index=True)
        summary.to_csv(root / "comparison_summary.csv", index=False)
        _write_json(root / "report.json", result)
        result["promoted"] = _record_acceptance(source_dir, root, result)
        result["report_path"] = str(root / "report.json")
        return result
    return {"status": "complete", "stage": stage, "vae_updates": 0}


def _prediction_sources(source_dir: Path, cycle: str) -> list[tuple[str, Path]]:
    """Resolve cycles, the pre-fine-tuning harvest, or the sealed final cohort."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {source_dir}")
    if cycle == "final":
        source = source_dir / "analysis/final_10000/final_10000.csv"
        if not source.is_file():
            source = source_dir / "analysis/measured_activity/full_10000/cohorts.csv"
        sources = [("final", source)]
    elif cycle == "harvest":
        sources = [("harvest", source_dir / "generation/final_harvest/final_harvest_candidates.csv")]
    else:
        requested = re.fullmatch(r"cycle_([0-9]+)", cycle)
        if cycle != "cycle" and requested is None:
            raise ValueError("--cycle must be cycle, cycle_N (N >= 0), harvest, or final.")
        folders: dict[int, Path] = {}
        for folder in (source_dir / "intermediate/cycles").glob("cycle_*"):
            match = re.fullmatch(r"cycle_([0-9]+)", folder.name)
            if not folder.is_dir() or match is None:
                continue
            number = int(match.group(1))
            if number in folders:
                raise ValueError(f"Duplicate cycle number {number}: {folders[number]}, {folder}")
            folders[number] = folder
        numbers = sorted(folders) if requested is None else [int(requested.group(1))]
        if not numbers:
            raise FileNotFoundError(f"No cycle directories found in {source_dir / 'intermediate/cycles'}")
        sources = []
        for number in numbers:
            if number not in folders:
                raise FileNotFoundError(f"Cycle {number} not found in {source_dir}")
            sources.append((f"cycle_{number}", folders[number] / "candidates_10000.csv"))
    for _, path in sources:
        if not path.is_file():
            raise FileNotFoundError(f"Prediction input not found: {path}")
    return sources


def _prediction_rows(source: Path, label: str, model_fingerprint: str) -> pd.DataFrame:
    """Keep row identities and sequences, excluding internal predictor columns."""
    if label == "final":
        _read_final_cohort(source.parent, model_fingerprint)
    original = pd.read_csv(source, keep_default_na=False, dtype={"sequence": str, "sample_id": str})
    if len(original) != 10000 or "sequence" not in original:
        raise ValueError(f"Expected exactly 10000 sequence rows: {source}")
    sequences = original["sequence"]
    canonical = set("ACDEFGHIKLMNPQRSTVWY")
    valid = sequences.map(lambda s: isinstance(s, str) and 3 <= len(s) <= 40 and set(s).issubset(canonical))
    if not valid.all():
        row_number = int(np.flatnonzero(~valid.to_numpy())[0]) + 1
        raise ValueError(f"Invalid sequence at data row {row_number}: {source}")
    row_numbers = np.arange(1, len(original) + 1)
    sample_ids = original["sample_id"] if "sample_id" in original else [f"{label}:row:{i}" for i in row_numbers]
    if label == "harvest":
        # Legacy harvest IDs can identify a reused latent center rather than a
        # unique draw, including within one batch. Score each original row.
        sample_ids = [f"harvest:row:{i}" for i in row_numbers]
    rows = pd.DataFrame({"sample_id": sample_ids, "row_number": row_numbers, "sequence": sequences})
    if label == "harvest" and "sample_id" in original:
        rows.insert(2, "source_sample_id", original["sample_id"])
    if rows["sample_id"].duplicated().any() or rows["sample_id"].eq("").any():
        raise ValueError(f"Sample IDs must be unique and nonempty: {source}")
    if label.startswith("cycle_"):
        rows.insert(2, "cycle", int(label.split("_")[1]))
    return rows


def _validate_predictions(predictions: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Require every original row, in order, to have four positive finite scores."""
    columns = [*rows.columns, *SCORE_COLUMNS]
    if list(predictions.columns) != columns or not predictions[rows.columns].equals(rows):
        raise ValueError("Prediction rows, sample IDs, or sequence order differ from the input.")
    scores = predictions[list(SCORE_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or (scores <= 0).any():
        raise ValueError("All 10000 rows require complete positive finite MIC/HC50 predictions.")


def _write_prediction_record(path: Path, record: Mapping[str, Any]) -> None:
    """Atomically retain resume records without deleting intermediate files."""
    temporary = path.with_suffix(".pending.json")
    _write_json(temporary, record)
    temporary.replace(path)


def evaluate_experiment(
    source_dir: Path, cycle: str, stage: str = "all", *,
    activity_config: Path | None = None, output_dir: Path | None = None,
) -> dict[str, Any]:
    """Predict selected 10000-row cohorts with shared, fingerprinted resume caches.

    ``check`` validates without writing; ``report`` validates completed predictions.
    ``score`` and ``all`` both save the requested MIC/HC50 CSVs and resume records.
    """
    if stage not in {"check", "score", "report", "all"}:
        raise ValueError("Evaluation supports check/score/report/all only.")
    source_dir = source_dir.resolve()
    sources = _prediction_sources(source_dir, cycle)
    root = output_dir.resolve() if output_dir is not None else source_dir / "analysis/mic_hc50"
    # Existing cycle/final protocols fingerprint the whole script. Give the new
    # harvest branch its own cache/protocol without rewriting those records.
    cache_root = root / ".harvest_cache" if cycle == "harvest" else root
    activity_config = activity_config.resolve() if activity_config is not None else ACTIVITY_CONFIG
    config, base = load_config(activity_config)
    context = {"config": config, "base": base, "root": cache_root, "source_dir": source_dir}
    assets = _check_external(context)
    protocol = {"protocol": "stch_mic_hc50_predictions_v1", "external_models": assets["fingerprint"],
                "inputs": {str(path): _file_digest(path) for path in
                           (Path(__file__), ROOT / "stch_amp/config_io.py", activity_config)}}
    protocol_path = cache_root / "prediction_protocol.json"
    if protocol_path.exists():
        if _read_json(protocol_path) != protocol:
            raise ValueError("Prediction code, configuration, or models changed; refusing to reuse existing results.")
    elif cache_root.exists() and any(cache_root.iterdir()):
        raise ValueError(f"Existing prediction directory has no protocol fingerprint: {cache_root}")
    # Validate every selected input before spending time on external inference.
    cohorts = [(label, source, _prediction_rows(source, label, assets["fingerprint"]))
               for label, source in sources]
    signatures = {}
    for label, source, _ in cohorts:
        paths = [source]
        if label == "final":
            paths += [source.parent / "generation.json", source.parent / "input_signature.json"]
        elif label == "harvest" and (source.parent / "final_harvest_summary.json").is_file():
            paths.append(source.parent / "final_harvest_summary.json")
        signatures[label] = {"protocol": protocol, "inputs": {str(p): _file_digest(p) for p in paths}}
        record_path = root / f"mic_hc50_{label}.json"
        if record_path.exists() and _read_json(record_path).get("signature") != signatures[label]:
            raise ValueError(f"Prediction input changed; refusing to overwrite {record_path}")
    if stage == "check":
        return {"status": "ready", "n_cohorts": len(cohorts), "n_rows": len(cohorts) * 10000,
                "output_dir": str(root), "external_model_fingerprint": assets["fingerprint"]}
    if stage != "report":
        root.mkdir(parents=True, exist_ok=True)
        _write_prediction_record(protocol_path, protocol)
        _external_assets(context)
    outputs = []
    for index, (label, source, rows) in enumerate(cohorts, 1):
        destination = root / f"mic_hc50_{label}.csv"
        record_path = destination.with_suffix(".json")
        record = _read_json(record_path) if record_path.exists() else {}
        if destination.exists() and record.get("status") == "complete":
            if _file_digest(destination) != record.get("predictions_sha256"):
                raise ValueError(f"Prediction artifact changed: {destination}")
            predictions = pd.read_csv(destination, keep_default_na=False,
                                      dtype={"sample_id": str, "source_sample_id": str, "sequence": str})
            _validate_predictions(predictions, rows)
            print(f"Reused {label}: 10000/10000 ({index}/{len(cohorts)})", flush=True)
        else:
            if stage == "report":
                raise FileNotFoundError(f"Complete predictions missing: {destination}; run --stage score first.")
            if destination.exists() and not record:
                raise ValueError(f"Prediction file has no input fingerprint: {destination}")
            print(f"Scoring {label}: {index}/{len(cohorts)}, 10000 rows", flush=True)
            _write_prediction_record(record_path, {"status": "pending", "signature": signatures[label]})
            predictions = _external_score_rows(context, rows, label)[[*rows.columns, *SCORE_COLUMNS]]
            _validate_predictions(predictions, rows)
            for path, digest in signatures[label]["inputs"].items():
                if _file_digest(Path(path)) != digest:
                    raise ValueError(f"Prediction input changed during inference: {path}")
            temporary = destination.with_suffix(".pending.csv")
            predictions.to_csv(temporary, index=False)
            temporary.replace(destination)
            _write_prediction_record(record_path, {"status": "complete", "signature": signatures[label],
                "n_scored": len(predictions), "predictions_sha256": _file_digest(destination)})
            print(f"Saved {destination}: 10000/10000", flush=True)
        outputs.append(str(destination))
    return {"status": "complete", "n_scored": len(cohorts) * 10000, "outputs": outputs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    experiment = parser.add_mutually_exclusive_group(required=True)
    experiment.add_argument("--experiment", help="Experiment name under outputs/, for example experiment_01.")
    experiment.add_argument("--experiment-dir", type=Path, help="Explicit experiment path (legacy interface).")
    parser.add_argument("--cycle", help="cycle: all cycles; cycle_N: one cycle; harvest: historical harvest; final: sealed final 10000 draws.")
    parser.add_argument("--output-dir", type=Path, help="Prediction output directory; legacy calls use a sealed cohort directory.")
    parser.add_argument("--activity-config", type=Path)
    parser.add_argument("--stage", choices=("check", "score", "report", "all"), default="all")
    args = parser.parse_args()
    if args.experiment is not None:
        if re.fullmatch(r"experiment_[0-9]+", args.experiment) is None:
            parser.error("--experiment must be an experiment_N name, for example experiment_01.")
        if args.cycle is None:
            parser.error("--experiment requires --cycle cycle, cycle_N, harvest, or final.")
        source_dir = ROOT / "outputs" / args.experiment
    else:
        source_dir = args.experiment_dir
    if args.cycle is not None:
        result = evaluate_experiment(source_dir, args.cycle, args.stage,
                                     activity_config=args.activity_config, output_dir=args.output_dir)
    else:
        output = args.output_dir or source_dir / "analysis/measured_activity/full_10000"
        result = evaluate_full_batch(source_dir, output, args.stage, activity_config=args.activity_config)
    summary = {key: value for key, value in result.items() if key not in {"generation", "signature", "inputs"}}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
