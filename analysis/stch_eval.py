"""Predict three-species MIC with frozen esAMPMIC and HC50 with HemoPI2.

Usage (from the project root, after conda activate mic_hc50):
  python -m analysis.stch_eval --config third
  python -m analysis.stch_eval --config 02-final
  python -m analysis.stch_eval --config 02-all
  python -m analysis.stch_eval --config 02-5
A JSON configuration path is also accepted. Cycle numbers start at zero.
Append --stage check for read-only preflight or --stage report to verify results.

Results (uM): outputs/{experiment}/analysis/mic_hc50/ for project cohorts;
analysis/compare/results/mic_hc50/ for third-party cohorts.
Each result includes row_number (one-based input order), sequence, and length (aa).
Third-party results also include method; cycle results also include cycle.
Sample IDs are validated in legacy inputs but omitted from prediction results.
Input order and project-cohort duplicates are preserved. Repeat a command to resume.
Existing results are not reformatted; changed code requires a new output directory
specified in the JSON configuration.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping, Sequence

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
SCORE_COLUMNS = ("mic_sa_um", "mic_ec_um", "mic_pa_um", "hc50_um")


def _check_external(context: Mapping[str, Any]) -> dict[str, Any]:
    """Verify frozen evaluators and the existing inference environment."""
    assets = _external_assets(context, persist=False)
    executable = Path(os.environ.get("CONDA_EXE", "<redacted-local-path>")).resolve()
    if not (executable.parent.parent / "envs/mic_hc50/bin/python").is_file():
        raise FileNotFoundError("External scoring requires the existing mic_hc50 conda environment.")
    return assets


def _run(command: list[str], *, cwd: Path, env: Mapping[str, str] | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=dict(env) if env else None, check=True)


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
    """Cache unique external inferences, then backfill every input row including duplicates."""
    if rows["row_number"].duplicated().any():
        raise ValueError("Audit row_number must be unique within each cohort.")
    valid = rows["sequence"].map(lambda s: isinstance(s, str) and 3 <= len(s) <= 40 and set(s).issubset(set("ACDEFGHIKLMNPQRSTVWY")))
    sequences = rows.loc[valid, "sequence"].tolist()
    if sequences:
        mic = _external_query(context, sequences, kind="mic", purpose=purpose)
        hc = _external_query(context, sequences, kind="hc50", purpose=purpose)
        lookup = mic.merge(hc, on="sequence", validate="one_to_one")
    else:
        lookup = pd.DataFrame(columns=["sequence", *SCORE_COLUMNS])
    lookup["sequence"] = lookup["sequence"].astype(rows["sequence"].dtype)
    result = rows.merge(lookup, on="sequence", how="left", validate="many_to_one")
    for column in SCORE_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="raise").astype(float)
    result["scoreable"] = valid.to_numpy()
    result["scored"] = result[list(SCORE_COLUMNS)].notna().all(axis=1)
    return result


def _read_final_cohort(root: Path, model_fingerprint: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verify sealed legacy or compact final rows and their frozen checkpoint."""
    cohort_path = root / "cohorts.csv"
    if not cohort_path.is_file():
        raise ValueError("Generate the full cohort with stch_amp.gen_iter before evaluating.")
    saved_root = None
    experiment = root.parents[2]
    for relative in ("intermediate/reproducibility/input_configs/iterative_generation.json",
                     "intermediate/resolved_config.json"):
        snapshot = experiment / relative
        if snapshot.is_file():
            recorded = _read_json(snapshot).get("project_root")
            if isinstance(recorded, str) and Path(recorded).is_absolute():
                saved_root = Path(recorded)
                break

    def artifact_path(recorded: str) -> Path:
        path = Path(recorded)
        if not path.is_absolute():
            return ROOT / path
        if saved_root is not None and path.is_relative_to(saved_root):
            return ROOT / path.relative_to(saved_root)
        return path

    record = _read_json(root / "generation.json")
    signature_path = root / "input_signature.json"
    generated = _read_json(signature_path)
    schema = generated.get("output_schema")
    if schema not in {None, "compact_final_v2"}:
        raise ValueError(f"Unsupported final cohort output schema: {schema}")
    compact = schema == "compact_final_v2"
    if compact:
        if _file_digest(signature_path) != record["input_sha256"]:
            raise ValueError("Final generation inputs changed.")
        if _file_digest(root / "cohorts.fasta") != record["fasta_sha256"]:
            raise ValueError("Final FASTA changed after generation.")
        for kind in ("encoder", "decoder"):
            checkpoint = Path(record["terminal_checkpoint"]) / f"{kind}.keras"
            if generated["inputs"].get(str(checkpoint)) != record["model_sha256"][kind]:
                raise ValueError("Final checkpoint differs from the generation inputs.")
    else:
        for artifact, digest in record["proposal_artifacts"].items():
            if _file_digest(artifact_path(artifact)) != digest:
                raise ValueError("Proposal audit artifact changed.")
    if _file_digest(cohort_path) != record["cohort_sha256"]:
        raise ValueError("Full cohort changed after generation.")
    rows = pd.read_csv(cohort_path, keep_default_na=False, dtype={"sequence": str, "sample_id": str})
    if compact:
        from stch_amp.generation.candidate_io import FINAL_COLUMNS

        if tuple(rows.columns) != FINAL_COLUMNS or len(rows) != 10000:
            raise ValueError("Final result must have exactly 10000 rows and nine columns.")
    else:
        required = {"sample_id", "sequence", "scored_sequence"}
        if (not required.issubset(rows) or len(rows) != 10000
                or rows.sample_id.duplicated().any() or not rows.sequence.equals(rows.scored_sequence)):
            raise ValueError("Incomplete or mismatched full output cohort.")
    if generated.get("external_models", model_fingerprint) != model_fingerprint:
        raise ValueError("External model version differs from the generation reference.")
    for artifact, digest in generated["inputs"].items():
        if Path(artifact).suffix == ".keras" and _file_digest(artifact_path(artifact)) != digest:
            raise ValueError("Frozen generation checkpoint changed.")
    return rows, record


def _prediction_sources(source_dir: Path, cycle: str) -> list[tuple[str, Path]]:
    """Resolve cycles or the committed new/legacy final cohort."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {source_dir}")
    if cycle == "final":
        generation = source_dir / "generation"
        if (generation / "final_candidates.json").exists():
            from stch_amp.generation.candidate_io import validate_final_candidates
            validate_final_candidates(generation)
            sources = [("final", generation / "final_candidates.csv")]
        else:
            summary_path = generation / "run_summary.json"
            summary = _read_json(summary_path) if summary_path.exists() else {}
            if (generation / "final_candidates.csv").exists() or summary.get("final_candidate_protocol"):
                raise ValueError("Final best-cycle candidates lack committed provenance.")
            sources = [("final", source_dir / "analysis/measured_activity/full_10000/cohorts.csv")]
    else:
        requested = re.fullmatch(r"cycle_([0-9]+)", cycle)
        if cycle != "cycle" and requested is None:
            raise ValueError("Invalid cycle selector: expected final, cycle, or cycle_N (N >= 0).")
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


def _prediction_rows(
    source: Path, label: str, model_fingerprint: str, *, third_party: bool = False,
) -> pd.DataFrame:
    """Keep input order and sequences, computing lengths without internal predictor columns."""
    if label == "final" and not third_party:
        if source.name == "final_candidates.csv":
            from stch_amp.generation.candidate_io import validate_final_candidates
            record = validate_final_candidates(source.parent)
            if record["final_candidate_count"] != 10000:
                raise ValueError("Final best-cycle cohort must have 10000 candidates.")
        else:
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
    if third_party and sequences.duplicated().any():
        raise ValueError(f"Third-party cohort contains duplicate sequences: {source}")
    if source.name == "final_candidates.csv" and sequences.duplicated().any():
        raise ValueError(f"Best-cycle cohort contains duplicate sequences: {source}")
    if not third_party and "sample_id" in original:
        if original["sample_id"].duplicated().any() or original["sample_id"].eq("").any():
            raise ValueError(f"Sample IDs must be unique and nonempty: {source}")
    rows = pd.DataFrame({"row_number": np.arange(1, len(original) + 1),
                         "sequence": sequences, "length": sequences.str.len().astype(int)})
    if third_party:
        rows.insert(0, "method", label)
    elif label != "final":
        rows.insert(0, "cycle", int(label.split("_")[1]))
    return rows


def _validate_predictions(predictions: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Require every original row, in order, to have four positive finite scores."""
    columns = [*rows.columns, *SCORE_COLUMNS]
    if list(predictions.columns) != columns or not predictions[rows.columns].equals(rows):
        raise ValueError("Prediction rows, row numbers, sequences, or lengths differ from the input.")
    scores = predictions[list(SCORE_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or (scores <= 0).any():
        raise ValueError("All rows require complete positive finite MIC/HC50 predictions.")


def _write_prediction_record(path: Path, record: Mapping[str, Any]) -> None:
    """Atomically retain resume records without deleting intermediate files."""
    temporary = path.with_suffix(".pending.json")
    _write_json(temporary, record)
    temporary.replace(path)


def _load_task(selection: str) -> dict[str, Any]:
    """Resolve a short selector or a JSON task using project-relative paths."""
    selected = re.fullmatch(r"([0-9]+)-(final|all|[0-9]+)", selection)
    if selection == "third":
        path = ROOT / "stch_amp/configs/external_eval_third_party.json"
    elif selected:
        path = ROOT / "stch_amp/configs/external_eval_experiment.json"
    else:
        path = Path(selection).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        if path.suffix.lower() != ".json":
            raise ValueError("--config expects third, N-final, N-all, N-cycle_number, or a JSON path.")
    task, base = load_config(path)
    source = dict(task["source"])
    if selected:
        source.update(type="experiment", experiment=f"experiment_{int(selected[1]):02d}", cycle=selected[2])
    if selection == "third" and source.get("type") != "third_party":
        raise ValueError("The third configuration must select third_party inputs.")
    third_party = source.get("type") == "third_party"
    output = task["output_dir"]
    if not isinstance(output, str) or not output.strip():
        raise ValueError("output_dir must be a nonempty project-relative or absolute path.")
    if third_party:
        comparison = _read_json(resolve_path(base, source["comparison_config"]))
        methods = source["methods"]
        if (not isinstance(methods, list) or not methods
                or any(not isinstance(m, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", m) is None for m in methods)
                or len(set(methods)) != len(methods)):
            raise ValueError("Third-party methods must be a nonempty list of unique method names.")
        baselines = comparison["baselines"]
        paths = {item["method"]: item["path"] for item in baselines}
        if len(paths) != len(baselines):
            raise ValueError("Comparison configuration contains duplicate methods.")
        unknown = set(methods).difference(paths)
        if unknown:
            raise ValueError(f"Unknown third-party methods: {sorted(unknown)}")
        sources = [(method, resolve_path(base, paths[method])) for method in methods]
    elif source.get("type") == "experiment":
        experiment = source["experiment"]
        if not isinstance(experiment, str) or re.fullmatch(r"experiment_[0-9]+", experiment) is None:
            raise ValueError("source.experiment must have the form experiment_NN.")
        experiment = f"experiment_{int(experiment.removeprefix('experiment_')):02d}"
        target = str(source["cycle"])
        if target not in {"final", "all"} and re.fullmatch(r"[0-9]+", target) is None:
            raise ValueError("source.cycle must be final, all, or a non-negative cycle number.")
        cycle = "cycle" if target == "all" else "final" if target == "final" else f"cycle_{int(target)}"
        sources = _prediction_sources(base / "outputs" / experiment, cycle)
        output = output.format(experiment=experiment)
    else:
        raise ValueError("source.type must be experiment or third_party.")
    activity_config = resolve_path(base, task["activity_config"])
    config, model_base = load_config(activity_config)
    return {"config": config, "base": model_base, "root": resolve_path(base, output),
            "activity_config": activity_config, "sources": sources, "third_party": third_party}


def _check_output_protocol(root: Path, protocol: Mapping[str, Any], assets: Mapping[str, Any]) -> None:
    """Protect managed artifacts while allowing unrelated directories to coexist."""
    if root.exists() and not root.is_dir():
        raise ValueError(f"Prediction output is not a directory: {root}")
    path = root / "prediction_protocol.json"
    if path.exists():
        if _read_json(path) != protocol:
            raise ValueError("Prediction code, configuration, or models changed; refusing to reuse existing results.")
    else:
        managed = [root / name for name in (
            "external_assets.json", "external_mic_cache.csv", "external_hc50_cache.csv",
            "external_mic_cache.pending.csv", "external_hc50_cache.pending.csv",
            "query_ledger.json", "external_queries", "predictions.csv", "predictions.json",
            "predictions.pending.csv", "prediction_protocol.pending.json",
        )]
        managed.extend(root.glob("mic_hc50_*.csv"))
        managed.extend(root.glob("mic_hc50_*.json"))
        if any(item.exists() for item in managed):
            raise ValueError(f"Managed prediction artifacts have no protocol fingerprint: {root}")
    path = root / "external_assets.json"
    if path.exists() and _read_json(path) != assets:
        raise ValueError("External model assets changed; refusing to reuse existing results.")


def _completed_prediction(
    path: Path, signature: Mapping[str, Any], rows: pd.DataFrame,
) -> pd.DataFrame | None:
    """Validate signed completed predictions, or identify a resumable pending job."""
    record_path = path.with_suffix(".json")
    record = _read_json(record_path) if record_path.exists() else None
    if record is None:
        if path.exists():
            raise ValueError(f"Prediction file has no input fingerprint: {path}")
        return None
    if record.get("signature") != signature:
        raise ValueError(f"Prediction input changed; refusing to overwrite {record_path}")
    if record.get("status") == "pending":
        return None
    if record.get("status") != "complete":
        raise ValueError(f"Invalid prediction completion record: {record_path}")
    if not path.is_file() or _file_digest(path) != record.get("predictions_sha256"):
        raise ValueError(f"Prediction artifact changed or is missing: {path}")
    predictions = pd.read_csv(path, keep_default_na=False, dtype={"sequence": str})
    _validate_predictions(predictions, rows)
    if record.get("n_scored") != len(rows):
        raise ValueError(f"Prediction row count changed: {path}")
    return predictions


def _save_predictions(path: Path, predictions: pd.DataFrame, signature: Mapping[str, Any]) -> None:
    """Commit a pending CSV and its completion record without deleting files."""
    temporary = path.with_suffix(".pending.csv")
    predictions.to_csv(temporary, index=False)
    temporary.replace(path)
    _write_prediction_record(path.with_suffix(".json"), {"status": "complete", "signature": signature,
        "n_scored": len(predictions), "predictions_sha256": _file_digest(path)})


def _evaluate_cohorts(
    context: Mapping[str, Any], sources: Sequence[tuple[str, Path]], stage: str,
    *, third_party: bool = False,
) -> dict[str, Any]:
    """Preflight every cohort, then resume shared frozen external predictions."""
    if stage not in {"check", "score", "report"}:
        raise ValueError("Evaluation supports check/score/report only.")
    root = context["root"]
    assets = _check_external(context)
    protocol = {"protocol": "stch_mic_hc50_predictions_v2",
                "kind": "third_party" if third_party else "experiment",
                "external_models": assets["fingerprint"],
                "inputs": {str(path): _file_digest(path) for path in
                           (Path(__file__), ROOT / "stch_amp/config_io.py", context["activity_config"])}}
    _check_output_protocol(root, protocol, assets)
    cohorts = [(label, path, _prediction_rows(path, label, assets["fingerprint"], third_party=third_party))
               for label, path in sources]
    signatures = {}
    completed = {}
    for label, path, rows in cohorts:
        inputs = [path]
        if label == "final" and not third_party:
            if path.name == "final_candidates.csv":
                inputs += [path.parent / "final_candidates.json", path.parent / "best_checkpoint.json"]
            else:
                inputs += [path.parent / "generation.json", path.parent / "input_signature.json"]
        signatures[label] = {"protocol": protocol, "inputs": {str(p): _file_digest(p) for p in inputs}}
        completed[label] = _completed_prediction(root / f"mic_hc50_{label}.csv", signatures[label], rows)
    aggregate_signature = {"protocol": protocol, "cohorts": signatures}
    aggregate_rows = pd.concat([rows for _, _, rows in cohorts], ignore_index=True) if third_party else None
    aggregate = (_completed_prediction(root / "predictions.csv", aggregate_signature, aggregate_rows)
                 if third_party else None)
    if aggregate is not None and any(frame is None for frame in completed.values()):
        raise ValueError("Completed aggregate has incomplete individual predictions.")
    if stage == "check":
        return {"status": "ready", "n_cohorts": len(cohorts), "n_rows": len(cohorts) * 10000,
                "output_dir": str(root), "external_model_fingerprint": assets["fingerprint"]}
    if stage == "report" and (any(frame is None for frame in completed.values())
                              or (third_party and aggregate is None)):
        raise FileNotFoundError("Complete predictions missing; run --stage score first.")
    if stage == "score":
        root.mkdir(parents=True, exist_ok=True)
        if not (root / "prediction_protocol.json").exists():
            _write_prediction_record(root / "prediction_protocol.json", protocol)
        if not (root / "external_assets.json").exists():
            _write_prediction_record(root / "external_assets.json", assets)
    outputs = []
    frames = []
    for index, (label, source, rows) in enumerate(cohorts, 1):
        destination = root / f"mic_hc50_{label}.csv"
        predictions = completed[label]
        if predictions is None:
            print(f"Scoring {label}: {index}/{len(cohorts)}, 10000 rows", flush=True)
            _write_prediction_record(destination.with_suffix(".json"),
                                     {"status": "pending", "signature": signatures[label]})
            predictions = _external_score_rows(context, rows, label)[[*rows.columns, *SCORE_COLUMNS]]
            _validate_predictions(predictions, rows)
            for path, digest in {**protocol["inputs"], **signatures[label]["inputs"]}.items():
                if _file_digest(Path(path)) != digest:
                    raise ValueError(f"Prediction input changed during inference: {path}")
            _save_predictions(destination, predictions, signatures[label])
            print(f"Saved {destination}: 10000/10000", flush=True)
        else:
            print(f"Reused {label}: 10000/10000 ({index}/{len(cohorts)})", flush=True)
        outputs.append(str(destination))
        frames.append(predictions)
    result = {"status": "complete", "n_scored": len(cohorts) * 10000, "outputs": outputs}
    if third_party:
        combined = pd.concat(frames, ignore_index=True)
        if aggregate is not None:
            pd.testing.assert_frame_equal(aggregate, combined)
        elif stage == "score":
            _write_prediction_record(root / "predictions.json", {"status": "pending", "signature": aggregate_signature})
            _save_predictions(root / "predictions.csv", combined, aggregate_signature)
        result["predictions_csv"] = str(root / "predictions.csv")
    return result


def evaluate_experiment(
    source_dir: Path, cycle: str, stage: str = "score", *,
    activity_config: Path | None = None, output_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate selected project cohorts using the shared prediction runner."""
    source_dir = source_dir.resolve()
    activity_config = activity_config.resolve() if activity_config is not None else ACTIVITY_CONFIG
    config, base = load_config(activity_config)
    context = {"config": config, "base": base,
               "root": output_dir.resolve() if output_dir is not None else source_dir / "analysis/mic_hc50",
               "activity_config": activity_config}
    return _evaluate_cohorts(context, _prediction_sources(source_dir, cycle), stage)


def evaluate_config(selection: str, stage: str = "score") -> dict[str, Any]:
    """Run one short selector or explicit task configuration."""
    task = _load_task(selection)
    return _evaluate_cohorts(task, task["sources"], stage, third_party=task["third_party"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True,
                        help="third, N-final, N-all, N-cycle_number, or a JSON task path.")
    parser.add_argument("--stage", choices=("check", "score", "report"), default="score")
    args = parser.parse_args()
    try:
        result = evaluate_config(args.config, args.stage)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
