"""Score one completed AMP experiment with frozen MIC and HC50 predictors."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .esampmic import CANONICAL_AMINO_ACIDS
from .hemopi2 import predict_hc50
from .summary import write_summary


LOGGER = logging.getLogger(__name__)
PREDICTION_COLUMNS = (
    "method",
    "sequence",
    "mic_sa_um",
    "mic_ec_um",
    "mic_pa_um",
    "hc50_um",
)
CACHE_COLUMNS = (
    "asset_fingerprint",
    "sequence",
    "mic_sa_um",
    "mic_ec_um",
    "mic_pa_um",
    "hc50_um",
)


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[5]


def _load_config(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    required = {
        "default_experiment",
        "comparison_count",
        "maximum_length",
        "batch_size",
        "our_method",
        "baselines",
        "assets",
        "validation",
        "cache_path",
        "output_root",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Configuration is missing fields: {missing}.")
    return config


def _resolve(root: Path, raw_path: object) -> Path:
    path = Path(str(raw_path))
    return path if path.is_absolute() else root / path


def _read_candidates(
    path: Path,
    *,
    method: str,
    count: int,
    ranking_column: str = "",
) -> List[Dict[str, str]]:
    selected, _ = _prepare_candidates(
        path,
        method=method,
        count=count,
        ranking_column=ranking_column,
        maximum_length=40,
    )
    return selected


def _prepare_candidates(
    path: Path,
    *,
    method: str,
    count: int,
    ranking_column: str,
    maximum_length: int,
    use_all_eligible: bool = False,
    minimum_length: int = 1,
) -> Tuple[List[Dict[str, str]], Dict[str, object]]:
    """Filter a cohort, retaining all eligible rows when explicitly configured."""

    if not path.is_file():
        raise FileNotFoundError(f"Candidate file does not exist: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "sequence" not in reader.fieldnames:
            raise ValueError(f"{path} is missing the required 'sequence' column.")
        if ranking_column and ranking_column not in reader.fieldnames:
            raise ValueError(
                f"{path} is missing ranking column {ranking_column!r}."
            )
        source_rows = list(reader)
    if ranking_column:
        try:
            source_rows.sort(key=lambda row: float(row[ranking_column]))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{path} contains a non-numeric {ranking_column!r} value."
            ) from error
    eligible_rows: List[Dict[str, str]] = []
    seen_sequences: set[str] = set()
    excluded_invalid = 0
    excluded_length = 0
    excluded_short = 0
    excluded_duplicate = 0
    for row in source_rows:
        sequence = str(row["sequence"]).strip().upper()
        if not sequence or set(sequence).difference(CANONICAL_AMINO_ACIDS):
            excluded_invalid += 1
        elif len(sequence) > maximum_length:
            excluded_length += 1
        elif len(sequence) < minimum_length:
            excluded_short += 1
        elif sequence in seen_sequences:
            excluded_duplicate += 1
        else:
            seen_sequences.add(sequence)
            eligible_rows.append({"method": method, "sequence": sequence})
    if use_all_eligible and len(source_rows) != count:
        raise ValueError(f"{method} has {len(source_rows)} input rows; expected {count}.")
    if not eligible_rows:
        raise ValueError(f"{method} has no eligible candidates.")
    if not use_all_eligible and len(eligible_rows) < count:
        raise ValueError(
            f"{method} supplies {len(eligible_rows)} unique eligible candidates; "
            f"{count} are required."
        )
    selected = eligible_rows if use_all_eligible else eligible_rows[:count]
    report = {
        "method": method,
        "input": str(path),
        "source_rows": len(source_rows),
        "eligible_unique": len(eligible_rows),
        "selected": len(selected),
        "excluded_over_40aa": excluded_length,
        "excluded_below_minimum_length": excluded_short,
        "excluded_invalid": excluded_invalid,
        "excluded_duplicate": excluded_duplicate,
        "unused_eligible": len(eligible_rows) - len(selected),
    }
    return selected, report


def load_comparison_cohorts(
    config: Mapping[str, object],
    *,
    root: Path,
    experiment: str,
) -> Tuple[List[Dict[str, str]], List[Dict[str, object]]]:
    """Load each method's fixed cohort and exclude unsupported sequences."""

    count = int(config["comparison_count"])
    maximum_length = int(config["maximum_length"])
    if maximum_length != 40:
        raise ValueError("The frozen esAMPMIC/HemoPI2 length boundary must be 40 aa.")
    own_config = dict(config["our_method"])
    own_path = _resolve(
        root,
        str(own_config["path_template"]).format(experiment=experiment),
    )
    cohort_specs = [
        (
            str(own_config["method"]),
            own_path,
            str(own_config["ranking_column"]),
        )
    ]
    for baseline in config["baselines"]:
        baseline_config = dict(baseline)
        cohort_specs.append(
            (
                str(baseline_config["method"]),
                _resolve(root, baseline_config["path"]),
                "",
            )
        )

    eligible: List[Dict[str, str]] = []
    cohort_report: List[Dict[str, object]] = []
    for method, path, ranking_column in cohort_specs:
        selected, report = _prepare_candidates(
            path,
            method=method,
            count=count,
            ranking_column=ranking_column,
            maximum_length=maximum_length,
            use_all_eligible=bool(config.get("use_all_eligible", False)),
            minimum_length=int(config.get("minimum_length", 1)),
        )
        eligible.extend(selected)
        report["input"] = str(path.relative_to(root))
        report["scored"] = len(selected)
        cohort_report.append(report)
    return eligible, cohort_report


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision(path: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def inspect_assets(
    config: Mapping[str, object],
    *,
    root: Path,
    config_path: Path,
) -> Tuple[Dict[str, object], str]:
    """Validate models, preprocessing code, and their cache identity."""

    assets = dict(config["assets"])
    esampmic_root = _resolve(root, assets["esampmic_root"])
    hemopi2_root = _resolve(root, assets["hemopi2_root"])
    prott5_root = _resolve(root, assets["prott5_root"])
    paths = {
        "esampmic_cnn": esampmic_root / "model_max_40" / "T5_Three_CNN_40.h5",
        "esampmic_bilstm": esampmic_root
        / "model_max_40"
        / "T5_Three_Bi_40.h5",
        "esampmic_multibranch": esampmic_root
        / "model_max_40"
        / "T5_Three_MB_40.h5",
        "hemopi2_regressor": hemopi2_root / "Model" / "HemoPI2_reg.sav",
        "hemopi2_entrypoint": hemopi2_root / "hemopi2_regression.py",
        "hemopi2_features": hemopi2_root
        / "Model"
        / "composition_calculate_hemopi2_2.py",
        "prott5_weights": prott5_root / "pytorch_model.bin",
        "prott5_config": prott5_root / "config.json",
        "prott5_tokenizer": prott5_root / "spiece.model",
        "esampmic_sa_genome": esampmic_root / "data" / "SA_X_test_40.csv",
        "esampmic_ec_genome": esampmic_root / "data" / "EC_X_test_40.csv",
        "esampmic_pa_genome": esampmic_root / "data" / "PA_X_test_40.csv",
        "embedding_reference": esampmic_root
        / "data"
        / "T5XL_Embeddings_max_40"
        / "EC_X_TEST.npy",
        "local_config": config_path,
        "local_esampmic_code": Path(__file__).with_name("esampmic.py"),
        "local_hemopi2_code": Path(__file__).with_name("hemopi2.py"),
        "local_run_code": Path(__file__),
        "local_summary_code": Path(__file__).with_name("summary.py"),
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Frozen model assets are missing: {missing}.")
    hashes = {name: _sha256(path) for name, path in paths.items()}
    report: Dict[str, object] = {
        "esampmic_commit": _git_revision(esampmic_root),
        "hemopi2_commit": _git_revision(hemopi2_root),
        "prott5_revision": str(assets["prott5_revision"]),
        "sha256": hashes,
        "runtime": {
            "python": platform.python_version(),
            "packages": _package_versions(),
        },
    }
    encoded = json.dumps(report, sort_keys=True).encode("utf-8")
    return report, hashlib.sha256(encoded).hexdigest()


def _read_cache(path: Path, fingerprint: str) -> Dict[str, Dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CACHE_COLUMNS:
            raise ValueError(f"Cache schema is not recognized: {path}")
        return {
            row["sequence"]: row
            for row in reader
            if row["asset_fingerprint"] == fingerprint
        }


def _write_rows_atomic(
    path: Path,
    *,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def _run_esampmic_stage(arguments: Sequence[str], *, root: Path) -> None:
    command = [
        sys.executable,
        "-m",
        "amp_iterative_gen.analysis.compare.results.mic_hc50.analysis.esampmic",
    ]
    command.extend(arguments)
    LOGGER.info("Starting isolated esAMPMIC stage: %s", arguments[0])
    environment = os.environ.copy()
    if arguments[0] == "predict":
        environment.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    subprocess.run(command, cwd=root.parent, check=True, env=environment)


def _read_mic_rows(path: Path) -> Dict[str, Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row["sequence"]: row for row in rows}


def _validation_reference(esampmic_root: Path) -> Tuple[str, np.ndarray]:
    table_path = esampmic_root / "data" / "EC_X_test_40.csv"
    embedding_path = (
        esampmic_root
        / "data"
        / "T5XL_Embeddings_max_40"
        / "EC_X_TEST.npy"
    )
    with table_path.open("r", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    return str(row["SEQUENCE"]).strip().upper(), np.load(
        embedding_path,
        mmap_mode="r",
        allow_pickle=False,
    )[0]


def _validate_embedding(
    generated: np.ndarray,
    reference: np.ndarray,
    *,
    sequence_length: int,
    minimum_cosine: float,
    maximum_mae: float,
) -> Dict[str, object]:
    generated_active = np.asarray(generated[:sequence_length], dtype=np.float64)
    reference_active = np.asarray(reference[:sequence_length], dtype=np.float64)
    denominator = np.linalg.norm(generated_active) * np.linalg.norm(reference_active)
    if denominator == 0:
        raise ValueError("Embedding validation encountered a zero-norm vector.")
    cosine = float(np.sum(generated_active * reference_active) / denominator)
    mae = float(np.mean(np.abs(generated_active - reference_active)))
    padded_maximum = float(np.max(np.abs(generated[sequence_length:])))
    passed = cosine >= minimum_cosine and mae <= maximum_mae and padded_maximum == 0
    report = {
        "cosine_similarity": cosine,
        "mean_absolute_error": mae,
        "padded_maximum_absolute_value": padded_maximum,
        "minimum_cosine_required": minimum_cosine,
        "maximum_mae_allowed": maximum_mae,
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(f"ProtT5 embedding validation failed: {report}")
    return report


def _score_missing_sequences(
    sequences: Sequence[str],
    *,
    config: Mapping[str, object],
    root: Path,
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, object]]:
    assets = dict(config["assets"])
    validation = dict(config["validation"])
    esampmic_root = _resolve(root, assets["esampmic_root"])
    hemopi2_root = _resolve(root, assets["hemopi2_root"])
    prott5_root = _resolve(root, assets["prott5_root"])
    reference_sequence, reference_embedding = _validation_reference(esampmic_root)
    mic_sequences = [reference_sequence]
    mic_sequences.extend(sequence for sequence in sequences if sequence != reference_sequence)

    work_dir = Path(mkdtemp(prefix="mic_hc50_"))
    sequence_path = work_dir / "sequences.csv"
    embedding_path = work_dir / "embeddings.npy"
    mic_path = work_dir / "mic.csv"
    try:
        _write_rows_atomic(
            sequence_path,
            fieldnames=("sequence",),
            rows=[{"sequence": sequence} for sequence in mic_sequences],
        )
        _run_esampmic_stage(
            [
                "embed",
                "--input",
                str(sequence_path),
                "--model-dir",
                str(prott5_root),
                "--output",
                str(embedding_path),
                "--batch-size",
                str(config["batch_size"]),
                "--device",
                "auto",
            ],
            root=root,
        )
        generated_embeddings = np.load(
            embedding_path,
            mmap_mode="r",
            allow_pickle=False,
        )
        validation_report = _validate_embedding(
            generated_embeddings[0],
            reference_embedding,
            sequence_length=len(reference_sequence),
            minimum_cosine=float(validation["minimum_embedding_cosine"]),
            maximum_mae=float(validation["maximum_embedding_mean_absolute_error"]),
        )
        del generated_embeddings
        _run_esampmic_stage(
            [
                "predict",
                "--input",
                str(sequence_path),
                "--embeddings",
                str(embedding_path),
                "--esampmic-root",
                str(esampmic_root),
                "--output",
                str(mic_path),
                "--batch-size",
                str(config["batch_size"]),
            ],
            root=root,
        )
        mic_predictions = _read_mic_rows(mic_path)
        hc50_predictions = predict_hc50(
            sequences,
            hemopi2_root=hemopi2_root,
            python_executable=Path(sys.executable),
            preserve_work_files=bool(config.get("preserve_work_files", False)),
        )
        predictions: Dict[str, Dict[str, str]] = {}
        for sequence in sequences:
            mic_row = mic_predictions[sequence]
            predictions[sequence] = {
                "sequence": sequence,
                "mic_sa_um": mic_row["mic_sa_um"],
                "mic_ec_um": mic_row["mic_ec_um"],
                "mic_pa_um": mic_row["mic_pa_um"],
                "hc50_um": str(hc50_predictions[sequence]),
            }
        return predictions, validation_report
    finally:
        if bool(config.get("preserve_work_files", False)):
            print(f"Preserved external scoring work directory: {work_dir}")
        else:
            for path in (sequence_path, embedding_path, mic_path):
                if path.is_file():
                    path.unlink()
            if work_dir.is_dir():
                work_dir.rmdir()


def _package_versions() -> Dict[str, str]:
    names = (
        "numpy",
        "pandas",
        "scikit-learn",
        "tensorflow-cpu",
        "torch",
        "transformers",
    )
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def run_scoring(
    *,
    config_path: Path,
    experiment: str,
    overwrite: bool,
) -> Path:
    """Run the complete frozen scoring workflow and return its output path."""

    started_at = datetime.now(timezone.utc)
    timer = time.monotonic()
    root = _repository_root()
    config = _load_config(config_path)
    output_dir = _resolve(root, config["output_root"]) / experiment
    if output_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_dir}. Use --overwrite to replace files."
        )

    candidates, cohort_report = load_comparison_cohorts(
        config,
        root=root,
        experiment=experiment,
    )
    asset_report, asset_fingerprint = inspect_assets(
        config,
        root=root,
        config_path=config_path,
    )
    cache_path = _resolve(root, config["cache_path"])
    cache = _read_cache(cache_path, asset_fingerprint)
    unique_sequences = list(dict.fromkeys(row["sequence"] for row in candidates))
    missing_sequences = [sequence for sequence in unique_sequences if sequence not in cache]
    LOGGER.info(
        "Loaded %d scoreable rows (%d unique); %d sequences need prediction.",
        len(candidates),
        len(unique_sequences),
        len(missing_sequences),
    )

    validation_cache_path = cache_path.parent / "validation.json"
    validation_report: Dict[str, object]
    if missing_sequences:
        new_predictions, validation_report = _score_missing_sequences(
            missing_sequences,
            config=config,
            root=root,
        )
        for sequence, prediction in new_predictions.items():
            cache[sequence] = {
                "asset_fingerprint": asset_fingerprint,
                **prediction,
            }
        _write_rows_atomic(
            cache_path,
            fieldnames=CACHE_COLUMNS,
            rows=[cache[sequence] for sequence in sorted(cache)],
        )
        validation_payload = {
            "asset_fingerprint": asset_fingerprint,
            **validation_report,
        }
        _write_json_atomic(validation_cache_path, validation_payload)
    else:
        if not validation_cache_path.is_file():
            raise FileNotFoundError(
                "Cached predictions exist without the matching validation record."
            )
        with validation_cache_path.open("r", encoding="utf-8") as handle:
            validation_payload = json.load(handle)
        if validation_payload.get("asset_fingerprint") != asset_fingerprint:
            raise ValueError("Embedding validation cache does not match model assets.")
        validation_report = {
            key: value
            for key, value in validation_payload.items()
            if key != "asset_fingerprint"
        }

    prediction_rows: List[Dict[str, object]] = []
    for candidate in candidates:
        prediction = cache[candidate["sequence"]]
        prediction_rows.append(
            {
                "method": candidate["method"],
                "sequence": candidate["sequence"],
                "mic_sa_um": prediction["mic_sa_um"],
                "mic_ec_um": prediction["mic_ec_um"],
                "mic_pa_um": prediction["mic_pa_um"],
                "hc50_um": prediction["hc50_um"],
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.csv"
    mic_summary_path = output_dir / "mic_summary.csv"
    hc50_summary_path = output_dir / "hc50_summary.csv"
    _write_rows_atomic(
        predictions_path,
        fieldnames=PREDICTION_COLUMNS,
        rows=prediction_rows,
    )
    write_summary(
        prediction_rows,
        mic_path=mic_summary_path,
        hc50_path=hc50_summary_path,
    )
    finished_at = datetime.now(timezone.utc)
    run_report = {
        "experiment": experiment,
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "duration_seconds": time.monotonic() - timer,
        "comparison_count_per_method_before_length_filter": int(
            config["comparison_count"]
        ),
        "cohorts": cohort_report,
        "total_scored_rows": len(prediction_rows),
        "unique_scored_sequences": len(unique_sequences),
        "newly_predicted_sequences": len(missing_sequences),
        "models": asset_report,
        "embedding_validation": validation_report,
        "software": {
            "python": platform.python_version(),
            "packages": _package_versions(),
        },
    }
    _write_json_atomic(output_dir / "run.json", run_report)
    return output_dir


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary_path.replace(path)


def _parser() -> argparse.ArgumentParser:
    default_config = Path(__file__).with_name("config.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--experiment")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    args = _parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper()),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    config_path = args.config.resolve()
    config = _load_config(config_path)
    experiment = args.experiment or str(config["default_experiment"])
    output_dir = run_scoring(
        config_path=config_path,
        experiment=experiment,
        overwrite=args.overwrite,
    )
    LOGGER.info("Scoring completed: %s", output_dir)


if __name__ == "__main__":
    main()
