"""Run the LSTM and PepGAN de novo baseline reproductions."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Mapping, Sequence

from .configuration import (
    load_comparison_config,
    require_mapping,
    resolve_project_path,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.json"),
    )
    parser.add_argument(
        "--method",
        choices=("all", "lstm", "pepgan"),
        default="all",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run the common MIC/HC50 evaluator after native generation.",
    )
    return parser


def _configured_path(
    project_root: Path,
    config: Mapping[str, object],
    key: str,
    prefix: str,
) -> Path:
    return resolve_project_path(project_root, config.get(key), f"{prefix}.{key}")


def _run(command: Sequence[str], *, cwd: Path) -> None:
    subprocess.run(list(command), check=True, cwd=cwd)


def _validate_final_count(path: Path, expected_count: int, method: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{method} final sequence file is missing: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != expected_count:
        raise RuntimeError(
            f"{method} produced {len(rows)} final sequences; "
            f"{expected_count} are required."
        )
    sequences = [str(row.get("sequence", "")).strip() for row in rows]
    if any(not sequence for sequence in sequences):
        raise RuntimeError(f"{method} final set contains an empty sequence.")
    if len(set(sequences)) != len(sequences):
        raise RuntimeError(f"{method} final set contains duplicate sequences.")


def _lstm_command(
    project_root: Path,
    config: Mapping[str, object],
    final_count: int,
    overwrite: bool,
) -> tuple[list[str], Path]:
    prefix = "phase4.lstm"
    environment = str(config.get("environment", "iter")).strip()
    if not environment:
        raise ValueError(f"{prefix}.environment must not be empty.")
    output_dir = _configured_path(project_root, config, "output_dir", prefix)
    command = [
        "conda",
        "run",
        "--no-capture-output",
        "-n",
        environment,
        "python",
        "-m",
        "amp_iterative_gen.versions.baseline.analysis.compare.methods.lstm.generator.generate",
        "--source-root",
        str(_configured_path(project_root, config, "source_root", prefix)),
        "--expected-revision",
        str(config.get("expected_revision", "")),
        "--training-csv",
        str(_configured_path(project_root, config, "training_csv", prefix)),
        "--output-dir",
        str(output_dir),
        "--raw-count",
        str(int(config.get("raw_count", 10000))),
        "--final-count",
        str(final_count),
        "--expected-training-count",
        str(int(config.get("expected_training_count", 1554))),
        "--seed",
        str(int(config.get("seed", 42))),
        "--epochs",
        str(int(config.get("epochs", 50))),
        "--batch-size",
        str(int(config.get("batch_size", 128))),
        "--hidden-size",
        str(int(config.get("hidden_size", 256))),
        "--layer-count",
        str(int(config.get("layer_count", 2))),
        "--dropout",
        str(float(config.get("dropout", 0.1))),
        "--learning-rate",
        str(float(config.get("learning_rate", 0.01))),
        "--validation-fraction",
        str(float(config.get("validation_fraction", 0.2))),
        "--temperature",
        str(float(config.get("temperature", 1.25))),
        "--minimum-length",
        str(int(config.get("minimum_length", 7))),
        "--maximum-length",
        str(int(config.get("maximum_length", 49))),
        "--sampling-batch-size",
        str(int(config.get("sampling_batch_size", 256))),
    ]
    if overwrite:
        command.append("--overwrite")
    return command, output_dir


def _pepgan_command(
    project_root: Path,
    config: Mapping[str, object],
    final_count: int,
    overwrite: bool,
) -> tuple[list[str], Path]:
    prefix = "phase4.pepgan"
    environment = str(config.get("environment", "pepgan_compare")).strip()
    if not environment:
        raise ValueError(f"{prefix}.environment must not be empty.")
    output_dir = _configured_path(project_root, config, "output_dir", prefix)
    command = [
        "conda",
        "run",
        "--no-capture-output",
        "-n",
        environment,
        "python",
        "-m",
        "amp_iterative_gen.versions.baseline.analysis.compare.methods.pepgan.generator.generate",
        "--source-root",
        str(_configured_path(project_root, config, "source_root", prefix)),
        "--expected-revision",
        str(config.get("expected_revision", "")),
        "--patch-path",
        str(_configured_path(project_root, config, "patch_path", prefix)),
        "--output-dir",
        str(output_dir),
        "--raw-count",
        str(int(config.get("raw_count", 10000))),
        "--final-count",
        str(final_count),
        "--seed",
        str(int(config.get("seed", 42))),
        "--pretrain-epochs",
        str(int(config.get("pretrain_epochs", 80))),
        "--adversarial-epochs",
        str(int(config.get("adversarial_epochs", 200))),
        "--training-generate-count",
        str(int(config.get("training_generate_count", 256))),
        "--scoring-batch-size",
        str(int(config.get("scoring_batch_size", 512))),
        "--minimum-length",
        str(int(config.get("minimum_length", 3))),
        "--maximum-length",
        str(int(config.get("maximum_length", 60))),
        "--native-reported-count",
        str(int(config.get("native_reported_count", 6))),
    ]
    if overwrite:
        command.append("--overwrite")
    return command, output_dir


def run_phase4(
    config_path: str | Path,
    *,
    method: str,
    overwrite: bool,
    evaluate: bool,
) -> dict[str, object]:
    """Run configured phase-four methods and optionally common evaluation."""

    config, project_root = load_comparison_config(config_path)
    final_count = int(config.get("comparison_candidate_count", 3000))
    if final_count < 1:
        raise ValueError("comparison_candidate_count must be positive.")
    phase4 = require_mapping(config.get("phase4"), "phase4")
    selected = ("lstm", "pepgan") if method == "all" else (method,)
    builders = {"lstm": _lstm_command, "pepgan": _pepgan_command}
    result: dict[str, object] = {}
    for name in selected:
        method_config = require_mapping(phase4.get(name), f"phase4.{name}")
        command, output_dir = builders[name](
            project_root,
            method_config,
            final_count,
            overwrite,
        )
        _run(command, cwd=project_root.parent)
        _validate_final_count(
            output_dir / "final_sequences.csv",
            final_count,
            "LSTM" if name == "lstm" else "PepGAN",
        )
        result[name] = {"status": "completed", "final_count": final_count}
    if evaluate:
        from .evaluation.aggregate import run_comparison

        result["comparison"] = run_comparison(config_path, overwrite=overwrite)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = run_phase4(
        args.config,
        method=str(args.method),
        overwrite=bool(args.overwrite),
        evaluate=bool(args.evaluate),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
