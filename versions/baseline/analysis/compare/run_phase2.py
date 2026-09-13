"""Run HydrAMP, PepCVAE, and Basic/CVAE de novo baselines."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Sequence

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
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run the shared evaluator after all three generators finish.",
    )
    return parser


def _run_generator(
    *,
    environment: str,
    script: Path,
    method: str,
    model: str,
    source_root: Path,
    model_dir: Path,
    pca_path: Path,
    output_dir: Path,
    count: int,
    seed: int,
    attempts: int,
    prediction_batch_size: int,
    native_filter: bool,
    overwrite: bool,
) -> None:
    command = [
        "conda",
        "run",
        "--no-capture-output",
        "-n",
        environment,
        "python",
        str(script),
        "--method",
        method,
        "--source-root",
        str(source_root),
        "--model-dir",
        str(model_dir),
        "--pca-path",
        str(pca_path),
        "--output-dir",
        str(output_dir),
        "--count",
        str(count),
        "--seed",
        str(seed),
        "--attempts",
        str(attempts),
        "--prediction-batch-size",
        str(prediction_batch_size),
    ]
    if native_filter:
        command.append("--native-filter")
    if overwrite:
        command.append("--overwrite")
    subprocess.run(command, check=True)


def run_phase2(
    config_path: str | Path,
    *,
    overwrite: bool,
    evaluate: bool,
) -> dict[str, object]:
    """Run the three approved family baselines and optionally re-evaluate."""

    config, project_root = load_comparison_config(config_path)
    comparison_candidate_count = int(
        config.get("comparison_candidate_count", 3000)
    )
    if comparison_candidate_count < 1:
        raise ValueError("comparison_candidate_count must be positive.")
    phase2 = require_mapping(config.get("phase2"), "phase2")
    environment = str(phase2.get("environment", "hydramp_compare")).strip()
    if not environment:
        raise ValueError("phase2.environment must not be empty.")
    source_root = resolve_project_path(
        project_root,
        phase2.get("source_root"),
        "phase2.source_root",
    )
    models = phase2.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("phase2.models must be a non-empty list.")
    scripts = {
        "HydrAMP": Path(__file__).parent
        / "methods"
        / "hydramp"
        / "generator"
        / "generate.py",
        "PepCVAE": Path(__file__).parent
        / "methods"
        / "pepcvae"
        / "generator"
        / "generate.py",
        "Basic": Path(__file__).parent
        / "methods"
        / "basic_cvae"
        / "generator"
        / "generate.py",
    }
    counts: dict[str, int] = {}
    for index, raw_model in enumerate(models):
        model_config = require_mapping(raw_model, f"phase2.models[{index}]")
        model = str(model_config.get("model", "")).strip()
        method = str(model_config.get("method", model)).strip()
        if model not in scripts or not method:
            raise ValueError(f"Unsupported phase2 model entry: {model!r}.")
        output_dir = resolve_project_path(
            project_root,
            model_config.get("output_dir"),
            f"phase2.models[{index}].output_dir",
        )
        _run_generator(
            environment=environment,
            script=scripts[model],
            method=method,
            model=model,
            source_root=source_root,
            model_dir=resolve_project_path(
                project_root,
                model_config.get("model_dir"),
                f"phase2.models[{index}].model_dir",
            ),
            pca_path=resolve_project_path(
                project_root,
                model_config.get("pca_path"),
                f"phase2.models[{index}].pca_path",
            ),
            output_dir=output_dir,
            count=comparison_candidate_count,
            seed=int(model_config.get("seed", 2025)),
            attempts=int(model_config.get("attempts", 64)),
            prediction_batch_size=int(
                model_config.get("prediction_batch_size", 1000)
            ),
            native_filter=bool(model_config.get("native_filter", False)),
            overwrite=overwrite,
        )
        with (output_dir / "final_sequences.csv").open(
            "r", encoding="utf-8"
        ) as handle:
            counts[method] = max(sum(1 for _ in handle) - 1, 0)

    result: dict[str, object] = {"native_final_counts": counts}
    if evaluate:
        from .evaluation.aggregate import run_comparison

        result["comparison"] = run_comparison(config_path, overwrite=overwrite)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = run_phase2(
        args.config,
        overwrite=bool(args.overwrite),
        evaluate=bool(args.evaluate),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
