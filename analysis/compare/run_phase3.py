"""Run the SoftPrompt-MCLAMP and reconstructed HMAMP pipelines."""

from __future__ import annotations

import argparse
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
        "--stage",
        choices=("generate", "score", "all"),
        default="all",
    )
    parser.add_argument(
        "--hmamp-stage",
        choices=("prepare", "train", "generate", "all"),
        default="all",
    )
    parser.add_argument("--skip-hmamp", action="store_true")
    parser.add_argument(
        "--skip-softprompt",
        action="store_true",
        help="Skip the SoftPrompt-MCLAMP pipeline while still allowing HMAMP to run.",
    )
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run the common MIC/HC50 evaluator after native screening.",
    )
    return parser


def _configured_path(
    project_root: Path,
    config: Mapping[str, object],
    key: str,
) -> Path:
    return resolve_project_path(project_root, config.get(key), f"phase3.{key}")


def _run(command: Sequence[str], *, cwd: Path | None = None) -> None:
    subprocess.run(list(command), check=True, cwd=cwd)


def run_phase3(
    config_path: str | Path,
    *,
    stage: str,
    hmamp_stage: str,
    skip_hmamp: bool,
    skip_softprompt: bool,
    skip_download: bool,
    overwrite: bool,
    evaluate: bool,
) -> dict[str, object]:
    """Run both phase-three model pipelines and optionally re-evaluate."""

    config, project_root = load_comparison_config(config_path)
    comparison_candidate_count = int(
        config.get("comparison_candidate_count", 3000)
    )
    if comparison_candidate_count < 1:
        raise ValueError("comparison_candidate_count must be positive.")
    phase3 = require_mapping(config.get("phase3"), "phase3")
    environment = str(
        phase3.get(
            "softprompt_environment",
            phase3.get("environment", "softprompt_compare"),
        )
    ).strip()
    if not environment:
        raise ValueError("phase3.environment must not be empty.")
    soft = require_mapping(
        phase3.get("softprompt_mclamp"),
        "phase3.softprompt_mclamp",
    )
    result: dict[str, object] = {}
    if not skip_softprompt:
        generator_dir = (
            Path(__file__).parent / "methods" / "softprompt_mclamp" / "generator"
        )
        base_dir = _configured_path(project_root, soft, "base_model_dir")
        esm_dir = _configured_path(project_root, soft, "esm_model_dir")
        if not skip_download:
            _run(
                (
                    "conda",
                    "run",
                    "--no-capture-output",
                    "-n",
                    environment,
                    "python",
                    str(generator_dir / "download_assets.py"),
                    "--base-model-id",
                    str(soft.get("base_model_id")),
                    "--base-model-dir",
                    str(base_dir),
                    "--esm-model-id",
                    str(soft.get("esm_model_id")),
                    "--esm-model-dir",
                    str(esm_dir),
                )
            )
        command = [
            "conda",
            "run",
            "--no-capture-output",
            "-n",
            environment,
            "python",
            str(generator_dir / "generate.py"),
            "--base-model-dir",
            str(base_dir),
            "--adapter-dir",
            str(_configured_path(project_root, soft, "adapter_dir")),
            "--esm-model-dir",
            str(esm_dir),
            "--classifier-path",
            str(_configured_path(project_root, soft, "classifier_path")),
            "--output-dir",
            str(_configured_path(project_root, soft, "output_dir")),
            "--stage",
            stage,
            "--raw-count",
            str(int(soft.get("raw_count", 30000))),
            "--final-count",
            str(comparison_candidate_count),
            "--native-reported-count",
            str(int(soft.get("native_reported_count", 9))),
            "--generation-batch-size",
            str(int(soft.get("generation_batch_size", 50))),
            "--scoring-batch-size",
            str(int(soft.get("scoring_batch_size", 16))),
            "--seed",
            str(int(soft.get("seed", 42))),
            "--generation-max-length",
            str(int(soft.get("generation_max_length", 8))),
            "--top-k",
            str(int(soft.get("top_k", 500))),
            "--repetition-penalty",
            str(float(soft.get("repetition_penalty", 1.2))),
            "--min-peptide-length",
            str(int(soft.get("min_peptide_length", 10))),
            "--max-peptide-length",
            str(int(soft.get("max_peptide_length", 30))),
            "--embedding-length",
            str(int(soft.get("embedding_length", 30))),
            "--device",
            str(soft.get("device", "cpu")),
        ]
        if overwrite:
            command.append("--overwrite")
        _run(command)
        result["softprompt_mclamp"] = "completed"
    else:
        result["softprompt_mclamp"] = "skipped"
    if not skip_hmamp:
        hmamp = require_mapping(phase3.get("hmamp"), "phase3.hmamp")
        hmamp_environment = str(hmamp.get("environment", "AMPGen")).strip()
        if not hmamp_environment:
            raise ValueError("phase3.hmamp.environment must not be empty.")
        hmamp_command = [
            "conda",
            "run",
            "--no-capture-output",
            "-n",
            hmamp_environment,
            "python",
            "-m",
            "amp_iterative_gen.analysis.compare.methods.hmamp.generator.pipeline",
            "--config",
            str(Path(config_path).resolve()),
            "--stage",
            hmamp_stage,
        ]
        if overwrite:
            hmamp_command.append("--overwrite")
        _run(hmamp_command, cwd=project_root.parent)
        result["hmamp"] = "completed"
    if evaluate:
        from .evaluation.aggregate import run_comparison

        result["comparison"] = run_comparison(config_path, overwrite=overwrite)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = run_phase3(
        args.config,
        stage=args.stage,
        hmamp_stage=args.hmamp_stage,
        skip_hmamp=bool(args.skip_hmamp),
        skip_softprompt=bool(args.skip_softprompt),
        skip_download=bool(args.skip_download),
        overwrite=bool(args.overwrite),
        evaluate=bool(args.evaluate),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
