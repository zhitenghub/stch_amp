"""Run the MOFormer and PepZOO multi-objective comparison adapters."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from .configuration import load_comparison_config, require_mapping


METHOD_MODULES = {
    "moformer": "amp_iterative_gen.versions.baseline.analysis.compare.methods.moformer.generator.pipeline",
    "pepzoo": "amp_iterative_gen.versions.baseline.analysis.compare.methods.pepzoo.generator.pipeline",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.json"),
    )
    parser.add_argument(
        "--method",
        choices=("moformer", "pepzoo", "all"),
        default="all",
    )
    parser.add_argument(
        "--stage",
        choices=("prepare", "train", "generate", "select", "all"),
        default="all",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--create-environments",
        action="store_true",
        help="Create the pinned MOFormer conda environment when it is absent.",
    )
    return parser


def _run(command: Sequence[str], *, cwd: Path) -> dict[str, object]:
    subprocess.run(list(command), check=True, cwd=cwd)
    return {"status": "completed"}


def _conda_environments() -> set[str]:
    completed = subprocess.run(
        ("conda", "env", "list", "--json"),
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(completed.stdout)
    paths = payload.get("envs", [])
    if not isinstance(paths, list):
        raise ValueError("Unexpected `conda env list --json` response.")
    return {Path(str(path)).name for path in paths}


def _validate_moformer_environment(environment: str) -> None:
    probe = (
        "import dill, joblib, matplotlib, moses, nltk, numpy, pandas, rdkit, seaborn, "
        "sklearn, torch, transformers; from torchtext import data; "
        "assert hasattr(data, 'Field')"
    )
    completed = subprocess.run(
        ("conda", "run", "-n", environment, "python", "-c", probe),
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        details = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(
            f"Conda environment {environment!r} exists but failed the MOFormer "
            f"dependency probe: {details}"
        )


def _moformer_environment(
    method_config: Mapping[str, Any],
    project_root: Path,
    *,
    create: bool,
) -> str:
    environment = str(method_config.get("environment", "moformer")).strip()
    if not environment:
        raise ValueError("MOFormer environment must not be empty.")
    if environment in _conda_environments():
        _validate_moformer_environment(environment)
        return environment
    if not create:
        raise RuntimeError(
            f"Conda environment {environment!r} does not exist. Run prepare with "
            "--create-environments, or create it manually from the configured "
            "minimal environment file."
        )
    environment_value = method_config.get("environment_file")
    if not isinstance(environment_value, str) or not environment_value.strip():
        raise ValueError("MOFormer environment_file must be a non-empty path string.")
    environment_file = Path(environment_value).expanduser()
    if not environment_file.is_absolute():
        environment_file = project_root / environment_file
    environment_file = environment_file.resolve()
    if not environment_file.is_file():
        raise FileNotFoundError(
            f"MOFormer environment file was not prepared: {environment_file}"
        )
    subprocess.run(
        (
            "conda",
            "env",
            "create",
            "--name",
            environment,
            "--file",
            str(environment_file),
            "--yes",
        ),
        check=True,
        cwd=project_root.parent,
    )
    _validate_moformer_environment(environment)
    return environment


def _module_command(
    module: str,
    config_path: Path,
    stage: str,
    *,
    resume: bool,
    overwrite: bool,
    environment: str | None,
) -> list[str]:
    if environment is None:
        command = [sys.executable, "-m", module]
    else:
        command = [
            "conda",
            "run",
            "--no-capture-output",
            "-n",
            environment,
            "python",
            "-m",
            module,
        ]
    command.extend(("--config", str(config_path), "--stage", stage))
    if resume:
        command.append("--resume")
    if overwrite:
        command.append("--overwrite")
    return command


def run_multiobjective_baselines(
    config_path: str | Path,
    *,
    method: str,
    stage: str,
    resume: bool,
    overwrite: bool,
    create_environments: bool,
) -> dict[str, object]:
    """Dispatch selected stages while keeping method environments isolated."""

    if resume and overwrite:
        raise ValueError("--resume and --overwrite cannot be used together.")
    config_path = Path(config_path).expanduser().resolve()
    config, project_root = load_comparison_config(config_path)
    baselines = require_mapping(
        config.get("multiobjective_baselines"),
        "multiobjective_baselines",
    )
    methods = ("moformer", "pepzoo") if method == "all" else (method,)
    result: dict[str, object] = {}
    for method_name in methods:
        method_config = require_mapping(
            baselines.get(method_name),
            f"multiobjective_baselines.{method_name}",
        )
        module = METHOD_MODULES[method_name]
        method_result: dict[str, object] = {}
        stages = (
            ("prepare", "train", "generate", "select")
            if stage == "all"
            else (stage,)
        )
        for current_stage in stages:
            environment: str | None = None
            if method_name == "moformer" and current_stage != "prepare":
                environment = _moformer_environment(
                    method_config,
                    project_root,
                    create=create_environments,
                )
            command = _module_command(
                module,
                config_path,
                current_stage,
                resume=resume,
                overwrite=overwrite,
                environment=environment,
            )
            method_result[current_stage] = _run(command, cwd=project_root.parent)
            if (
                method_name == "moformer"
                and current_stage == "prepare"
                and create_environments
            ):
                _moformer_environment(method_config, project_root, create=True)
        result[method_name] = method_result
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = run_multiobjective_baselines(
        args.config,
        method=args.method,
        stage=args.stage,
        resume=bool(args.resume),
        overwrite=bool(args.overwrite),
        create_environments=bool(args.create_environments),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["run_multiobjective_baselines"]
