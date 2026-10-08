"""Run the reconstructed HMAMP data, training, and generation stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

from ....configuration import (
    load_comparison_config,
    require_mapping,
    resolve_project_path,
)
from .data import PreparedData, prepare_hmamp_data


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("prepare", "train", "generate", "all"),
        default="all",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _path(
    project_root: Path,
    config: Mapping[str, object],
    key: str,
) -> Path:
    return resolve_project_path(project_root, config.get(key), f"phase3.hmamp.{key}")


def _prepared_paths(data_dir: Path) -> PreparedData:
    paths = {
        "damp": data_dir / "DAMP.txt",
        "dmic_train": data_dir / "DMIC_train.txt",
        "dmic_validation": data_dir / "DMIC_validation.txt",
        "dmic_test": data_dir / "DMIC_test.txt",
        "dhemo_train": data_dir / "DHEMO_train.txt",
        "dhemo_validation": data_dir / "DHEMO_validation.txt",
        "dhemo_test": data_dir / "DHEMO_test.txt",
        "metadata": data_dir / "metadata.json",
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Prepared HMAMP data was not found: {path}")

    def count(path: Path) -> int:
        return sum(
            bool(line.strip())
            for line in path.read_text(encoding="utf-8").splitlines()
        )

    return PreparedData(
        **paths,
        damp_count=count(paths["damp"]),
        dmic_counts=(
            count(paths["dmic_train"]),
            count(paths["dmic_validation"]),
            count(paths["dmic_test"]),
        ),
        dhemo_counts=(
            count(paths["dhemo_train"]),
            count(paths["dhemo_validation"]),
            count(paths["dhemo_test"]),
        ),
    )


def run_hmamp(
    config_path: str | Path,
    *,
    stage: str,
    overwrite: bool,
) -> dict[str, object]:
    """Run one or all HMAMP reproduction stages."""

    config, project_root = load_comparison_config(config_path)
    phase3 = require_mapping(config.get("phase3"), "phase3")
    hmamp = require_mapping(phase3.get("hmamp"), "phase3.hmamp")
    data_config = require_mapping(hmamp.get("data"), "phase3.hmamp.data")
    data_dir = _path(project_root, hmamp, "data_dir")
    checkpoint_dir = _path(project_root, hmamp, "checkpoint_dir")
    output_dir = _path(project_root, hmamp, "output_dir")
    candidate_count = int(config.get("comparison_candidate_count", 3000))
    if candidate_count < 1:
        raise ValueError("comparison_candidate_count must be positive.")

    result: dict[str, object] = {}
    if stage in {"prepare", "all"}:
        prepared = prepare_hmamp_data(
            _path(project_root, hmamp, "archive"),
            data_dir,
            seed=int(data_config.get("split_seed", 0)),
            overwrite=overwrite,
        )
        result["prepared_data"] = {
            "damp_count": prepared.damp_count,
            "dmic_counts": prepared.dmic_counts,
            "dhemo_counts": prepared.dhemo_counts,
        }
    else:
        prepared = _prepared_paths(data_dir)

    if stage in {"train", "all"}:
        from .training import ArchitectureConfig, TrainingConfig, train_hmamp

        architecture_config = require_mapping(
            hmamp.get("architecture"),
            "phase3.hmamp.architecture",
        )
        training_config = require_mapping(
            hmamp.get("training"),
            "phase3.hmamp.training",
        )
        checkpoints = train_hmamp(
            damp_path=prepared.damp,
            dmic_train_path=prepared.dmic_train,
            dhemo_train_path=prepared.dhemo_train,
            checkpoint_dir=checkpoint_dir,
            architecture=ArchitectureConfig(**architecture_config),
            config=TrainingConfig(**training_config),
            overwrite=overwrite,
        )
        result["checkpoints"] = {
            key: str(value) for key, value in checkpoints.__dict__.items()
        }

    if stage in {"generate", "all"}:
        from .generation import generate_hmamp_outputs

        generation = require_mapping(
            hmamp.get("generation"),
            "phase3.hmamp.generation",
        )
        raw_ideal = generation.get("ideal_point", [-1.0, 0.0])
        if not isinstance(raw_ideal, list) or len(raw_ideal) != 2:
            raise ValueError(
                "phase3.hmamp.generation.ideal_point must have two values."
            )
        result["generation"] = generate_hmamp_outputs(
            checkpoint_dir=checkpoint_dir,
            output_dir=output_dir,
            raw_count=int(generation.get("raw_count", 5000)),
            comparison_count=candidate_count,
            seed=int(generation.get("seed", 0)),
            device_name=str(generation.get("device", "cuda:0")),
            minimum_length=int(generation.get("minimum_length", 3)),
            maximum_length=int(generation.get("maximum_length", 60)),
            temperature=float(generation.get("temperature", 0.5)),
            generation_batch_size=int(
                generation.get("generation_batch_size", 64)
            ),
            scoring_batch_size=int(generation.get("scoring_batch_size", 128)),
            maximum_attempt_factor=int(
                generation.get("maximum_attempt_factor", 100)
            ),
            knee_front_count=int(generation.get("knee_front_count", 10)),
            ideal_point=(float(raw_ideal[0]), float(raw_ideal[1])),
            overwrite=overwrite,
            stopping_rule=str(generation.get("stopping_rule", "eos")),
            selection_mode=str(generation.get("selection_mode", "native")),
            selection_seed=int(generation.get("selection_seed", 42)),
        )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = run_hmamp(
        args.config,
        stage=args.stage,
        overwrite=bool(args.overwrite),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
