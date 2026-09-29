"""Prepare paired generation configs differing only in feedback selection."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from stch_amp.generation.candidate_selection import CandidateGenerationConfig
from stch_amp.generation.progress import IterationStopConfig


ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN = ROOT / "outputs/experiment_01"
SOURCE_CONFIG = SOURCE_RUN / "intermediate/resolved_config.json"
DEFAULT_OUTPUT = ROOT / "outputs/feedback_selection_ablation_01"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _frozen_asset(value: str) -> str:
    prefix = "${AMP_OUTPUT_ROOT}/"
    if not value.startswith(prefix):
        raise ValueError(f"Expected an output-root asset path, got {value!r}")
    path = SOURCE_RUN / value[len(prefix):]
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path)


def _make_config(source: dict, output: Path, arm: str, cycles: int) -> dict:
    """Freeze all model assets and change only run-local paths and cycle count."""
    config = copy.deepcopy(source)
    config["project_root"] = str(ROOT)
    run_dir = output / arm
    config["pipeline"]["output_dir"] = str(run_dir / "generation")
    config["pipeline"]["intermediate_dir"] = str(run_dir / "intermediate")
    config["pipeline"]["prediction_cache"] = str(
        run_dir / "intermediate/predictions.sqlite"
    )
    config["stopping"]["min_cycles"] = cycles
    config["stopping"]["max_cycles"] = cycles
    config["final_harvest"]["enabled"] = False
    for key in ("encoder_path", "decoder_path"):
        config["vae"][key] = _frozen_asset(config["vae"][key])
    predictor = config["predictor"]
    for key in ("mic_model_paths", "hc50_model_paths"):
        predictor[key] = [_frozen_asset(value) for value in predictor[key]]
    for key in ("mic_metadata_path", "hc50_metadata_path", "support_path"):
        predictor[key] = _frozen_asset(predictor[key])
    calibration = predictor["objective_calibration"]
    for key in ("mic_manifest_path", "hc50_manifest_path"):
        calibration[key] = _frozen_asset(calibration[key])

    if arm == "baseline":
        config["generation"].pop("high_performance_feedback_count")
        config["generation"].pop("species_resolved_high_performance")
    elif arm != "balanced":
        raise ValueError(f"Unknown trial arm: {arm}")
    if arm == "balanced" and (
        config["generation"].get("high_performance_feedback_count") != 500
        or config["generation"].get("species_resolved_high_performance") is not True
    ):
        raise ValueError("The source run did not use the expected balanced feedback")
    CandidateGenerationConfig(**config["generation"])
    IterationStopConfig(**config["stopping"])
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.cycles < 2:
        raise ValueError("At least two cycles are needed to assess feedback effects")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")
    source = json.loads(SOURCE_CONFIG.read_text(encoding="utf-8"))
    baseline = _make_config(source, args.output, "baseline", args.cycles)
    balanced = _make_config(source, args.output, "balanced", args.cycles)
    control = copy.deepcopy(balanced)
    control["generation"].pop("high_performance_feedback_count")
    control["generation"].pop("species_resolved_high_performance")
    control["pipeline"]["output_dir"] = baseline["pipeline"]["output_dir"]
    control["pipeline"]["intermediate_dir"] = baseline["pipeline"]["intermediate_dir"]
    control["pipeline"]["prediction_cache"] = baseline["pipeline"]["prediction_cache"]
    if control != baseline:
        raise RuntimeError("The two arms differ beyond feedback selection")

    args.output.mkdir(parents=True)
    for arm, config in (("baseline", baseline), ("balanced", balanced)):
        path = args.output / f"{arm}_config.json"
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    assets = (
        baseline["vae"]["encoder_path"], baseline["vae"]["decoder_path"],
        *baseline["predictor"]["mic_model_paths"],
        *baseline["predictor"]["hc50_model_paths"],
        baseline["predictor"]["mic_metadata_path"],
        baseline["predictor"]["hc50_metadata_path"],
        baseline["predictor"]["support_path"],
        *baseline["predictor"]["objective_calibration"].values(),
    )
    fingerprints = {
        value: _sha256(Path(value))
        for value in assets if isinstance(value, str) and Path(value).is_file()
    }
    manifest = {
        "source_config": str(SOURCE_CONFIG),
        "source_config_sha256": _sha256(SOURCE_CONFIG),
        "source_run": str(SOURCE_RUN),
        "cycles_per_arm": args.cycles,
        "only_strategy_difference": {
            "high_performance_feedback_count": [0, 500],
            "species_resolved_high_performance": [False, True],
        },
        "model_asset_sha256": fingerprints,
        "external_predictors_used_in_training": False,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Prepared paired configs in {args.output}")


if __name__ == "__main__":
    main()
