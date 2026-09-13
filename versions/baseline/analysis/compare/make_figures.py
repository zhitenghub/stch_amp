"""Create standard comparison figures from final_sequences.csv and summary.csv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .configuration import (
    load_comparison_config,
    require_mapping,
    resolve_project_path,
)
from .evaluation.figures import create_all_figures


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.json"),
    )
    args = parser.parse_args(argv)
    config, project_root = load_comparison_config(args.config)
    results_dir = resolve_project_path(
        project_root,
        config.get("results_dir"),
        "results_dir",
    )
    evaluation = require_mapping(config.get("evaluation"), "evaluation")
    resolved_config = resolve_project_path(
        project_root,
        evaluation.get("resolved_config"),
        "evaluation.resolved_config",
    )
    with resolved_config.open("r", encoding="utf-8") as handle:
        project_config = json.load(handle)
    predictor = require_mapping(project_config.get("predictor"), "predictor")
    objectives = require_mapping(
        predictor.get("robust_objectives"),
        "predictor.robust_objectives",
    )
    outputs = create_all_figures(
        results_dir,
        mic_target=float(objectives.get("mic_target_um", 16.0)),
        hc50_target=float(objectives.get("hc50_target_um", 100.0)),
    )
    print(json.dumps({"figure_stems": outputs}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
