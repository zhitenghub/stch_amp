"""Run phase one: OurMethod import, Random generation, and common evaluation."""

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
from .evaluation.aggregate import run_comparison
from .methods.our_method.generator.import_final_sequences import (
    import_final_sequences,
)
from .methods.random_peptide.generator.generate import generate_random_outputs


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("config.json"),
        help="Comparison JSON config.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace explicit phase-one outputs when they already exist.",
    )
    return parser


def run_phase1(config_path: str | Path, *, overwrite: bool) -> dict[str, object]:
    """Run every approved phase-one step and return output locations."""

    config, project_root = load_comparison_config(config_path)
    comparison_candidate_count = int(
        config.get("comparison_candidate_count", 3000)
    )
    if comparison_candidate_count < 1:
        raise ValueError("comparison_candidate_count must be positive.")
    phase1 = require_mapping(config.get("phase1"), "phase1")
    our_method = require_mapping(phase1.get("our_method"), "phase1.our_method")
    random_config = require_mapping(
        phase1.get("random_peptide"),
        "phase1.random_peptide",
    )

    our_count = import_final_sequences(
        resolve_project_path(
            project_root,
            our_method.get("source_csv"),
            "phase1.our_method.source_csv",
        ),
        resolve_project_path(
            project_root,
            our_method.get("output_dir"),
            "phase1.our_method.output_dir",
        ),
        method=str(our_method.get("method", "OurMethod")),
        final_count=comparison_candidate_count,
        ranking_column=str(
            our_method.get("ranking_column", "tchebycheff_score")
        ),
        overwrite=overwrite,
    )
    random_count = generate_random_outputs(
        resolve_project_path(
            project_root,
            random_config.get("output_dir"),
            "phase1.random_peptide.output_dir",
        ),
        method=str(random_config.get("method", "Random")),
        count=comparison_candidate_count,
        min_length=int(random_config.get("min_length", 11)),
        max_length=int(random_config.get("max_length", 19)),
        alphabet=str(random_config.get("alphabet", "ACDEFGHIKLMNPQRSTVWY")),
        seed=int(random_config.get("seed", 2025)),
        overwrite=overwrite,
    )
    comparison = run_comparison(config_path, overwrite=overwrite)
    return {
        "our_method_native_final_count": our_count,
        "random_native_final_count": random_count,
        **comparison,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = run_phase1(args.config, overwrite=bool(args.overwrite))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
