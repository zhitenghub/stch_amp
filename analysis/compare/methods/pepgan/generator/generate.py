"""CLI for the pinned PepGAN method reproduction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .pipeline import run_pepgan_pipeline


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--expected-revision", required=True)
    parser.add_argument("--patch-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raw-count", type=int, default=10000)
    parser.add_argument("--final-count", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrain-epochs", type=int, default=80)
    parser.add_argument("--adversarial-epochs", type=int, default=200)
    parser.add_argument("--training-generate-count", type=int, default=256)
    parser.add_argument("--scoring-batch-size", type=int, default=512)
    parser.add_argument("--minimum-length", type=int, default=3)
    parser.add_argument("--maximum-length", type=int, default=60)
    parser.add_argument("--native-reported-count", type=int, default=6)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    count = run_pepgan_pipeline(
        source_root=args.source_root,
        expected_revision=str(args.expected_revision),
        patch_path=args.patch_path,
        output_dir=args.output_dir,
        raw_count=int(args.raw_count),
        final_count=int(args.final_count),
        seed=int(args.seed),
        pretrain_epochs=int(args.pretrain_epochs),
        adversarial_epochs=int(args.adversarial_epochs),
        training_generate_count=int(args.training_generate_count),
        scoring_batch_size=int(args.scoring_batch_size),
        minimum_length=int(args.minimum_length),
        maximum_length=int(args.maximum_length),
        native_reported_count=int(args.native_reported_count),
        overwrite=bool(args.overwrite),
    )
    print(json.dumps({"method": "PepGAN", "final_count": count}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

