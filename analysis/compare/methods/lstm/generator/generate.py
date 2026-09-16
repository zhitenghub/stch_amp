"""CLI for retraining and sampling the generative LSTM baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .pipeline import run_lstm_pipeline


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--expected-revision", required=True)
    parser.add_argument("--training-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raw-count", type=int, default=10000)
    parser.add_argument("--final-count", type=int, default=3000)
    parser.add_argument("--expected-training-count", type=int, default=1554)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--layer-count", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=1.25)
    parser.add_argument("--minimum-length", type=int, default=7)
    parser.add_argument("--maximum-length", type=int, default=49)
    parser.add_argument("--sampling-batch-size", type=int, default=256)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    count = run_lstm_pipeline(
        source_root=args.source_root,
        expected_revision=str(args.expected_revision),
        training_csv=args.training_csv,
        output_dir=args.output_dir,
        raw_count=int(args.raw_count),
        final_count=int(args.final_count),
        expected_training_count=int(args.expected_training_count),
        seed=int(args.seed),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        hidden_size=int(args.hidden_size),
        layer_count=int(args.layer_count),
        dropout=float(args.dropout),
        learning_rate=float(args.learning_rate),
        validation_fraction=float(args.validation_fraction),
        temperature=float(args.temperature),
        minimum_length=int(args.minimum_length),
        maximum_length=int(args.maximum_length),
        sampling_batch_size=int(args.sampling_batch_size),
        overwrite=bool(args.overwrite),
    )
    print(json.dumps({"method": "LSTM", "final_count": count}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
