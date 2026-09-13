"""Download the two public base models needed by SoftPrompt-MCLAMP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


def _download(
    repo_id: str,
    destination: Path,
    *,
    allow_patterns: list[str] | None = None,
) -> str:
    from huggingface_hub import snapshot_download

    weight_files = (
        destination / "pytorch_model.bin",
        destination / "model.safetensors",
    )
    if (destination / "config.json").is_file() and any(
        path.is_file() for path in weight_files
    ):
        return str(destination.resolve())
    destination.mkdir(parents=True, exist_ok=True)
    return snapshot_download(
        repo_id=repo_id,
        local_dir=destination,
        allow_patterns=allow_patterns,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model-id", required=True)
    parser.add_argument("--base-model-dir", type=Path, required=True)
    parser.add_argument("--esm-model-id", required=True)
    parser.add_argument("--esm-model-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = {
        "base_model": _download(args.base_model_id, args.base_model_dir.resolve()),
        "esm_model": _download(
            args.esm_model_id,
            args.esm_model_dir.resolve(),
            allow_patterns=[
                "config.json",
                "model.safetensors",
                "special_tokens_map.json",
                "tokenizer_config.json",
                "vocab.txt",
            ],
        ),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
