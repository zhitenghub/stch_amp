"""Audit official-inference and method-reproduction assets in the HMAMP archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Sequence


REQUIRED_INFERENCE_MEMBERS = (
    "HMAMP-main-main/model_saved/PolicyGradient/RES/A_generator.pt",
    "HMAMP-main-main/data/MIC_test.txt",
    "HMAMP-main-main/data/HEMO_test.txt",
    "HMAMP-main-main/data/Psy_train.txt",
)
REQUIRED_REPRODUCTION_MEMBERS = (
    "HMAMP-main-main/data/amp.txt",
    "HMAMP-main-main/data/amp_mic.txt",
    "HMAMP-main-main/data/hemo.txt",
    "HMAMP-main-main/PTG.py",
    "HMAMP-main-main/PolicyGradient.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_archive(archive: Path) -> dict[str, object]:
    """Return an explicit reproducibility status for one HMAMP archive."""

    archive = archive.resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"HMAMP archive was not found: {archive}")
    with zipfile.ZipFile(archive) as handle:
        members = set(handle.namelist())
    missing_inference = [
        member for member in REQUIRED_INFERENCE_MEMBERS if member not in members
    ]
    missing_reproduction = [
        member for member in REQUIRED_REPRODUCTION_MEMBERS if member not in members
    ]
    reproduction_ready = not missing_reproduction
    return {
        "method": "HMAMP",
        "status": (
            "reproduction_ready" if reproduction_ready else "missing_source_assets"
        ),
        "included_in_numeric_comparison": reproduction_ready,
        "official_inference_status": (
            "ready" if not missing_inference else "unavailable_missing_assets"
        ),
        "method_reproduction_status": (
            "ready" if reproduction_ready else "unavailable_missing_assets"
        ),
        "archive": str(archive),
        "archive_sha256": _sha256(archive),
        "required_inference_members": list(REQUIRED_INFERENCE_MEMBERS),
        "missing_inference_members": missing_inference,
        "required_reproduction_members": list(REQUIRED_REPRODUCTION_MEMBERS),
        "missing_reproduction_members": missing_reproduction,
        "decision": (
            "Retrain the documented HMAMP method, then run native Pareto/knee "
            "screening; record that the result is a method reproduction because "
            "the authors' final generator checkpoint is absent."
            if reproduction_ready
            else (
                "Do not report HMAMP numeric results because source data or training "
                "code required for the method reproduction is absent."
            )
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {args.output}")
    status = audit_archive(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(status, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    print(json.dumps(status, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
