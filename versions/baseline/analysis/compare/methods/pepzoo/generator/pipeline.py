"""Build a balanced PepZOO comparison set from the authors' released outputs.

PepZOO publishes complete AMP/MIC optimization trajectories for three DRAMP
prototype cases.  This adapter uses the last accepted point from each prototype
trajectory, then performs fixed-seed, case-balanced sampling.  No common
MIC/HC50 predictor is used for this native selection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from ....configuration import (
    load_comparison_config,
    require_mapping,
    resolve_project_path,
    write_json,
)


CANONICAL_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
TRAJECTORY_PATTERN = re.compile(r"^(?P<prototype>\d+)_(?P<iteration>\d+)$")
RELEASED_OUTPUT_SHA256 = {
    "case1": "99a5e610acd1cd79d856b60abfeebe36c03cab43da57ea7a8efa8d6aed3c0ce6",
    "case2": "65d2f62c82579012b13da1a9b2636840032e8624b3717f737ebe0d2cc71b2a4a",
    "case3": "18e7378a2cec4a32eda57cb6ed2e5ab363b3a1aff67c8f2fc2bee879d637153f",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parents[3] / "config.json",
    )
    parser.add_argument(
        "--stage",
        choices=("prepare", "train", "generate", "select", "all"),
        default="all",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _paths(
    project_root: Path,
    config: Mapping[str, Any],
) -> tuple[Path, Path]:
    source_root = resolve_project_path(
        project_root,
        config.get("source_root"),
        "multiobjective_baselines.pepzoo.source_root",
    )
    output_dir = resolve_project_path(
        project_root,
        config.get("output_dir"),
        "multiobjective_baselines.pepzoo.output_dir",
    )
    return source_root, output_dir


def _released_outputs(source_root: Path) -> dict[str, Path]:
    result_root = source_root / "results" / "PepZOO" / "amp_mic"
    return {
        case: result_root / f"{case}_result_4_novelty.csv"
        for case in RELEASED_OUTPUT_SHA256
    }


def audit_released_outputs(source_root: Path) -> dict[str, object]:
    """Verify that local case files exactly match the pinned PepZOO release."""

    if not (source_root / "amp").is_dir():
        raise FileNotFoundError(f"PepZOO source package was not found: {source_root}")
    digests: dict[str, str] = {}
    for case, path in _released_outputs(source_root).items():
        if not path.is_file():
            raise FileNotFoundError(f"Released PepZOO output was not found: {path}")
        digest = _sha256(path)
        expected = RELEASED_OUTPUT_SHA256[case]
        if digest != expected:
            raise ValueError(
                f"{path} does not match the pinned PepZOO release: "
                f"expected {expected}, observed {digest}."
            )
        digests[case] = digest
    return {
        "source_root": str(source_root),
        "released_output_sha256": digests,
    }


def _read_endpoints(path: Path, case: str) -> list[dict[str, object]]:
    endpoints: dict[int, dict[str, object]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"type", "sequence", "amp", "mic"}
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise ValueError(f"Unexpected PepZOO columns in {path}: {reader.fieldnames}")
        for source_index, row in enumerate(reader):
            match = TRAJECTORY_PATTERN.fullmatch(str(row["type"]).strip())
            if match is None:
                continue
            sequence = str(row["sequence"]).strip().upper()
            if not sequence or not set(sequence) <= CANONICAL_AMINO_ACIDS:
                continue
            prototype_id = int(match.group("prototype"))
            iteration = int(match.group("iteration"))
            endpoint = {
                "case": case,
                "prototype_id": prototype_id,
                "iteration": iteration,
                "sequence": sequence,
                "native_amp_probability": float(row["amp"]),
                "native_low_mic_probability": float(row["mic"]),
                "source_index": source_index,
            }
            previous = endpoints.get(prototype_id)
            if previous is None or (iteration, source_index) > (
                int(previous["iteration"]),
                int(previous["source_index"]),
            ):
                endpoints[prototype_id] = endpoint
    if not endpoints:
        raise ValueError(f"No generated PepZOO trajectory endpoints found in {path}")
    return [endpoints[key] for key in sorted(endpoints)]


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, object]],
    columns: Sequence[str],
    *,
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def build_candidate_pool(
    source_root: Path,
    output_path: Path,
    *,
    overwrite: bool,
) -> dict[str, int]:
    """Save one last accepted endpoint per DRAMP prototype."""

    audit_released_outputs(source_root)
    endpoints: list[dict[str, object]] = []
    counts: dict[str, int] = {}
    for case, path in _released_outputs(source_root).items():
        case_rows = _read_endpoints(path, case)
        endpoints.extend(case_rows)
        counts[case] = len(case_rows)
    _write_csv(
        output_path,
        endpoints,
        (
            "case",
            "prototype_id",
            "iteration",
            "sequence",
            "native_amp_probability",
            "native_low_mic_probability",
            "source_index",
        ),
        overwrite=overwrite,
    )
    return counts


def _load_candidate_pool(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"PepZOO candidate pool was not found: {path}. Run generate first."
        )
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"PepZOO candidate pool is empty: {path}")
    return rows


def select_balanced_endpoints(
    rows: Sequence[Mapping[str, object]],
    quotas: Mapping[str, int],
    *,
    seed: int,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Select fixed-seed endpoints with case quotas and global uniqueness."""

    rng = random.Random(seed)
    seen: set[str] = set()
    selected: list[dict[str, str]] = []
    selected_counts: dict[str, int] = {}
    for case in ("case1", "case2", "case3"):
        quota = int(quotas.get(case, 0))
        if quota < 1:
            raise ValueError(f"PepZOO quota for {case} must be positive.")
        candidates = [dict(row) for row in rows if row.get("case") == case]
        rng.shuffle(candidates)
        case_count = 0
        for row in candidates:
            sequence = str(row["sequence"])
            if sequence in seen:
                continue
            seen.add(sequence)
            selected.append({"sequence": sequence})
            case_count += 1
            if case_count == quota:
                break
        if case_count != quota:
            raise ValueError(
                f"PepZOO {case} yielded {case_count} globally unique endpoints; "
                f"{quota} are required."
            )
        selected_counts[case] = case_count
    return selected, selected_counts


def run_pepzoo(
    config_path: str | Path,
    *,
    stage: str,
    resume: bool,
    overwrite: bool,
) -> dict[str, object]:
    """Run one or all released-output PepZOO adapter stages."""

    if resume and overwrite:
        raise ValueError("--resume and --overwrite cannot be used together.")
    config, project_root = load_comparison_config(config_path)
    baselines = require_mapping(
        config.get("multiobjective_baselines"),
        "multiobjective_baselines",
    )
    pepzoo = require_mapping(
        baselines.get("pepzoo"),
        "multiobjective_baselines.pepzoo",
    )
    source_root, output_dir = _paths(project_root, pepzoo)
    candidate_path = output_dir / "candidate_pool.csv"
    final_path = output_dir / "final_sequences.csv"
    metadata_path = output_dir / "metadata.json"
    result: dict[str, object] = {}

    if stage in {"prepare", "all"}:
        result["prepare"] = audit_released_outputs(source_root)

    if stage in {"train", "all"}:
        result["train"] = {
            "status": "not_required",
            "reason": "PepZOO publishes pretrained models and complete DRAMP trajectories.",
        }

    if stage in {"generate", "all"}:
        if resume and candidate_path.is_file():
            result["generate"] = {"status": "resumed", "path": str(candidate_path)}
        else:
            result["generate"] = {
                "status": "completed",
                "endpoint_counts": build_candidate_pool(
                    source_root,
                    candidate_path,
                    overwrite=overwrite,
                ),
            }

    if stage in {"select", "all"}:
        if resume and final_path.is_file() and metadata_path.is_file():
            result["select"] = {"status": "resumed", "path": str(final_path)}
        else:
            rows = _load_candidate_pool(candidate_path)
            quotas = require_mapping(
                pepzoo.get("case_quotas"),
                "multiobjective_baselines.pepzoo.case_quotas",
            )
            final_rows, selected_counts = select_balanced_endpoints(
                rows,
                {key: int(value) for key, value in quotas.items()},
                seed=int(pepzoo.get("seed", 42)),
            )
            expected_count = int(baselines.get("comparison_count", 2000))
            if len(final_rows) != expected_count:
                raise ValueError(
                    f"PepZOO selected {len(final_rows)} sequences; "
                    f"comparison_count is {expected_count}."
                )
            _write_csv(
                final_path,
                final_rows,
                ("sequence",),
                overwrite=overwrite,
            )
            audit = audit_released_outputs(source_root)
            write_json(
                metadata_path,
                {
                    "method": "PepZOO",
                    "source_mode": "authors_released_precomputed_outputs",
                    "source_revision": str(pepzoo.get("expected_revision")),
                    "source_root": str(source_root),
                    "released_output_sha256": audit["released_output_sha256"],
                    "native_final_definition": (
                        "Last accepted AMP/MIC optimization point per DRAMP prototype, "
                        "followed by fixed-seed case-balanced sampling without common "
                        "MIC/HC50 predictors."
                    ),
                    "candidate_endpoint_count": len(rows),
                    "selected_case_counts": selected_counts,
                    "final_count": len(final_rows),
                    "seed": int(pepzoo.get("seed", 42)),
                    "common_evaluation_applied_during_selection": False,
                },
                overwrite=overwrite,
            )
            result["select"] = {
                "status": "completed",
                "final_count": len(final_rows),
                "selected_case_counts": selected_counts,
            }
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = run_pepzoo(
        args.config,
        stage=args.stage,
        resume=bool(args.resume),
        overwrite=bool(args.overwrite),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "audit_released_outputs",
    "build_candidate_pool",
    "run_pepzoo",
    "select_balanced_endpoints",
]
