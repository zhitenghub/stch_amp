"""Run a pinned, minimally patched reproduction of the PepGAN method."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


CANONICAL_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWY")
PEPGAN_PREDICTOR_ALPHABET = tuple("BARNDCQEGHILKMFPSTWYVX ")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_digest(prefix: Path) -> str:
    files = sorted(prefix.parent.glob(f"{prefix.name}*"))
    if not files:
        raise FileNotFoundError(f"PepGAN checkpoint was not written: {prefix}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(_sha256(path).encode("ascii"))
    return digest.hexdigest()


def _git_revision(source_root: Path) -> str:
    result = subprocess.run(
        ("git", "-C", str(source_root), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _require_clean_source(source_root: Path) -> None:
    result = subprocess.run(
        ("git", "-C", str(source_root), "status", "--porcelain"),
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stdout.strip():
        raise ValueError(
            f"PepGAN source contains uncommitted changes: {source_root}"
        )


def _write_csv(
    path: Path,
    rows: Iterable[Mapping[str, object]],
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


def _write_json(
    path: Path,
    payload: Mapping[str, object],
    *,
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def clean_pepgan_sequences(
    raw_sequences: Sequence[str],
    *,
    minimum_length: int,
    maximum_length: int,
) -> tuple[list[dict[str, object]], list[str]]:
    """Normalize released text output and retain unique canonical peptides."""

    if minimum_length < 1 or maximum_length < minimum_length:
        raise ValueError("Invalid PepGAN peptide length interval.")
    seen: set[str] = set()
    rows: list[dict[str, object]] = []
    valid_unique: list[str] = []
    for index, raw_sequence in enumerate(raw_sequences):
        compact_sequence = "".join(str(raw_sequence).split()).upper()
        sequence = compact_sequence.split("B", 1)[0]
        canonical = bool(sequence and set(sequence) <= CANONICAL_ALPHABET)
        length_in_range = minimum_length <= len(sequence) <= maximum_length
        duplicate = bool(canonical and length_in_range and sequence in seen)
        native_screened = bool(canonical and length_in_range and not duplicate)
        if canonical and length_in_range:
            seen.add(sequence)
        if native_screened:
            valid_unique.append(sequence)
        rows.append(
            {
                "generation_index": index,
                "raw_sequence": str(raw_sequence).strip(),
                "sequence": sequence,
                "canonical": canonical,
                "length_in_range": length_in_range,
                "duplicate": duplicate,
                "native_screened": native_screened,
            }
        )
    return rows, valid_unique


def rank_pepgan_candidates(
    sequences: Sequence[str],
    activity_scores: Sequence[float],
    *,
    final_count: int,
) -> list[dict[str, object]]:
    """Rank unique candidates by the released PepGAN activity predictor."""

    if final_count < 1:
        raise ValueError("final_count must be positive.")
    if len(sequences) != len(activity_scores):
        raise ValueError("PepGAN sequences and activity scores must align.")
    rows = []
    for sequence, score in zip(sequences, activity_scores):
        value = float(score)
        if not np.isfinite(value):
            raise ValueError("PepGAN activity scores must be finite.")
        rows.append({"sequence": sequence, "native_activity_score": value})
    rows.sort(
        key=lambda row: (-float(row["native_activity_score"]), str(row["sequence"]))
    )
    if len(rows) < final_count:
        raise RuntimeError(
            f"PepGAN produced only {len(rows)} unique valid sequences; "
            f"{final_count} are required."
        )
    for rank, row in enumerate(rows, start=1):
        row["native_rank"] = rank
        row["native_selected"] = rank <= final_count
    return rows


def _apply_source_patch(destination: Path, patch_path: Path) -> None:
    """Apply a patch without discovering an unrelated parent Git repository."""

    environment = os.environ.copy()
    environment["GIT_CEILING_DIRECTORIES"] = str(destination.parent.resolve())
    command = (
        "git",
        "apply",
        "--unidiff-zero",
        "--whitespace=nowarn",
        str(patch_path.resolve()),
    )
    subprocess.run(
        (*command[:2], "--check", *command[2:]),
        cwd=destination,
        env=environment,
        check=True,
    )
    subprocess.run(
        command,
        cwd=destination,
        env=environment,
        check=True,
    )


def _validate_patched_source(source_root: Path) -> None:
    """Fail unless every required PepGAN compatibility change is present."""

    checks = (
        (
            source_root / "main.py",
            ("PEPGAN_SEED", "PEPGAN_TRAINING_GENERATE_NUM"),
            (),
        ),
        (
            source_root / "models" / "Pepgan" / "Pepgan.py",
            ("generator pretraining:", "PEPGAN_FINAL_GENERATE_NUM"),
            ("from utils.metrics.Bleu import Bleu",),
        ),
        (
            source_root / "models" / "Pepgan" / "PepganReward.py",
            ("PEPGAN_AMP_PREDICTOR_DIR",),
            ("from mpi4py import MPI", "/Users/andrejstucs"),
        ),
        (
            source_root / "utils" / "text_process.py",
            ("text.lower().split()",),
            ("import nltk", "nltk.word_tokenize"),
        ),
        (
            source_root / "utils" / "metrics" / "DocEmbSim.py",
            ("text = line.split()",),
            ("import nltk", "nltk.word_tokenize"),
        ),
    )
    for path, required_markers, forbidden_markers in checks:
        if not path.is_file():
            raise FileNotFoundError(f"Patched PepGAN source file is missing: {path}")
        text = path.read_text(encoding="utf-8")
        missing = [marker for marker in required_markers if marker not in text]
        forbidden = [marker for marker in forbidden_markers if marker in text]
        if missing or forbidden:
            raise RuntimeError(
                f"PepGAN compatibility patch validation failed for {path}: "
                f"missing={missing}, forbidden={forbidden}"
            )


def _prepare_source_copy(
    source_root: Path,
    destination: Path,
    patch_path: Path,
) -> None:
    if destination.exists():
        raise FileExistsError(f"PepGAN work source already exists: {destination}")

    def ignore(directory: str, names: list[str]) -> set[str]:
        ignored = {".git", "__pycache__"} & set(names)
        ignored.update(name for name in names if name.endswith((".pyc", ".pyo")))
        return ignored

    shutil.copytree(source_root, destination, ignore=ignore)
    _apply_source_patch(destination, patch_path)
    _validate_patched_source(destination)


def _read_generated_sequences(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"PepGAN final generation file is missing: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle]


def _score_activity(
    sequences: Sequence[str],
    *,
    predictor_dir: Path,
    batch_size: int,
) -> np.ndarray:
    if not sequences or batch_size < 1:
        raise ValueError("PepGAN scoring requires sequences and a positive batch size.")
    from keras.models import model_from_json

    model_stem = predictor_dir / "AMPcls-GRU256-64"
    with model_stem.with_suffix(".json").open("r", encoding="utf-8") as handle:
        model = model_from_json(handle.read())
    model.load_weights(str(model_stem.with_suffix(".h5")))
    token_to_index = {
        token: index for index, token in enumerate(PEPGAN_PREDICTOR_ALPHABET)
    }
    maximum_length = 56
    encoded = np.full(
        (len(sequences), maximum_length),
        token_to_index[" "],
        dtype=np.int32,
    )
    for row, sequence in enumerate(sequences):
        terminated = (sequence + "X")[:maximum_length]
        encoded[row, : len(terminated)] = [token_to_index[token] for token in terminated]
    predictions = np.asarray(model.predict(encoded, batch_size=batch_size, verbose=0))
    scores = predictions.reshape(len(sequences), -1)[:, 0]
    if not np.all(np.isfinite(scores)):
        raise RuntimeError("PepGAN activity predictor returned non-finite scores.")
    return scores.astype(np.float64)


def run_pepgan_pipeline(
    *,
    source_root: Path,
    expected_revision: str,
    patch_path: Path,
    output_dir: Path,
    raw_count: int,
    final_count: int,
    seed: int,
    pretrain_epochs: int,
    adversarial_epochs: int,
    training_generate_count: int,
    scoring_batch_size: int,
    minimum_length: int,
    maximum_length: int,
    native_reported_count: int,
    overwrite: bool,
) -> int:
    """Train the patched released PepGAN code and write its ranked cohort."""

    if raw_count < final_count or final_count < 1:
        raise ValueError("PepGAN raw_count must be at least final_count.")
    if pretrain_epochs < 1 or adversarial_epochs < 1:
        raise ValueError("PepGAN training epoch counts must be positive.")
    if training_generate_count < 1 or native_reported_count < 1:
        raise ValueError("PepGAN generation counts must be positive.")
    source_root = source_root.resolve()
    revision = _git_revision(source_root)
    if revision != expected_revision:
        raise ValueError(
            f"PepGAN source revision {revision} does not match "
            f"the configured revision {expected_revision}."
        )
    _require_clean_source(source_root)
    required_files = (
        source_root / "main.py",
        source_root / "data" / "amp.txt",
        source_root / "AMP_predictor" / "AMPcls-GRU256-64.json",
        source_root / "AMP_predictor" / "AMPcls-GRU256-64.h5",
        patch_path.resolve(),
    )
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required PepGAN asset is missing: {path}")

    output_dir = output_dir.resolve()
    work_dir = output_dir / "work"
    if work_dir.exists() and any(work_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"PepGAN work directory is not empty: {work_dir}")
        retry_index = 1
        while True:
            retry_dir = output_dir / f"work_retry_{retry_index}"
            if not retry_dir.exists():
                work_dir = retry_dir
                break
            retry_index += 1
    work_source = work_dir / "source"
    work_dir.mkdir(parents=True, exist_ok=True)
    _prepare_source_copy(source_root, work_source, patch_path.resolve())

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "PEPGAN_SEED": str(seed),
            "PEPGAN_PRETRAIN_EPOCHS": str(pretrain_epochs),
            "PEPGAN_ADVERSARIAL_EPOCHS": str(adversarial_epochs),
            "PEPGAN_TRAINING_GENERATE_NUM": str(training_generate_count),
            "PEPGAN_FINAL_GENERATE_NUM": str(raw_count),
            "PEPGAN_AMP_PREDICTOR_DIR": str(work_source / "AMP_predictor"),
        }
    )
    subprocess.run(
        (
            sys.executable,
            "main.py",
            "-g",
            "pepgan",
            "-t",
            "real",
            "-d",
            "data/amp.txt",
        ),
        cwd=work_source,
        env=environment,
        check=True,
    )

    generated_path = work_source / "save" / "final_sequences.txt"
    raw_sequences = _read_generated_sequences(generated_path)
    if len(raw_sequences) != raw_count:
        raise RuntimeError(
            f"PepGAN wrote {len(raw_sequences)} raw sequences; {raw_count} expected."
        )
    raw_rows, valid_unique = clean_pepgan_sequences(
        raw_sequences,
        minimum_length=minimum_length,
        maximum_length=maximum_length,
    )
    scores = _score_activity(
        valid_unique,
        predictor_dir=work_source / "AMP_predictor",
        batch_size=scoring_batch_size,
    )
    ranked = rank_pepgan_candidates(
        valid_unique,
        scores,
        final_count=final_count,
    )
    ranked_by_sequence = {str(row["sequence"]): row for row in ranked}
    for row in raw_rows:
        ranked_row = ranked_by_sequence.get(str(row["sequence"]))
        row["native_activity_score"] = (
            "" if ranked_row is None else ranked_row["native_activity_score"]
        )
        row["native_rank"] = "" if ranked_row is None else ranked_row["native_rank"]
        row["native_selected"] = bool(
            ranked_row is not None and ranked_row["native_selected"]
        )
    final_rows = ranked[:final_count]
    _write_csv(
        output_dir / "original_output.csv",
        raw_rows,
        (
            "generation_index",
            "raw_sequence",
            "sequence",
            "canonical",
            "length_in_range",
            "duplicate",
            "native_screened",
            "native_activity_score",
            "native_rank",
            "native_selected",
        ),
        overwrite=overwrite,
    )
    _write_csv(
        output_dir / "final_sequences.csv",
        ({"sequence": row["sequence"]} for row in final_rows),
        ("sequence",),
        overwrite=overwrite,
    )
    _write_csv(
        output_dir / "native_top_candidates.csv",
        final_rows[:native_reported_count],
        ("native_rank", "sequence", "native_activity_score", "native_selected"),
        overwrite=overwrite,
    )

    import keras
    import tensorflow as tf

    checkpoint_prefix = work_source / "save" / "pepgan_model.ckpt"
    _write_json(
        output_dir / "metadata.json",
        {
            "method": "PepGAN",
            "implementation_kind": (
                "method reproduction from pinned released source with a documented "
                "portability and observability patch"
            ),
            "native_final_definition": (
                "Unique canonical generated sequences ranked by the released "
                "PepGAN AMP activity predictor."
            ),
            "source_root": str(source_root),
            "source_revision": revision,
            "compatibility_patch": str(patch_path.resolve()),
            "compatibility_patch_sha256": _sha256(patch_path.resolve()),
            "training_data_sha256": _sha256(source_root / "data" / "amp.txt"),
            "activity_predictor_json_sha256": _sha256(
                source_root / "AMP_predictor" / "AMPcls-GRU256-64.json"
            ),
            "activity_predictor_weights_sha256": _sha256(
                source_root / "AMP_predictor" / "AMPcls-GRU256-64.h5"
            ),
            "raw_count": len(raw_sequences),
            "valid_unique_count": len(valid_unique),
            "final_count": len(final_rows),
            "native_reported_count": native_reported_count,
            "seed": seed,
            "training": {
                "pretrain_epochs": pretrain_epochs,
                "adversarial_epochs": adversarial_epochs,
                "training_generate_count": training_generate_count,
            },
            "generation": {
                "minimum_length": minimum_length,
                "maximum_length": maximum_length,
                "scoring_batch_size": scoring_batch_size,
            },
            "checkpoint_prefix": str(checkpoint_prefix),
            "checkpoint_sha256": _checkpoint_digest(checkpoint_prefix),
            "common_evaluation_applied_during_generation": False,
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "tensorflow": tf.__version__,
                "keras": keras.__version__,
            },
        },
        overwrite=overwrite,
    )
    return len(final_rows)


__all__ = [
    "clean_pepgan_sequences",
    "rank_pepgan_candidates",
    "run_pepgan_pipeline",
]
