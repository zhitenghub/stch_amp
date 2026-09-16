"""Tests for PepGAN output cleaning and native activity ranking."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from versions.baseline.analysis.compare.methods.pepgan.generator.pipeline import (
    _apply_source_patch,
    _validate_patched_source,
    clean_pepgan_sequences,
    rank_pepgan_candidates,
)


def test_apply_source_patch_ignores_an_unrelated_parent_repository(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    source_root = repository / "ignored" / "work" / "source"
    source_root.mkdir(parents=True)
    subprocess.run(("git", "init", "-q", str(repository)), check=True)
    (repository / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    (source_root / "target.txt").write_text("old\n", encoding="utf-8")
    patch_path = tmp_path / "source.patch"
    patch_path.write_text(
        "diff --git a/target.txt b/target.txt\n"
        "--- a/target.txt\n"
        "+++ b/target.txt\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n",
        encoding="utf-8",
    )

    _apply_source_patch(source_root, patch_path)

    assert (source_root / "target.txt").read_text(encoding="utf-8") == "new\n"


def _write_minimal_patched_source(source_root: Path) -> None:
    files = {
        "main.py": "PEPGAN_SEED PEPGAN_TRAINING_GENERATE_NUM\n",
        "models/Pepgan/Pepgan.py": (
            "generator pretraining: PEPGAN_FINAL_GENERATE_NUM\n"
        ),
        "models/Pepgan/PepganReward.py": "PEPGAN_AMP_PREDICTOR_DIR\n",
        "utils/text_process.py": "text.lower().split()\n",
        "utils/metrics/DocEmbSim.py": "text = line.split()\n",
    }
    for relative_path, content in files.items():
        path = source_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def test_validate_patched_source_rejects_a_remaining_mpi_import(
    tmp_path: Path,
) -> None:
    _write_minimal_patched_source(tmp_path)
    reward_path = tmp_path / "models" / "Pepgan" / "PepganReward.py"
    reward_path.write_text(
        "PEPGAN_AMP_PREDICTOR_DIR\nfrom mpi4py import MPI\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="from mpi4py import MPI"):
        _validate_patched_source(tmp_path)


def test_clean_pepgan_sequences_removes_spacing_and_duplicates() -> None:
    rows, screened = clean_pepgan_sequences(
        ["a c d e b b", "ACDE", "ACDX", "AA"],
        minimum_length=4,
        maximum_length=6,
    )

    assert screened == ["ACDE"]
    assert rows[0]["sequence"] == "ACDE"
    assert rows[1]["duplicate"] is True
    assert rows[2]["canonical"] is False
    assert rows[3]["length_in_range"] is False


def test_rank_pepgan_candidates_uses_activity_and_stable_ties() -> None:
    ranked = rank_pepgan_candidates(
        ["VVVV", "AAAA", "CCCC"],
        [0.8, 0.9, 0.9],
        final_count=2,
    )

    assert [row["sequence"] for row in ranked] == ["AAAA", "CCCC", "VVVV"]
    assert [row["native_rank"] for row in ranked] == [1, 2, 3]
    assert [row["native_selected"] for row in ranked] == [True, True, False]


def test_rank_pepgan_candidates_rejects_an_undersized_final_set() -> None:
    with pytest.raises(RuntimeError, match="only 1 unique valid"):
        rank_pepgan_candidates(["ACDE"], [0.9], final_count=2)
