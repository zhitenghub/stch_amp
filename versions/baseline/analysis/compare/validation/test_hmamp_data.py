"""Tests for deterministic reconstruction of the released HMAMP data."""

from __future__ import annotations

import json
import zipfile

from versions.baseline.analysis.compare.methods.hmamp.generator.alphabet import HMAMP_TRAINING_ALPHABET
from versions.baseline.analysis.compare.methods.hmamp.generator.data import ARCHIVE_MEMBERS, prepare_hmamp_data


def _token_lines(prefix: str, count: int) -> str:
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    lines = []
    for index in range(count):
        suffix = alphabet[index % len(alphabet)]
        sequence = f"{prefix}{suffix}"
        lines.append(" ".join(sequence))
    return "\n".join(lines)


def test_prepare_hmamp_data_uses_paper_split_sizes(tmp_path) -> None:
    archive = tmp_path / "hmamp.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        damp = "B B\n" + _token_lines("AAA", 8868)
        handle.writestr(ARCHIVE_MEMBERS["damp"], damp)
        handle.writestr(ARCHIVE_MEMBERS["dmic"], _token_lines("CCC", 6083))
        handle.writestr(ARCHIVE_MEMBERS["dhemo"], _token_lines("DDD", 552))

    prepared = prepare_hmamp_data(
        archive,
        tmp_path / "prepared",
        seed=0,
        overwrite=False,
    )

    assert prepared.damp_count == 8869
    assert prepared.dmic_counts == (3651, 1216, 1216)
    assert prepared.dhemo_counts == (332, 110, 110)
    metadata = json.loads(prepared.metadata.read_text(encoding="utf-8"))
    assert metadata["split_seed"] == 0
    assert metadata["training_alphabet"] == HMAMP_TRAINING_ALPHABET
    assert prepared.damp.read_text(encoding="utf-8").splitlines()[0] == "BB"


def test_prepare_hmamp_data_is_deterministic(tmp_path) -> None:
    archive = tmp_path / "hmamp.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(ARCHIVE_MEMBERS["damp"], _token_lines("AAA", 8869))
        handle.writestr(ARCHIVE_MEMBERS["dmic"], _token_lines("CCC", 6083))
        handle.writestr(ARCHIVE_MEMBERS["dhemo"], _token_lines("DDD", 552))

    first = prepare_hmamp_data(
        archive,
        tmp_path / "first",
        seed=17,
        overwrite=False,
    )
    second = prepare_hmamp_data(
        archive,
        tmp_path / "second",
        seed=17,
        overwrite=False,
    )

    assert first.dmic_train.read_text(
        encoding="utf-8"
    ) == second.dmic_train.read_text(encoding="utf-8")
    assert first.dhemo_test.read_text(
        encoding="utf-8"
    ) == second.dhemo_test.read_text(encoding="utf-8")
