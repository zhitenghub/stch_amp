"""Tests for explicit HMAMP inference and reproduction availability reporting."""

from __future__ import annotations

import zipfile

from versions.baseline.analysis.compare.methods.hmamp.generator.check_assets import (
    REQUIRED_INFERENCE_MEMBERS,
    REQUIRED_REPRODUCTION_MEMBERS,
    audit_archive,
)


def test_hmamp_audit_reports_missing_assets(tmp_path) -> None:
    archive = tmp_path / "hmamp.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("HMAMP-main-main/README.md", "test")

    status = audit_archive(archive)

    assert status["status"] == "missing_source_assets"
    assert status["included_in_numeric_comparison"] is False
    assert status["missing_inference_members"] == list(REQUIRED_INFERENCE_MEMBERS)
    assert status["missing_reproduction_members"] == list(
        REQUIRED_REPRODUCTION_MEMBERS
    )


def test_hmamp_audit_allows_retraining_without_official_checkpoint(tmp_path) -> None:
    archive = tmp_path / "hmamp.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for member in REQUIRED_REPRODUCTION_MEMBERS:
            handle.writestr(member, "test")

    status = audit_archive(archive)

    assert status["status"] == "reproduction_ready"
    assert status["included_in_numeric_comparison"] is True
    assert status["official_inference_status"] == "unavailable_missing_assets"
    assert status["missing_reproduction_members"] == []
