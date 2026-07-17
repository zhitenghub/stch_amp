from __future__ import annotations

import json

import pytest

from amp_iterative_gen.config_io import load_config, resolve_path


def test_project_root_is_resolved_relative_to_config_file(tmp_path):
    project = tmp_path / "project"
    config_dir = project / "configs" / "full_repro"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "example.json"
    config_path.write_text(
        json.dumps({"project_root": "../..", "data": {"path": "data/input.csv"}}),
        encoding="utf-8",
    )

    config, base_dir = load_config(config_path)

    assert config["project_root"] == "../.."
    assert base_dir == project.resolve()
    assert resolve_path(base_dir, config["data"]["path"]) == (
        project / "data" / "input.csv"
    ).resolve()


def test_config_without_project_root_keeps_legacy_resolution(tmp_path):
    config_path = tmp_path / "example.json"
    config_path.write_text("{}", encoding="utf-8")

    _, base_dir = load_config(config_path)

    assert base_dir == tmp_path.resolve()


@pytest.mark.parametrize("value", ["", "   ", 3])
def test_invalid_explicit_project_root_is_rejected(tmp_path, value):
    config_path = tmp_path / "example.json"
    config_path.write_text(json.dumps({"project_root": value}), encoding="utf-8")

    with pytest.raises(ValueError, match="project_root"):
        load_config(config_path)
