from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


OUTPUT_ROOT_VARIABLE = "${AMP_OUTPUT_ROOT}"


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    project_root = config.get("project_root")
    if project_root is None:
        base_dir = config_path.parent
    elif not isinstance(project_root, str) or not project_root.strip():
        raise ValueError("project_root must be a non-empty path string when provided.")
    else:
        root_path = Path(project_root)
        base_dir = (
            root_path.resolve()
            if root_path.is_absolute()
            else (config_path.parent / root_path).resolve()
        )
    return config, base_dir


def resolve_path(base_dir: Path, value: str | Path) -> Path:
    raw_path = os.fspath(value)
    if raw_path == OUTPUT_ROOT_VARIABLE or raw_path.startswith(
        f"{OUTPUT_ROOT_VARIABLE}/"
    ):
        output_root = os.environ.get("AMP_OUTPUT_ROOT")
        if not output_root:
            raise ValueError(
                "AMP_OUTPUT_ROOT must be set when a configured path starts with "
                f"{OUTPUT_ROOT_VARIABLE}. Use run.sh or run_stage.sh."
            )
        raw_path = raw_path.replace(OUTPUT_ROOT_VARIABLE, output_root, 1)
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()
