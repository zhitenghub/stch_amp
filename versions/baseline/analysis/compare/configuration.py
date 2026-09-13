"""Configuration and path helpers for pipeline comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


def load_comparison_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    """Load a comparison config and return its resolved project root."""

    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("Comparison config must contain a JSON object.")
    raw_root = config.get("project_root", ".")
    if not isinstance(raw_root, str) or not raw_root.strip():
        raise ValueError("project_root must be a non-empty path string.")
    root = Path(raw_root)
    project_root = (
        root.resolve()
        if root.is_absolute()
        else (config_path.parent / root).resolve()
    )
    return config, project_root


def require_mapping(value: object, name: str) -> Mapping[str, Any]:
    """Return one mapping or fail with configuration context."""

    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object.")
    return value


def resolve_project_path(project_root: Path, value: object, name: str) -> Path:
    """Resolve a configured path against the comparison project root."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty path string.")
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def write_json(path: Path, payload: Mapping[str, object], *, overwrite: bool) -> None:
    """Write UTF-8 JSON without silently replacing an existing result."""

    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


__all__ = [
    "load_comparison_config",
    "require_mapping",
    "resolve_project_path",
    "write_json",
]

