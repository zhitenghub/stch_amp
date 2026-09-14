"""Lazy exports for the frozen two-objective sequence predictor."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "DifferentiablePropertyPredictor": (
        ".property_model",
        "DifferentiablePropertyPredictor",
    ),
    "PropertyPrediction": (".property_model", "PropertyPrediction"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
