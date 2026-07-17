"""Lazy exports for optional AMP property predictors.

The predictors depend on different machine-learning stacks.  Keeping imports
lazy allows configuration and CLI discovery to work even when a particular
external model environment is not installed; constructing that predictor then
fails explicitly with its asset/dependency error.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "HemoPI2AssetsError": (".hemopi2", "HemoPI2AssetsError"),
    "HemoPI2Error": (".hemopi2", "HemoPI2Error"),
    "HemoPI2ExecutionError": (".hemopi2", "HemoPI2ExecutionError"),
    "HemoPI2Prediction": (".hemopi2", "HemoPI2Prediction"),
    "HemoPI2Predictor": (".hemopi2", "HemoPI2Predictor"),
    "ToxinPred3AssetsError": (".toxinpred3", "ToxinPred3AssetsError"),
    "ToxinPred3Error": (".toxinpred3", "ToxinPred3Error"),
    "ToxinPred3ExecutionError": (".toxinpred3", "ToxinPred3ExecutionError"),
    "ToxinPred3InvalidSequenceError": (
        ".toxinpred3",
        "ToxinPred3InvalidSequenceError",
    ),
    "ToxinPred3Prediction": (".toxinpred3", "ToxinPred3Prediction"),
    "ToxinPred3Predictor": (".toxinpred3", "ToxinPred3Predictor"),
    "InvalidPeptideSequenceError": (".solrnn", "InvalidPeptideSequenceError"),
    "SolRNNAssetsError": (".solrnn", "SolRNNAssetsError"),
    "SolRNNPrediction": (".solrnn", "SolRNNPrediction"),
    "SolRNNPredictor": (".solrnn", "SolRNNPredictor"),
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
