"""Sequence-aligned APEX scoring, with explicit MIC units and preference provenance."""

from __future__ import annotations

import numpy as np
import pandas as pd


STRAINS = (
    "A. baumannii ATCC 19606", "E. coli ATCC 11775", "E. coli AIC221",
    "E. coli AIC222", "K. pneumoniae ATCC 13883", "P. aeruginosa PA01",
    "P. aeruginosa PA14", "S. aureus ATCC 12600",
    "S. aureus (ATCC BAA-1556) - MRSA",
    "vancomycin-resistant E. faecalis ATCC 700802",
    "vancomycin-resistant E. faecium ATCC 700221",
)
MIC_COLUMNS = tuple(f"APEX_MIC_uM::{strain}" for strain in STRAINS)
GROUPS = {"EC": (1, 2, 3), "SA": (7, 8), "PA": (5, 6)}
TARGET_COLUMNS = tuple(f"{name}_worst_MIC_uM" for name in GROUPS)
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


def valid_sequence(sequence: str, max_length: int) -> bool:
    """Check exact canonical alphabet and supported length without repairing input."""
    return 1 <= len(sequence) <= max_length and not set(sequence) - AMINO_ACIDS


def align_predictions(inputs: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Validate full 11-strain coverage and join by sequence, never by row position."""
    if "sequence" not in inputs or "sequence" not in predictions:
        raise ValueError("APEX input and output must contain sequence")
    if inputs.sequence.duplicated().any() or predictions.sequence.duplicated().any():
        raise ValueError("APEX input and output must contain unique sequences")
    if set(inputs.sequence) != set(predictions.sequence):
        raise ValueError("APEX output sequence set does not match its input")
    values = predictions.loc[:, MIC_COLUMNS].apply(pd.to_numeric, errors="raise")
    if not np.all(np.isfinite(values.to_numpy()) & (values.to_numpy() > 0)):
        raise ValueError("All 11 APEX MIC values must be finite and positive (uM)")
    scored = predictions.loc[:, ["sequence"]].copy()
    scored[list(MIC_COLUMNS)] = values
    result = inputs.merge(scored, on="sequence", validate="one_to_one", how="left")
    for name, indices in GROUPS.items():
        result[f"{name}_worst_MIC_uM"] = result[
            [MIC_COLUMNS[index] for index in indices]
        ].max(axis=1)
    return result


def fit_scale(frame: pd.DataFrame, settings: dict) -> dict[str, list[float]]:
    """Fit unclipped log10-MIC scaling from current candidate Q10/Q90 by default."""
    logs = np.log10(frame.loc[:, TARGET_COLUMNS].to_numpy(dtype=float))
    if not len(logs) or not np.isfinite(logs).all():
        raise ValueError("Cannot fit a MIC scale to an empty or invalid cohort")
    low, high = np.quantile(logs, settings["quantiles"], axis=0)
    width = np.maximum(high - low, settings["minimum_log_scale"])
    return {"origin": low.tolist(), "width": width.tolist()}


def rank_candidates(
    frame: pd.DataFrame, settings: dict, scale: dict[str, list[float]],
    *, score_column: str = "apex_stch_score",
) -> pd.DataFrame:
    """Rank three worst-strain MIC objectives by smooth weighted Tchebycheff.

    The ideal is zero after subtracting the fitted Q10 origin. Values are not
    clipped: improvements below Q10 and deteriorations above Q90 remain visible.
    Scores using different scales must not be compared across cycles.
    """
    weights = np.asarray(settings["weights"], dtype=float)
    temperature = float(settings["smooth_temperature"])
    origin = np.asarray(scale["origin"], dtype=float)
    width = np.asarray(scale["width"], dtype=float)
    if (weights.shape != (3,) or not np.isfinite(weights).all()
            or np.any(weights <= 0) or not np.isclose(weights.sum(), 1)):
        raise ValueError("Three positive weights summing to one are required")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("STCH smooth_temperature must be positive")
    if (origin.shape != (3,) or width.shape != (3,)
            or not np.isfinite(origin).all() or not np.isfinite(width).all()
            or np.any(width <= 0)):
        raise ValueError("Invalid STCH scale")
    result = frame.copy()
    values = result.loc[:, TARGET_COLUMNS].to_numpy(dtype=float)
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("MIC values must be finite and positive")
    normalized = (np.log10(values) - origin) / width
    scaled = normalized * weights / temperature
    maxima = scaled.max(axis=1)
    result[score_column] = temperature * (
        maxima + np.log(np.exp(scaled - maxima[:, None]).sum(axis=1))
    )
    return result.sort_values([score_column, "sequence"], kind="stable").reset_index(drop=True)


def sample_history(
    archive: pd.DataFrame, current: pd.DataFrame, *, count: int, seed: int,
) -> pd.DataFrame:
    """Uniformly sample previous feedback, excluding current exact duplicates."""
    if count < 0:
        raise ValueError("History count cannot be negative")
    available = archive.loc[~archive.sequence.isin(current.sequence)].drop_duplicates("sequence")
    return available.sample(n=min(count, len(available)), random_state=seed).reset_index(drop=True)


def mic_summary(frame: pd.DataFrame) -> dict[str, object]:
    """Summarize predicted MIC distributions, never measured activity."""
    result: dict[str, object] = {"count": len(frame)}
    for column in TARGET_COLUMNS:
        values = frame[column].to_numpy(dtype=float)
        result[column] = {
            "median": float(np.median(values)),
            "q10": float(np.quantile(values, 0.1)),
            "fraction_le_32": float(np.mean(values <= 32)),
        }
    return result
