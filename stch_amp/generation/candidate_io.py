"""Compact result tables and cache-backed loading of full candidate records."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Sequence

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .candidate_selection import CandidateSelection
    from ..vae.tchebycheff import TchebycheffConfig


SPECIES = ("Escherichia coli", "Pseudomonas aeruginosa", "Staphylococcus aureus")
ALIASES = {
    "mic_ec_um": "MIC_uM_Escherichia coli",
    "mic_pa_um": "MIC_uM_Pseudomonas aeruginosa",
    "mic_sa_um": "MIC_uM_Staphylococcus aureus",
    "pref_group": "tchebycheff_preference_index",
    "stch_score": "tchebycheff_score",
    "mean_stch_score": "mean_tchebycheff_score",
}
CANDIDATE_COLUMNS = (
    "sequence", "length", "mic_ec_um", "mic_pa_um", "mic_sa_um", "hc50_um",
    "pref_group", "F1", "F2", "stch_score", "mean_stch_score",
)
FEEDBACK_COLUMNS = (*CANDIDATE_COLUMNS, "feedback_source", "source_cycle")
FINAL_COLUMNS = tuple(name for name in CANDIDATE_COLUMNS if name not in {"pref_group", "stch_score"})


def atomic_json(path: Path, payload: Mapping[str, object]) -> None:
    """Commit a progress record without exposing partially written JSON."""
    from ..config_io import to_jsonable
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(to_jsonable(payload), handle, indent=2, allow_nan=False)
    os.replace(temporary, path)


def mean_stch_scores(objectives: np.ndarray, config: TchebycheffConfig) -> np.ndarray:
    """Return each candidate's mean smooth loss over all configured preferences."""
    values = np.asarray(objectives, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("Candidate objectives must be finite with shape [N, 2].")
    scaled = np.asarray(config.preference_vectors)[None, :, :] * (
        values[:, None, :] - np.asarray(config.ideal_point)
    ) / config.smooth_temperature
    scores = config.smooth_temperature * np.logaddexp(scaled[:, :, 0], scaled[:, :, 1])
    scores += config.augmentation_weight * config.smooth_temperature * scaled.sum(axis=2)
    return scores.mean(axis=1)


def compact_frame(
    sequences: Sequence[str], objectives: np.ndarray,
    records: Sequence[Mapping[str, object]], config: TchebycheffConfig,
    *, preferences: np.ndarray | None = None, scores: np.ndarray | None = None,
    feedback: bool = False,
) -> pd.DataFrame:
    """Build an 11/13-column iterative table, or a 9-column unguided final table."""
    values = np.asarray(objectives, dtype=np.float64)
    if len(sequences) != len(records) or values.shape != (len(sequences), 2):
        raise ValueError("Sequences, objective rows and prediction records must align.")
    data = {"sequence": list(sequences), "length": [len(s) for s in sequences]}
    for short, species in zip(("mic_ec_um", "mic_pa_um", "mic_sa_um"), SPECIES):
        predictions = []
        for record in records:
            nested = record.get("mic_um_by_species", {})
            predictions.append(float(nested[species] if species in nested else record[f"MIC_uM_{species}"]))
        data[short] = predictions
    data["hc50_um"] = [float(row["hc50_um"]) for row in records]
    data["F1"], data["F2"] = values[:, 0], values[:, 1]
    data["mean_stch_score"] = mean_stch_scores(values, config)
    columns = FINAL_COLUMNS
    if preferences is not None:
        if scores is None or np.shape(preferences) != (len(sequences),) or np.shape(scores) != (len(sequences),):
            raise ValueError("Preference labels and STCH scores must align with sequences.")
        data["pref_group"], data["stch_score"] = preferences, scores
        columns = CANDIDATE_COLUMNS
    if feedback:
        data["feedback_source"] = [row["feedback_source"] for row in records]
        data["source_cycle"] = [int(row["source_cycle"]) for row in records]
        columns = FEEDBACK_COLUMNS
    frame = pd.DataFrame(data, columns=columns)
    numeric = frame.select_dtypes(include="number").to_numpy()
    if not np.isfinite(numeric).all() or (frame[["mic_ec_um", "mic_pa_um", "mic_sa_um", "hc50_um"]] <= 0).any().any():
        raise ValueError("Exported candidate predictions must be finite and concentrations positive.")
    return frame


def write_compact_selection(
    path: Path, selection: CandidateSelection, config: TchebycheffConfig,
    *, feedback: bool = False,
) -> None:
    """Write a compact selection without overwriting an existing result."""
    frame = compact_frame(selection.sequences, selection.objectives, selection.records, config,
                          preferences=selection.preference_indices, scores=selection.scores, feedback=feedback)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, mode="x")


def cached_records(cache_path: Path, sequences: Sequence[str], evaluator_key: str | None = None) -> dict[str, dict]:
    """Read complete predictions without opening the cache in writable mode."""
    result = {}
    with closing(sqlite3.connect(f"{cache_path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        if evaluator_key is None:
            keys = connection.execute("SELECT DISTINCT evaluator_key FROM predictions").fetchall()
            if len(keys) != 1:
                raise ValueError(f"Expected one unambiguous prediction namespace in {cache_path}")
            evaluator_key = keys[0][0]
        unique = list(dict.fromkeys(sequences))
        for start in range(0, len(unique), 500):
            chunk = unique[start:start + 500]
            rows = connection.execute(
                "SELECT sequence,payload FROM predictions WHERE evaluator_key=? AND sequence IN ("
                + ",".join("?" for _ in chunk) + ")", (evaluator_key, *chunk),
            ).fetchall()
            result.update((sequence, json.loads(payload)) for sequence, payload in rows)
    missing = set(sequences).difference(result)
    if missing:
        raise ValueError(f"Missing {len(missing)} cached predictions in {cache_path}")
    return result


def read_candidate_frame(path: Path, *, cache_path: Path | None = None, evaluator_key: str | None = None) -> pd.DataFrame:
    """Normalize old/new columns; hydrate compact tables from their frozen cache."""
    frame = pd.read_csv(path)
    if "pref_group" not in frame:
        return frame
    frame = frame.rename(columns=ALIASES)
    if frame.empty:
        return frame
    if cache_path is None:
        experiment = next((parent for parent in path.resolve().parents
                           if (parent / "intermediate/resolved_config.json").is_file()), None)
        if experiment is None:
            raise FileNotFoundError(f"Cannot locate the experiment snapshot for {path}")
        config = json.loads((experiment / "intermediate/resolved_config.json").read_text(encoding="utf-8"))
        configured = str(config["pipeline"]["prediction_cache"]).replace("${AMP_OUTPUT_ROOT}", str(experiment))
        cache_path = Path(configured)
        if not cache_path.is_absolute():
            from ..config_io import load_config
            _, base = load_config(experiment / "intermediate/resolved_config.json")
            cache_path = base / cache_path
    predictions = cached_records(cache_path, frame.sequence.tolist(), evaluator_key)
    from ..gen_iter import _flatten_record
    rows = []
    for row in frame.to_dict("records"):
        record = _flatten_record(predictions[row["sequence"]])
        for key in ("F1", "F2"):
            if not np.isclose(float(record[key]), float(row[key]), rtol=1e-9, atol=1e-12):
                raise ValueError(f"Cached {key} differs from {path}: {row['sequence']}")
        record.update(row)
        if path.parent.name.startswith("cycle_"):
            cycle = int(path.parent.name.removeprefix("cycle_"))
            record.setdefault("source_cycle", cycle)
            record["feedback_cycle"] = cycle
        rows.append(record)
    return pd.DataFrame(rows)


def load_run_summary(experiment: Path) -> dict:
    """Resolve compact per-cycle references while accepting legacy inline summaries."""
    path = experiment / "generation/run_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    cycles = []
    for item in summary["cycles"]:
        if "summary_path" not in item:
            cycles.append(item)
            continue
        cycle_path = experiment / "intermediate/cycles" / f"cycle_{int(item['cycle']):03d}" / "summary.json"
        cycle = json.loads(cycle_path.read_text(encoding="utf-8"))
        if cycle.get("status") != "complete" or cycle["cycle"] != item["cycle"]:
            raise ValueError(f"Incomplete or inconsistent cycle summary: {cycle_path}")
        cycles.append(cycle)
    summary["cycles"] = cycles
    return summary
