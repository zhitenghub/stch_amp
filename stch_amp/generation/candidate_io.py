"""Compact result tables and cache-backed loading of full candidate records."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Sequence

import numpy as np
import pandas as pd

from ..config_io import file_digest
from ..sequence.fasta_utils import is_standard_sequence


BEST_CANDIDATES_PROTOCOL = "best_cycle_candidates_v1"


def export_best_candidates(
    output: Path, cycles: Path, best: Mapping[str, object] | None, *, expected_count: int = 10000,
) -> dict[str, object]:
    """Copy the selected cycle verbatim; commit provenance after both exports exist."""
    if not best:
        raise ValueError("No qualified best checkpoint; cannot export final candidates.")
    cycle = int(best["evaluation_cycle"] if "evaluation_cycle" in best else best["cycle"])
    source = (cycles / f"cycle_{cycle:03d}" / "candidates_10000.csv").resolve()
    rows = pd.read_csv(source, keep_default_na=False)
    if "sequence" not in rows or len(rows) != expected_count:
        raise ValueError(f"Best cycle must contain exactly {expected_count} candidates: {source}")
    sequences = rows["sequence"].tolist()
    if len(set(sequences)) != expected_count or not all(
        isinstance(seq, str) and is_standard_sequence(seq) and len(seq) <= 40 for seq in sequences
    ):
        raise ValueError("Best cycle candidates must be unique standard peptide sequences.")
    for kind in ("encoder", "decoder"):
        if file_digest(Path(str(best[kind]))) != best[f"{kind}_sha256"]:
            raise ValueError(f"Best checkpoint {kind} checksum mismatch.")
    destination = (output / "final_candidates.csv").resolve()
    fasta = (output / "final_candidates.fasta").resolve()
    fasta_bytes = "".join(f">candidate_{i:05d}\n{seq}\n" for i, seq in enumerate(sequences, 1)).encode()
    record = {
        "protocol": BEST_CANDIDATES_PROTOCOL, "evaluation_cycle": cycle,
        "weights_training_cycle": best.get("weights_training_cycle"),
        "candidate_source": str(source), "candidate_source_sha256": file_digest(source),
        "final_candidate_count": expected_count, "final_candidates_csv": str(destination),
        "final_candidates_csv_sha256": file_digest(source),
        "final_candidates_fasta": str(fasta), "final_candidates_fasta_sha256": sha256(fasta_bytes).hexdigest(),
        **{key: best[key] for key in ("encoder", "decoder", "encoder_sha256", "decoder_sha256")},
    }
    marker = output / "final_candidates.json"
    if marker.exists() and json.loads(marker.read_text()) != record:
        raise ValueError("Existing final candidate provenance differs from the selected best cycle.")
    # Validate every existing destination before writing anything.
    for path, digest in ((destination, record["final_candidates_csv_sha256"]),
                         (fasta, record["final_candidates_fasta_sha256"])):
        if path.exists() and file_digest(path) != digest:
            raise ValueError(f"Existing final candidate output differs: {path}")
    output.mkdir(parents=True, exist_ok=True)
    for path, data in ((destination, None), (fasta, fasta_bytes)):
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=output, delete=False) as handle:
                temporary = Path(handle.name)
                if data is not None:
                    handle.write(data)
            if data is None:
                shutil.copyfile(source, temporary)
            if file_digest(temporary) != record[f"final_candidates_{'csv' if data is None else 'fasta'}_sha256"]:
                raise ValueError("Candidate source changed during export.")
            os.replace(temporary, path)
    atomic_json(output / "best_checkpoint.json", {**best, **record})
    atomic_json(marker, record)
    return record


def validate_final_candidates(output: Path) -> dict[str, object]:
    """Verify the final cohort, resolving internal sources in the current experiment."""
    record = json.loads((output / "final_candidates.json").read_text())
    if record.get("protocol") != BEST_CANDIDATES_PROTOCOL:
        raise ValueError("Unsupported final candidate protocol.")
    best = json.loads((output / "best_checkpoint.json").read_text())
    for key in ("evaluation_cycle", "weights_training_cycle", "candidate_source", "encoder", "decoder",
                "encoder_sha256", "decoder_sha256"):
        if best.get(key) != record.get(key):
            raise ValueError(f"Final candidates differ from best checkpoint: {key}")
    source = Path(record["candidate_source"])
    saved_experiment = Path(record["final_candidates_csv"]).parent.parent
    if saved_experiment in source.parents:
        source = output.parent / source.relative_to(saved_experiment)
    paths = {"candidate_source": source,
             "final_candidates_csv": output / "final_candidates.csv",
             "final_candidates_fasta": output / "final_candidates.fasta"}
    for key, path in paths.items():
        if file_digest(path) != record[f"{key}_sha256"]:
            raise ValueError(f"Final candidate checksum mismatch: {path}")
    return record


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
    return (config.smooth_temperature * np.logaddexp(scaled[:, :, 0], scaled[:, :, 1])).mean(axis=1)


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
