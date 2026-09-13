"""Measure generated-sequence novelty relative to configured AMP references."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rapidfuzz
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from amp_iterative_gen.versions.baseline.analysis.compare.results.physicochemical.analysis.run import (
    load_dbaasp_sequences,
    load_real_amp_sequences,
)


METHOD_ORDER = (
    "OurMethod",
    "MOFormer",
    "PepZOO",
    "SoftPrompt-MCLAMP",
    "HydrAMP",
    "PepGAN",
    "PepCVAE",
    "BasicCVAE",
    "LSTM",
    "Random",
)
METHOD_COLOURS = {
    "OurMethod": "#0072B2",
    "MOFormer": "#AA4499",
    "PepZOO": "#EE7733",
    "SoftPrompt-MCLAMP": "#E69F00",
    "HydrAMP": "#56B4E9",
    "PepGAN": "#009E73",
    "PepCVAE": "#D55E00",
    "BasicCVAE": "#CC79A7",
    "LSTM": "#F0E442",
    "Random": "#767676",
}
METHOD_LABELS = {
    "OurMethod": "STCH-AMP",
    "SoftPrompt-MCLAMP": "SoftPrompt-\nMCLAMP",
}
NOVELTY_COLUMNS = (
    "method",
    "sequence",
    "exact_reference_match",
    "nearest_reference_sequence",
    "nearest_similarity_pct",
    "nearest_edit_distance",
    "normalized_edit_distance",
)

REFERENCE_KINDS = ("ampsphere", "dbaasp", "real_amp")
SUMMARY_COLUMNS = (
    "method",
    "n_input",
    "n_unique",
    "duplicate_rate_pct",
    "exact_match_rate_pct",
    "close_nonexact_rate_pct",
    "median_similarity_pct",
    "iqr_similarity_pct",
    "median_edit_distance",
)
PAIRWISE_SUMMARY_COLUMNS = (
    "method",
    "comparison",
    "n_pairs",
    "median_similarity_pct",
    "iqr_similarity_pct",
)
KMER_SUMMARY_COLUMNS = (
    "method",
    "kmer_length",
    "n_unique_generated_kmers",
    "n_novel_generated_kmers",
    "novel_kmer_rate_pct",
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[7]


def _resolve(root: Path, raw_path: object) -> Path:
    path = Path(str(raw_path))
    return path if path.is_absolute() else root / path


def _figure_method_order(config: Mapping[str, object]) -> Tuple[str, ...]:
    """Return configured methods that should appear in novelty figures."""

    method_configs = [dict(config["our_method"])]
    method_configs.extend(dict(item) for item in config["baselines"])
    visibility: Dict[str, bool] = {}
    for method_config in method_configs:
        method = str(method_config["method"])
        show_in_figures = method_config.get("show_in_figures", True)
        if not isinstance(show_in_figures, bool):
            raise ValueError(f"{method}.show_in_figures must be a boolean.")
        visibility[method] = show_in_figures
    if set(visibility) != set(METHOD_ORDER) or len(visibility) != len(METHOD_ORDER):
        raise ValueError("Configured methods do not match the novelty methods.")
    visible_methods = tuple(method for method in METHOD_ORDER if visibility[method])
    if not visible_methods:
        raise ValueError("At least one method must be enabled for figures.")
    return visible_methods


def _read_csv(path: Path) -> Tuple[Tuple[str, ...], List[Dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file does not exist: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {path}")
        return tuple(reader.fieldnames), list(reader)


def _read_sequences(path: Path, *, column: str) -> List[str]:
    fieldnames, rows = _read_csv(path)
    if column not in fieldnames:
        raise ValueError(f"{path} is missing required column {column!r}.")
    sequences = [str(row[column]).strip().upper() for row in rows]
    if not sequences or any(not sequence for sequence in sequences):
        raise ValueError(f"{path} contains an empty sequence.")
    return list(dict.fromkeys(sequences))


def _load_reference_sequences(
    config: Mapping[str, object],
    *,
    root: Path,
    reference_kind: str,
) -> Tuple[str, List[str], Dict[str, object]]:
    """Load one configured reference cohort and record its source metadata."""

    if reference_kind == "ampsphere":
        reference_config = dict(config["reference"])
        reference_path = _resolve(root, reference_config["path"])
        sequences = _read_sequences(
            reference_path,
            column=str(reference_config["sequence_column"]),
        )
        return "AMPSphere", sequences, {
            "label": "AMPSphere",
            "path": str(reference_path.relative_to(root)),
            "n_sequences": len(sequences),
            "sha256": _sha256(reference_path),
        }

    physics_config_path = _resolve(root, config["physicochemical_config_path"])
    if not physics_config_path.is_file():
        raise FileNotFoundError(
            "Physicochemical reference configuration does not exist: "
            f"{physics_config_path}"
        )
    with physics_config_path.open("r", encoding="utf-8") as handle:
        physics_config = json.load(handle)

    if reference_kind == "real_amp":
        sequences, source_reports = load_real_amp_sequences(physics_config, root=root)
        real_amp_config = dict(physics_config["real_amp"])
        return "real-AMP", sequences, {
            "label": "real-AMP",
            "config_path": str(physics_config_path.relative_to(root)),
            "config_sha256": _sha256(physics_config_path),
            "n_sequences": len(sequences),
            "filters": {
                "minimum_length": int(real_amp_config["minimum_length"]),
                "maximum_length": int(real_amp_config["maximum_length"]),
                "uppercase_only": True,
                "canonical_amino_acids_only": True,
                "cross_source_sequence_deduplication": True,
            },
            "sources": source_reports,
        }

    if reference_kind == "dbaasp":
        real_amp_config = dict(physics_config["real_amp"])
        sources = [
            dict(source)
            for source in real_amp_config["sources"]
            if str(source["name"]) == "DBAASP"
        ]
        if len(sources) != 1:
            raise ValueError(
                "The physicochemical real-AMP configuration must contain exactly "
                "one DBAASP source."
            )
        source = sources[0]
        if str(source["format"]) != "dbaasp_json":
            raise ValueError("The configured DBAASP source must use dbaasp_json format.")
        source_path = _resolve(root, source["path"])
        sequences, filter_report = load_dbaasp_sequences(
            source_path,
            sequence_field=str(source["sequence_field"]),
            minimum_length=int(real_amp_config["minimum_length"]),
            maximum_length=int(real_amp_config["maximum_length"]),
        )
        return "DBAASP", sequences, {
            "label": "DBAASP",
            "config_path": str(physics_config_path.relative_to(root)),
            "config_sha256": _sha256(physics_config_path),
            "path": str(source_path.relative_to(root)),
            "sha256": _sha256(source_path),
            "n_sequences": len(sequences),
            "filters": {
                "minimum_length": int(real_amp_config["minimum_length"]),
                "maximum_length": int(real_amp_config["maximum_length"]),
                "uppercase_only": True,
                "canonical_amino_acids_only": True,
                "unmodified_termini_only": True,
                "unbonded_linear_peptides_only": True,
            },
            "filter_report": filter_report,
        }

    raise ValueError(
        "reference_kind must be one of "
        f"{REFERENCE_KINDS}; received {reference_kind!r}."
    )


def _load_candidates(
    config: Mapping[str, object],
    *,
    root: Path,
    experiment: str,
) -> List[Dict[str, str]]:
    count = int(config["comparison_count"])
    sources: List[Tuple[str, Path, str]] = []
    our_method = dict(config["our_method"])
    sources.append(
        (
            str(our_method["method"]),
            _resolve(
                root,
                str(our_method["path_template"]).format(experiment=experiment),
            ),
            str(our_method["ranking_column"]),
        )
    )
    for baseline in config["baselines"]:
        baseline_config = dict(baseline)
        sources.append(
            (
                str(baseline_config["method"]),
                _resolve(root, baseline_config["path"]),
                "",
            )
        )

    methods = [source[0] for source in sources]
    if set(methods) != set(METHOD_ORDER) or len(methods) != len(METHOD_ORDER):
        raise ValueError(
            "Candidate methods do not match the fixed novelty order; "
            f"found={methods}."
        )

    candidates: List[Dict[str, str]] = []
    for method, path, ranking_column in sources:
        fieldnames, rows = _read_csv(path)
        if "sequence" not in fieldnames:
            raise ValueError(f"{path} is missing required column 'sequence'.")
        if ranking_column:
            if ranking_column not in fieldnames:
                raise ValueError(
                    f"{path} is missing ranking column {ranking_column!r}."
                )
            try:
                rows.sort(key=lambda row: float(row[ranking_column]))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{path} contains a non-numeric {ranking_column!r} value."
                ) from error
        if len(rows) < count:
            raise ValueError(f"{method} supplies {len(rows)} candidates; {count} required.")
        candidates.extend(
            {
                "method": method,
                "sequence": str(row["sequence"]).strip().upper(),
            }
            for row in rows[:count]
        )
    if any(not row["sequence"] for row in candidates):
        raise ValueError("Candidate sequences must not be empty.")
    return candidates


def _nearest_matches(
    sequences: Sequence[str],
    reference_sequences: Sequence[str],
    *,
    batch_size: int,
    workers: int,
) -> Dict[str, Dict[str, object]]:
    if batch_size < 1 or workers < 1:
        raise ValueError("similarity batch_size and workers must be positive.")
    unique_sequences = list(dict.fromkeys(sequences))
    reference_array = list(reference_sequences)
    results: Dict[str, Dict[str, object]] = {}
    for start in range(0, len(unique_sequences), batch_size):
        batch = unique_sequences[start : start + batch_size]
        scores = process.cdist(
            batch,
            reference_array,
            scorer=Levenshtein.normalized_similarity,
            dtype=np.float32,
            workers=workers,
        )
        closest_indices = np.argmax(scores, axis=1)
        for sequence, reference_index, score in zip(
            batch,
            closest_indices,
            scores[np.arange(len(batch)), closest_indices],
        ):
            nearest_sequence = reference_array[int(reference_index)]
            edit_distance = Levenshtein.distance(sequence, nearest_sequence)
            normalized_distance = edit_distance / max(len(sequence), len(nearest_sequence))
            results[sequence] = {
                "nearest_reference_sequence": nearest_sequence,
                "nearest_similarity_pct": float(score * 100.0),
                "nearest_edit_distance": int(edit_distance),
                "normalized_edit_distance": float(normalized_distance),
            }
    return results


def calculate_novelty(
    candidates: Sequence[Mapping[str, str]],
    reference_sequences: Sequence[str],
    *,
    batch_size: int,
    workers: int,
) -> List[Dict[str, object]]:
    """Return nearest-neighbour results for each candidate and reference cohort."""

    reference = list(dict.fromkeys(reference_sequences))
    if not reference:
        raise ValueError("The reference sequence set must not be empty.")
    sequences = [str(row["sequence"]).strip().upper() for row in candidates]
    matches = _nearest_matches(
        sequences,
        reference,
        batch_size=batch_size,
        workers=workers,
    )
    reference_set = set(reference)
    return [
        {
            "method": str(row["method"]),
            "sequence": sequence,
            "exact_reference_match": sequence in reference_set,
            **matches[sequence],
        }
        for row, sequence in zip(candidates, sequences)
    ]


def summarize_novelty(
    novelty_rows: Iterable[Mapping[str, object]],
    *,
    close_similarity_pct: float,
) -> List[Dict[str, object]]:
    """Summarize reference-relative novelty by fixed generation-method order."""

    grouped: Dict[str, List[Mapping[str, object]]] = {method: [] for method in METHOD_ORDER}
    for row in novelty_rows:
        method = str(row["method"])
        if method not in grouped:
            raise ValueError(f"Unexpected novelty method: {method!r}.")
        grouped[method].append(row)

    summaries: List[Dict[str, object]] = []
    for method in METHOD_ORDER:
        rows = grouped[method]
        if not rows:
            raise ValueError(f"No novelty rows were supplied for {method}.")
        similarities = np.asarray(
            [float(row["nearest_similarity_pct"]) for row in rows],
            dtype=np.float64,
        )
        distances = np.asarray(
            [int(row["nearest_edit_distance"]) for row in rows],
            dtype=np.float64,
        )
        exact = np.asarray(
            [bool(row["exact_reference_match"]) for row in rows],
            dtype=bool,
        )
        first_quartile, third_quartile = np.quantile(similarities, [0.25, 0.75])
        summaries.append(
            {
                "method": method,
                "n_input": len(rows),
                "n_unique": len({str(row["sequence"]) for row in rows}),
                "duplicate_rate_pct": (1.0 - len({str(row["sequence"]) for row in rows}) / len(rows)) * 100.0,
                "exact_match_rate_pct": float(np.mean(exact) * 100.0),
                "close_nonexact_rate_pct": float(
                    np.mean((similarities >= close_similarity_pct) & ~exact) * 100.0
                ),
                "median_similarity_pct": float(np.median(similarities)),
                "iqr_similarity_pct": float(third_quartile - first_quartile),
                "median_edit_distance": float(np.median(distances)),
            }
        )
    return summaries


def _sample_distinct_pair_indices(
    size: int,
    count: int,
    *,
    generator: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    if size < 2:
        raise ValueError("Pairwise similarity requires at least two sequences.")
    first = generator.integers(0, size, size=count)
    second = generator.integers(0, size - 1, size=count)
    second += second >= first
    return first, second


def _sample_similarity(
    left: Sequence[str],
    right: Sequence[str],
    *,
    count: int,
    generator: np.random.Generator,
    exclude_same_index: bool,
) -> List[float]:
    if count < 1:
        raise ValueError("pairwise_samples must be positive.")
    if exclude_same_index:
        left_indices, right_indices = _sample_distinct_pair_indices(
            len(left),
            count,
            generator=generator,
        )
    else:
        if not left or not right:
            raise ValueError("Cross-set similarity requires non-empty sequence sets.")
        left_indices = generator.integers(0, len(left), size=count)
        right_indices = generator.integers(0, len(right), size=count)
    return [
        float(Levenshtein.normalized_similarity(left[left_index], right[right_index]) * 100.0)
        for left_index, right_index in zip(left_indices, right_indices)
    ]


def calculate_pairwise_similarity(
    candidates: Sequence[Mapping[str, str]],
    reference_sequences: Sequence[str],
    *,
    pairwise_samples: int,
    random_seed: int,
) -> Dict[str, List[float]]:
    """Sample global-edit similarities within and across generated AMP sets."""

    grouped = {
        method: [str(row["sequence"]).strip().upper() for row in candidates if row["method"] == method]
        for method in METHOD_ORDER
    }
    reference = list(dict.fromkeys(reference_sequences))
    generator = np.random.default_rng(random_seed)
    values: Dict[str, List[float]] = {
        "reference internal": _sample_similarity(
            reference,
            reference,
            count=pairwise_samples,
            generator=generator,
            exclude_same_index=True,
        )
    }
    for method in METHOD_ORDER:
        sequences = grouped[method]
        if len(sequences) < 2:
            raise ValueError(f"{method} supplies fewer than two generated sequences.")
        values[f"{method}: generated internal"] = _sample_similarity(
            sequences,
            sequences,
            count=pairwise_samples,
            generator=generator,
            exclude_same_index=True,
        )
        values[f"{method}: generated vs reference"] = _sample_similarity(
            sequences,
            reference,
            count=pairwise_samples,
            generator=generator,
            exclude_same_index=False,
        )
    return values


def summarize_pairwise_similarity(
    values: Mapping[str, Sequence[float]],
    *,
    reference_label: str,
) -> List[Dict[str, object]]:
    """Summarize sampled global-edit similarities for reporting."""

    summary_rows: List[Dict[str, object]] = []
    comparison_labels = (
        ("generated internal", "Generated–generated"),
        ("generated vs reference", f"Generated–{reference_label}"),
    )
    for method in METHOD_ORDER:
        for suffix, label in comparison_labels:
            similarities = np.asarray(values[f"{method}: {suffix}"], dtype=np.float64)
            first_quartile, third_quartile = np.quantile(similarities, [0.25, 0.75])
            summary_rows.append(
                {
                    "method": method,
                    "comparison": label,
                    "n_pairs": len(similarities),
                    "median_similarity_pct": float(np.median(similarities)),
                    "iqr_similarity_pct": float(third_quartile - first_quartile),
                }
            )
    reference_similarities = np.asarray(values["reference internal"], dtype=np.float64)
    first_quartile, third_quartile = np.quantile(reference_similarities, [0.25, 0.75])
    summary_rows.append(
        {
            "method": reference_label,
            "comparison": f"{reference_label}–{reference_label}",
            "n_pairs": len(reference_similarities),
            "median_similarity_pct": float(np.median(reference_similarities)),
            "iqr_similarity_pct": float(third_quartile - first_quartile),
        }
    )
    return summary_rows


def _unique_kmers(sequences: Sequence[str], *, length: int) -> set[str]:
    if length < 1:
        raise ValueError("k-mer length must be positive.")
    return {
        sequence[start : start + length]
        for sequence in sequences
        for start in range(max(0, len(sequence) - length + 1))
    }


def calculate_kmer_novelty(
    candidates: Sequence[Mapping[str, str]],
    reference_sequences: Sequence[str],
    *,
    kmer_lengths: Sequence[int],
) -> List[Dict[str, object]]:
    """Calculate reference-relative unique k-mer novelty for each method."""

    summaries: List[Dict[str, object]] = []
    for length in kmer_lengths:
        reference_kmers = _unique_kmers(reference_sequences, length=length)
        for method in METHOD_ORDER:
            generated_kmers = _unique_kmers(
                [str(row["sequence"]).strip().upper() for row in candidates if row["method"] == method],
                length=length,
            )
            if not generated_kmers:
                raise ValueError(f"{method} has no {length}-mers to evaluate.")
            novel_kmers = generated_kmers - reference_kmers
            summaries.append(
                {
                    "method": method,
                    "kmer_length": length,
                    "n_unique_generated_kmers": len(generated_kmers),
                    "n_novel_generated_kmers": len(novel_kmers),
                    "novel_kmer_rate_pct": len(novel_kmers) / len(generated_kmers) * 100.0,
                }
            )
    return summaries


def _write_csv_atomic(
    path: Path,
    *,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary_path.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _style_axis(axis: plt.Axes) -> None:
    axis.grid(False)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["bottom"].set_linewidth(0.5)
    axis.spines["left"].set_linewidth(0.5)
    axis.tick_params(axis="both", which="major", length=2.5, width=0.5)


def _method_labels(method_order: Sequence[str]) -> List[str]:
    return [METHOD_LABELS.get(method, method) for method in method_order]


def _emphasize_stch_amp_tick_labels(
    axis: plt.Axes,
    method_order: Sequence[str],
) -> None:
    """Highlight the STCH-AMP tick without changing the other method labels."""

    for tick_label, method in zip(axis.get_xticklabels(), method_order):
        if method == "OurMethod":
            tick_label.set_color(METHOD_COLOURS[method])
            tick_label.set_fontweight("bold")


def _write_figures(
    novelty_rows: Sequence[Mapping[str, object]],
    *,
    pairwise_values: Mapping[str, Sequence[float]],
    kmer_summaries: Sequence[Mapping[str, object]] | None,
    output_dir: Path,
    method_order: Sequence[str],
    reference_label: str,
    filename_prefix: str,
) -> Tuple[Path, ...]:
    output_dir.mkdir(parents=True, exist_ok=True)
    novelty_pdf = output_dir / f"{filename_prefix}novelty.pdf"
    novelty_png = output_dir / f"{filename_prefix}novelty.png"
    pairwise_pdf = output_dir / f"{filename_prefix}pairwise_similarity.pdf"
    pairwise_png = output_dir / f"{filename_prefix}pairwise_similarity.png"
    figure_style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    with plt.rc_context(figure_style):
        figure, axis = plt.subplots(figsize=(7.2, 3.4))
        novelty_values_by_method = [
            [
                100.0 - float(row["nearest_similarity_pct"])
                for row in novelty_rows
                if row["method"] == method
            ]
            for method in method_order
        ]
        violinplot = axis.violinplot(
            novelty_values_by_method,
            showextrema=False,
            showmedians=False,
            widths=0.82,
        )
        medians = []
        for body, method, values in zip(
            violinplot["bodies"],
            method_order,
            novelty_values_by_method,
        ):
            body.set_facecolor(METHOD_COLOURS[method])
            body.set_alpha(1.0 if method == "OurMethod" else 0.62)
            body.set_edgecolor("#404040")
            body.set_linewidth(0.5)
            medians.append(float(np.median(values)))
        axis.scatter(
            np.arange(1, len(method_order) + 1),
            medians,
            color="#303030",
            edgecolor="white",
            linewidth=0.55,
            s=18,
            zorder=3,
            label="Median",
        )
        lower_limit = max(
            0.0,
            math.floor(min(map(min, novelty_values_by_method)) / 10.0) * 10.0 - 5.0,
        )
        upper_limit = math.ceil(max(map(max, novelty_values_by_method)) / 10.0) * 10.0 + 5.0
        axis.set_ylim(lower_limit, upper_limit)
        axis.set_yticks(np.arange(lower_limit, upper_limit + 0.1, 10.0))
        axis.set_ylabel("Novelty (%)")
        axis.set_xticks(np.arange(1, len(method_order) + 1))
        axis.set_xticklabels(_method_labels(method_order), rotation=35, ha="right")
        _emphasize_stch_amp_tick_labels(axis, method_order)
        axis.legend(frameon=False, fontsize=6.0, loc="upper right")
        _style_axis(axis)
        figure.subplots_adjust(left=0.11, right=0.99, bottom=0.27, top=0.98)
        figure.savefig(novelty_pdf, format="pdf", facecolor="white")
        figure.savefig(novelty_png, format="png", dpi=450, facecolor="white")
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(7.2, 3.4))
        positions = np.arange(len(method_order))
        reference_similarities = np.asarray(
            pairwise_values["reference internal"],
            dtype=np.float64,
        )
        reference_first_quartile, reference_median, reference_third_quartile = np.quantile(
            reference_similarities,
            [0.25, 0.5, 0.75],
        )
        axis.axhspan(
            reference_first_quartile,
            reference_third_quartile,
            color="#D9D9D9",
            alpha=0.72,
            zorder=0,
        )
        axis.axhline(reference_median, color="#6E6E6E", linewidth=0.8, zorder=1)
        upper_values = [reference_third_quartile]
        for position, method in zip(positions, method_order):
            internal = np.asarray(
                pairwise_values[f"{method}: generated internal"],
                dtype=np.float64,
            )
            cross_reference = np.asarray(
                pairwise_values[f"{method}: generated vs reference"],
                dtype=np.float64,
            )
            for values, offset, marker, filled in (
                (internal, -0.14, "o", True),
                (cross_reference, 0.14, "s", False),
            ):
                first_quartile, median, third_quartile = np.quantile(values, [0.25, 0.5, 0.75])
                upper_values.append(third_quartile)
                colour = METHOD_COLOURS[method] if filled else "#303030"
                axis.errorbar(
                    position + offset,
                    median,
                    yerr=[[median - first_quartile], [third_quartile - median]],
                    fmt=marker,
                    color=colour,
                    markerfacecolor=colour if filled else "white",
                    markeredgecolor=colour,
                    markersize=5.3 if method == "OurMethod" else 4.2,
                    elinewidth=0.8,
                    capsize=2.0,
                    zorder=3,
                )
        upper_limit = math.ceil((max(upper_values) + 5.0) / 5.0) * 5.0
        axis.set_xlim(-0.55, len(method_order) - 0.45)
        axis.set_ylim(0.0, upper_limit)
        axis.set_ylabel("Global similarity (%)")
        axis.set_xticks(positions)
        axis.set_xticklabels(_method_labels(method_order), rotation=35, ha="right")
        _emphasize_stch_amp_tick_labels(axis, method_order)
        axis.legend(
            handles=(
                Line2D([], [], marker="o", color="#303030", linestyle="None", label="Gen–Gen"),
                Line2D(
                    [],
                    [],
                    marker="s",
                    markerfacecolor="white",
                    markeredgecolor="#303030",
                    color="#303030",
                    linestyle="None",
                    label=f"Gen–{reference_label}",
                ),
                Patch(
                    facecolor="#D9D9D9",
                    edgecolor="none",
                    label=f"{reference_label}–{reference_label} IQR",
                ),
            ),
            frameon=False,
            fontsize=6.0,
            loc="upper right",
        )
        _style_axis(axis)
        figure.subplots_adjust(left=0.10, right=0.99, bottom=0.27, top=0.98)
        figure.savefig(pairwise_pdf, format="pdf", facecolor="white")
        figure.savefig(pairwise_png, format="png", dpi=450, facecolor="white")
        plt.close(figure)

        if kmer_summaries is None:
            return novelty_pdf, novelty_png, pairwise_pdf, pairwise_png

        kmer_pdf = output_dir / f"{filename_prefix}kmer_novelty.pdf"
        kmer_png = output_dir / f"{filename_prefix}kmer_novelty.png"
        figure, axis = plt.subplots(figsize=(7.2, 3.4))
        kmer_lengths = sorted({int(row["kmer_length"]) for row in kmer_summaries})
        positions = np.arange(len(method_order))
        width = 0.62 / len(kmer_lengths)
        for index, length in enumerate(kmer_lengths):
            rates = [
                float(
                    next(
                        row["novel_kmer_rate_pct"]
                        for row in kmer_summaries
                        if row["method"] == method and int(row["kmer_length"]) == length
                    )
                )
                for method in method_order
            ]
            offset = (index - (len(kmer_lengths) - 1) / 2.0) * width
            axis.bar(
                positions + offset,
                rates,
                width=width,
                color=("#66C2A5", "#FC8D62")[index % 2],
                edgecolor="#404040",
                linewidth=0.4,
                label=f"{length}-mer",
            )
        axis.set_ylim(0.0, 100.0)
        axis.set_ylabel("Novel k-mers (%)")
        axis.set_xticks(positions)
        axis.set_xticklabels(_method_labels(method_order), rotation=35, ha="right")
        _emphasize_stch_amp_tick_labels(axis, method_order)
        axis.legend(frameon=False, loc="lower right")
        _style_axis(axis)
        figure.subplots_adjust(left=0.10, right=0.99, bottom=0.27, top=0.98)
        figure.savefig(kmer_pdf, format="pdf", facecolor="white")
        figure.savefig(kmer_png, format="png", dpi=450, facecolor="white")
        plt.close(figure)
    return (
        novelty_pdf,
        novelty_png,
        pairwise_pdf,
        pairwise_png,
        kmer_pdf,
        kmer_png,
    )


def run_analysis(
    *,
    config_path: Path,
    experiment: str,
    overwrite: bool,
    reference_kind: str = "ampsphere",
) -> Tuple[Path, ...]:
    """Write reference-relative novelty tables and figures for one experiment."""

    root = _project_root()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    figure_method_order = _figure_method_order(config)
    output_dir = root / "versions/baseline/analysis/compare" / "results" / "sequence_novelty" / "output" / experiment
    figure_dir = root / "versions/baseline/analysis/compare" / "results" / "sequence_novelty" / "figures" / experiment
    if reference_kind not in REFERENCE_KINDS:
        raise ValueError(f"reference_kind must be one of {REFERENCE_KINDS}.")
    filename_prefix = "" if reference_kind == "ampsphere" else f"{reference_kind}_"
    output_prefix = "" if reference_kind == "ampsphere" else f"{reference_kind}_"
    expected_paths = [
        output_dir / f"{output_prefix}novelty.csv",
        output_dir / f"{output_prefix}summary.csv",
        output_dir / f"{output_prefix}pairwise_summary.csv",
        output_dir / f"{output_prefix}run.json",
        figure_dir / f"{filename_prefix}novelty.pdf",
        figure_dir / f"{filename_prefix}novelty.png",
        figure_dir / f"{filename_prefix}pairwise_similarity.pdf",
        figure_dir / f"{filename_prefix}pairwise_similarity.png",
    ]
    if reference_kind == "ampsphere":
        expected_paths.extend(
            (
                output_dir / "kmer_summary.csv",
                figure_dir / "kmer_novelty.pdf",
                figure_dir / "kmer_novelty.png",
            )
        )
    existing = [path for path in expected_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Novelty outputs already exist; use --overwrite to replace: "
            + ", ".join(str(path) for path in existing)
        )

    reference_label, reference_sequences, reference_metadata = _load_reference_sequences(
        config,
        root=root,
        reference_kind=reference_kind,
    )
    candidates = _load_candidates(config, root=root, experiment=experiment)
    similarity_config = dict(config["similarity"])
    novelty_rows = calculate_novelty(
        candidates,
        reference_sequences,
        batch_size=int(similarity_config["batch_size"]),
        workers=int(similarity_config["workers"]),
    )
    summaries = summarize_novelty(
        novelty_rows,
        close_similarity_pct=float(similarity_config["close_similarity_pct"]),
    )
    secondary_figure_config = dict(config["secondary_figures"])
    pairwise_values = calculate_pairwise_similarity(
        candidates,
        reference_sequences,
        pairwise_samples=int(secondary_figure_config["pairwise_samples"]),
        random_seed=int(secondary_figure_config["random_seed"]),
    )
    pairwise_summaries = summarize_pairwise_similarity(
        pairwise_values,
        reference_label=reference_label,
    )
    kmer_summaries = None
    if reference_kind == "ampsphere":
        kmer_summaries = calculate_kmer_novelty(
            candidates,
            reference_sequences,
            kmer_lengths=tuple(
                int(length) for length in secondary_figure_config["kmer_lengths"]
            ),
        )
    _write_csv_atomic(
        output_dir / f"{output_prefix}novelty.csv",
        fieldnames=NOVELTY_COLUMNS,
        rows=novelty_rows,
    )
    _write_csv_atomic(
        output_dir / f"{output_prefix}summary.csv",
        fieldnames=SUMMARY_COLUMNS,
        rows=summaries,
    )
    _write_csv_atomic(
        output_dir / f"{output_prefix}pairwise_summary.csv",
        fieldnames=PAIRWISE_SUMMARY_COLUMNS,
        rows=pairwise_summaries,
    )
    if kmer_summaries is not None:
        _write_csv_atomic(
            output_dir / "kmer_summary.csv",
            fieldnames=KMER_SUMMARY_COLUMNS,
            rows=kmer_summaries,
        )
    figure_paths = _write_figures(
        novelty_rows,
        pairwise_values=pairwise_values,
        kmer_summaries=kmer_summaries,
        output_dir=figure_dir,
        method_order=figure_method_order,
        reference_label=reference_label,
        filename_prefix=filename_prefix,
    )
    _write_json_atomic(
        output_dir / f"{output_prefix}run.json",
        {
            "experiment": experiment,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "reference_kind": reference_kind,
            "reference": reference_metadata,
            "comparison_count_per_method": int(config["comparison_count"]),
            "similarity": similarity_config,
            "secondary_figures": secondary_figure_config,
            "figure_methods": list(figure_method_order),
            "software": {
                "python": platform.python_version(),
                "rapidfuzz": rapidfuzz.__version__,
                "matplotlib": matplotlib.__version__,
                "numpy": np.__version__,
            },
        },
    )
    table_paths = tuple(expected_paths[:4])
    return table_paths + figure_paths


def _parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--experiment")
    parser.add_argument("--reference", choices=REFERENCE_KINDS, default="ampsphere")
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.experiment and re.fullmatch(r"experiment_[0-9]+", arguments.experiment) is None:
        parser.error("--experiment must have the form experiment_NN.")
    return arguments


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    with arguments.config.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    experiment = arguments.experiment or str(config["default_experiment"])
    output_paths = run_analysis(
        config_path=arguments.config.resolve(),
        experiment=experiment,
        overwrite=bool(arguments.overwrite),
        reference_kind=str(arguments.reference),
    )
    for path in output_paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
