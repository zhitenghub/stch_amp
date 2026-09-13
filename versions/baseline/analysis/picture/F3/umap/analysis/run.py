"""Visualize DBAASP or real-AMP reference sequences with SCTH-AMP in UMAP."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib import font_manager
from matplotlib.lines import Line2D

from amp_iterative_gen.versions.baseline.analysis.compare.results.physicochemical.analysis.run import (
    load_real_amp_sequences,
)

COORDINATE_COLUMNS = ("source", "sequence", "umap_1", "umap_2")
CANONICAL_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _project_root() -> Path:
    return Path(__file__).resolve().parents[7]


def _resolve(root: Path, raw_path: object) -> Path:
    path = Path(str(raw_path))
    return path if path.is_absolute() else root / path


def _read_csv(path: Path) -> Tuple[Tuple[str, ...], List[Dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file does not exist: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {path}")
        return tuple(reader.fieldnames), list(reader)


def _read_dbaasp_sequences(
    path: Path,
    *,
    sequence_field: str,
    minimum_length: int,
    maximum_length: int,
) -> Tuple[List[str], Dict[str, object]]:
    """Load canonical, unmodified linear sequences from a DBAASP snapshot."""

    if not path.is_file():
        raise FileNotFoundError(f"DBAASP JSON file does not exist: {path}")
    if minimum_length < 1 or maximum_length < minimum_length:
        raise ValueError("DBAASP length limits must satisfy 1 <= minimum_length <= maximum_length.")
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError(f"Expected a JSON list of DBAASP records in {path}.")

    accepted: List[str] = []
    rejected: Counter[str] = Counter()
    for record in records:
        raw_sequence = record.get(sequence_field)
        if not isinstance(raw_sequence, str) or not raw_sequence.strip():
            rejected["missing_sequence"] += 1
            continue
        sequence = raw_sequence.strip()
        if sequence != sequence.upper():
            rejected["non_uppercase_sequence"] += 1
            continue
        if not set(sequence).issubset(CANONICAL_AMINO_ACIDS):
            rejected["non_canonical_residue"] += 1
            continue
        if not minimum_length <= len(sequence) <= maximum_length:
            rejected["outside_length_range"] += 1
            continue
        if record.get("nterminal") is not None:
            rejected["nterminal_modification"] += 1
            continue
        if record.get("cterminal") is not None:
            rejected["cterminal_modification"] += 1
            continue
        if record.get("bonds") != []:
            rejected["bonded_or_invalid_bonds"] += 1
            continue
        accepted.append(sequence)

    sequences = list(dict.fromkeys(accepted))
    if not sequences:
        raise ValueError(f"No DBAASP sequences passed the configured filters in {path}.")
    report: Dict[str, object] = {
        "input_records": len(records),
        "accepted_records": len(accepted),
        "unique_sequences": len(sequences),
        "duplicate_records_removed": len(accepted) - len(sequences),
        "rejection_reasons": dict(sorted(rejected.items())),
    }
    return sequences, report


def _load_reference_sequences(
    config: Mapping[str, object],
    *,
    root: Path,
    reference_kind: str,
) -> Tuple[str, List[str], Dict[str, object]]:
    """Load one configured reference cohort for a joint UMAP embedding."""

    if reference_kind == "dbaasp":
        reference_config = dict(config["reference"])
        reference_path = _resolve(root, reference_config["path"])
        reference_label = str(reference_config["label"])
        sequences, filter_report = _read_dbaasp_sequences(
            reference_path,
            sequence_field=str(reference_config["sequence_field"]),
            minimum_length=int(reference_config["minimum_length"]),
            maximum_length=int(reference_config["maximum_length"]),
        )
        return reference_label, sequences, {
            "label": reference_label,
            "path": str(reference_path.relative_to(root)),
            "n_sequences": len(sequences),
            "sha256": _sha256(reference_path),
            "filters": {
                "sequence_field": str(reference_config["sequence_field"]),
                "minimum_length": int(reference_config["minimum_length"]),
                "maximum_length": int(reference_config["maximum_length"]),
                "uppercase_only": True,
                "canonical_amino_acids_only": True,
                "unmodified_termini_only": True,
                "unbonded_linear_peptides_only": True,
            },
            "filter_report": filter_report,
        }
    if reference_kind == "real_amp":
        real_amp_config_path = _resolve(root, config["real_amp_config_path"])
        if not real_amp_config_path.is_file():
            raise FileNotFoundError(
                f"real-AMP configuration does not exist: {real_amp_config_path}"
            )
        with real_amp_config_path.open("r", encoding="utf-8") as handle:
            real_amp_config = json.load(handle)
        sequences, source_reports = load_real_amp_sequences(real_amp_config, root=root)
        real_amp_settings = dict(real_amp_config["real_amp"])
        return "real-AMP", sequences, {
            "label": "real-AMP",
            "config_path": str(real_amp_config_path.relative_to(root)),
            "config_sha256": _sha256(real_amp_config_path),
            "n_sequences": len(sequences),
            "filters": {
                "minimum_length": int(real_amp_settings["minimum_length"]),
                "maximum_length": int(real_amp_settings["maximum_length"]),
                "uppercase_only": True,
                "canonical_amino_acids_only": True,
                "cross_source_sequence_deduplication": True,
            },
            "sources": source_reports,
        }
    raise ValueError(
        "reference_kind must be either 'dbaasp' or 'real_amp'; "
        f"received {reference_kind!r}."
    )


def _load_ourmethod_sequences(
    config: Mapping[str, object],
    *,
    root: Path,
    experiment: str,
) -> Tuple[Path, List[str]]:
    our_method_config = dict(config["our_method"])
    candidate_path = _resolve(
        root,
        str(our_method_config["path_template"]).format(experiment=experiment),
    )
    fieldnames, rows = _read_csv(candidate_path)
    sequence_column = str(our_method_config["sequence_column"])
    ranking_column = str(our_method_config["ranking_column"])
    for column in (sequence_column, ranking_column):
        if column not in fieldnames:
            raise ValueError(f"{candidate_path} is missing required column {column!r}.")
    try:
        rows.sort(key=lambda row: float(row[ranking_column]))
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{candidate_path} contains a non-numeric {ranking_column!r} value."
        ) from error
    count = int(config["comparison_count"])
    if len(rows) < count:
        raise ValueError(f"{candidate_path} supplies {len(rows)} candidates; {count} required.")
    sequences = [str(row[sequence_column]).strip().upper() for row in rows[:count]]
    if any(not sequence for sequence in sequences):
        raise ValueError(f"{candidate_path} contains an empty selected sequence.")
    if any(not set(sequence).issubset(CANONICAL_AMINO_ACIDS) for sequence in sequences):
        raise ValueError(f"{candidate_path} contains non-canonical amino-acid residues.")
    if len(set(sequences)) != len(sequences):
        raise ValueError("Selected OurMethod sequences must be unique.")
    return candidate_path, sequences


def _load_raw_dbaasp_cohorts(
    *,
    root: Path,
    experiment: str,
) -> Tuple[str, List[str], List[str], Dict[str, object], Dict[str, object]]:
    """Load the DBAASP and raw-output cohorts used by the 2-mer comparison."""

    if experiment != "experiment_16":
        raise ValueError("The matched raw-output UMAP is defined for experiment_16.")
    from amp_iterative_gen.versions.baseline.analysis.picture.figure_08_2mer_distribution_shift.plot import (
        DBAASP_RANDOM_SEED,
        EXPECTED_RAW_DECODER_COUNT,
        RAW_DBAASP_RANDOM_SEED,
        _load_candidate_and_real_amp_sequences,
        _load_dbaasp_reference,
        _load_raw_decoder_sequences,
        _sample_pairwise_length_matched,
        _sample_to_length_distribution,
    )

    selected_candidates, _ = _load_candidate_and_real_amp_sequences(root)
    dbaasp_sequences = _load_dbaasp_reference(root)
    raw_sequences = _load_raw_decoder_sequences(root)
    matched_reference, _ = _sample_pairwise_length_matched(
        dbaasp_sequences,
        selected_candidates,
        random_seed=DBAASP_RANDOM_SEED,
    )
    matched_raw = _sample_to_length_distribution(
        raw_sequences,
        matched_reference,
        random_seed=RAW_DBAASP_RANDOM_SEED,
    )
    if len(matched_reference) != len(matched_raw):
        raise ValueError("Raw UMAP cohorts must have equal sequence counts.")
    if Counter(map(len, matched_reference)) != Counter(map(len, matched_raw)):
        raise ValueError("Raw UMAP cohorts must have identical length distributions.")

    reference_metadata: Dict[str, object] = {
        "label": "DBAASP",
        "stage": "length-matched reference cohort",
        "n_available_after_filtering": len(dbaasp_sequences),
        "n_sequences": len(matched_reference),
        "length_matching_seed": DBAASP_RANDOM_SEED,
        "filter_scope": "11-40 aa canonical, unmodified, unbonded linear peptides",
    }
    candidate_metadata: Dict[str, object] = {
        "label": "SCTH-AMP",
        "stage": "cross-iteration raw Decoder outputs",
        "source_glob": (
            "versions/baseline/outputs/experiment_16/intermediate/cycles/"
            "cycle_*/proposal_batches/*.csv"
        ),
        "n_available": EXPECTED_RAW_DECODER_COUNT,
        "n_sequences": len(matched_raw),
        "length_matching_seed": RAW_DBAASP_RANDOM_SEED,
    }
    return (
        "DBAASP",
        matched_reference,
        matched_raw,
        reference_metadata,
        candidate_metadata,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _load_esm_model(checkpoint_path: Path, *, device_name: str, use_fp16: bool):
    try:
        import esm
        import torch
    except ImportError as error:
        raise RuntimeError(
            "UMAP dependencies are unavailable. Install analysis/requirements.txt in mic_hc50."
        ) from error
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"ESM-2 checkpoint does not exist: {checkpoint_path}")
    if not torch.cuda.is_available() or not device_name.startswith("cuda"):
        raise RuntimeError("A CUDA device is required for the fixed ESM-2 embedding workflow.")
    device = torch.device(device_name)
    model_data = torch.load(checkpoint_path, map_location="cpu")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Regression weights not found, predicting contacts will not produce correct results.",
        )
        model, alphabet = esm.pretrained.load_model_and_alphabet_core(
            checkpoint_path.stem,
            model_data,
        )
    del model_data
    model.eval().to(device)
    if use_fp16:
        model.half()
    return model, alphabet, torch, device


def _embed_sequences(
    sequences: Sequence[str],
    *,
    model: object,
    alphabet: object,
    torch: object,
    device: object,
    batch_size: int,
) -> np.ndarray:
    if batch_size < 1:
        raise ValueError("model.batch_size must be positive.")
    batch_converter = alphabet.get_batch_converter()
    num_layers = int(model.num_layers)
    embeddings: List[np.ndarray] = []
    for start in range(0, len(sequences), batch_size):
        batch = [(str(index), sequence) for index, sequence in enumerate(sequences[start : start + batch_size])]
        _, _, tokens = batch_converter(batch)
        tokens = tokens.to(device)
        with torch.inference_mode():
            results = model(tokens, repr_layers=[num_layers], return_contacts=False)
        representations = results["representations"][num_layers]
        for row_index, sequence in enumerate(sequences[start : start + batch_size]):
            residue_embedding = representations[row_index, 1 : len(sequence) + 1].mean(dim=0)
            embeddings.append(residue_embedding.float().cpu().numpy())
    return np.asarray(embeddings, dtype=np.float32)


def _joint_umap(
    embeddings: np.ndarray,
    *,
    pca_components: int,
    n_neighbors: int,
    min_dist: float,
    metric: str,
    random_seed: int,
) -> np.ndarray:
    try:
        from sklearn.decomposition import PCA
        import umap
    except ImportError as error:
        raise RuntimeError(
            "UMAP dependencies are unavailable. Install analysis/requirements.txt in mic_hc50."
        ) from error
    if embeddings.ndim != 2 or embeddings.shape[0] < 3:
        raise ValueError("Embeddings must have shape (n_sequences, n_features) with n_sequences >= 3.")
    if n_neighbors < 2 or n_neighbors >= embeddings.shape[0]:
        raise ValueError("UMAP n_neighbors must be between 2 and n_sequences - 1.")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("ESM-2 embedding contains a zero-norm sequence vector.")
    normalized_embeddings = embeddings / norms
    component_count = min(pca_components, normalized_embeddings.shape[0], normalized_embeddings.shape[1])
    pca = PCA(n_components=component_count, random_state=random_seed)
    principal_components = pca.fit_transform(normalized_embeddings)
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_seed,
        n_jobs=1,
    )
    return np.asarray(reducer.fit_transform(principal_components), dtype=np.float32)


def _write_figure(
    coordinates: np.ndarray,
    *,
    reference_count: int,
    reference_label: str,
    output_stem: Path,
    show_counts: bool = True,
    output_extensions: Sequence[str] = ("pdf", "png"),
    complete_frame: bool = False,
) -> Tuple[Path, ...]:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    output_paths = tuple(output_stem.with_suffix(f".{ext}") for ext in output_extensions)
    font_path = _project_root() / "Arial.ttf"
    if not font_path.is_file():
        raise FileNotFoundError(f"Required Arial font was not found: {font_path}")
    font_manager.fontManager.addfont(str(font_path))
    font_family = font_manager.FontProperties(fname=str(font_path)).get_name()
    if font_family != "Arial":
        raise ValueError(f"Expected Arial in {font_path}; found {font_family!r}.")
    figure_style = {
        "font.family": font_family,
        "font.sans-serif": [font_family],
        "font.size": 12.0,
        "axes.labelsize": 16.0,
        "xtick.labelsize": 12.0,
        "ytick.labelsize": 12.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    with plt.rc_context(figure_style):
        figure, axis = plt.subplots(figsize=(7.2, 4.6))
        reference_color = "#66B2E4"
        candidate_color = "#E96B86"
        reference_legend = (
            f"{reference_label} ({reference_count:,})"
            if show_counts
            else reference_label
        )
        candidate_count = len(coordinates) - reference_count
        candidate_legend = (
            f"SCTH-AMP ({candidate_count:,})" if show_counts else "SCTH-AMP"
        )

        point_sizes = np.full(len(coordinates), 5.0, dtype=np.float32)
        point_sizes[reference_count:] = 6.5
        point_colors = np.empty((len(coordinates), 4), dtype=np.float32)
        point_colors[:reference_count] = to_rgba(reference_color, alpha=0.38)
        point_colors[reference_count:] = to_rgba(candidate_color, alpha=0.58)
        draw_order = np.random.default_rng(2029).permutation(len(coordinates))
        axis.scatter(
            coordinates[draw_order, 0],
            coordinates[draw_order, 1],
            s=point_sizes[draw_order],
            color=point_colors[draw_order],
            edgecolors="none",
            linewidths=0.0,
            rasterized=True,
        )
        axis.set_xlabel("UMAP 1")
        axis.set_ylabel("UMAP 2")
        axis.set_xticks([])
        axis.set_yticks([])
        for name, spine in axis.spines.items():
            spine.set_visible(complete_frame or name in {"left", "bottom"})
            spine.set_color("black")
            spine.set_linewidth(1.5)
        legend_handles = (
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markersize=4.5,
                markerfacecolor=reference_color,
                markeredgecolor="none",
                label=reference_legend,
            ),
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markersize=4.5,
                markerfacecolor=candidate_color,
                markeredgecolor="none",
                label=candidate_legend,
            ),
        )
        legend = axis.legend(handles=legend_handles, frameon=False, loc="best")
        for text in legend.get_texts():
            if text.get_text().startswith(reference_label):
                text.set_color(reference_color)
            elif text.get_text().startswith("SCTH-AMP"):
                text.set_color(candidate_color)
                text.set_fontweight("bold")
        figure.subplots_adjust(left=0.12, right=0.99, bottom=0.12, top=0.99)
        for output_path in output_paths:
            figure.savefig(
                output_path,
                format=output_path.suffix.lstrip("."),
                facecolor="white",
                dpi=500,
            )
        plt.close(figure)
    return output_paths


def run_analysis(
    *,
    config_path: Path,
    experiment: str,
    overwrite: bool,
    reference_kind: str = "dbaasp",
    candidate_stage: str = "final",
) -> Tuple[Path, ...]:
    """Embed one configured reference cohort and SCTH-AMP in a joint UMAP space."""

    root = _project_root()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    output_dir = root / "versions/baseline/analysis/compare" / "results" / "umap" / "output" / experiment
    figure_dir = root / "versions/baseline/analysis/compare" / "results" / "umap" / "figures" / experiment
    if candidate_stage == "raw":
        if reference_kind != "dbaasp":
            raise ValueError("Raw-output UMAP currently requires --reference dbaasp.")
        output_prefix = "raw_dbaasp_"
        figure_stem = "dbaasp_raw_umap"
        figure_extensions = ("pdf", "tiff")
    elif candidate_stage == "final":
        output_prefix = "" if reference_kind == "dbaasp" else "real_amp_"
        figure_stem = "umap" if reference_kind == "dbaasp" else "real_amp_umap"
        figure_extensions = ("pdf", "png")
    else:
        raise ValueError(
            "candidate_stage must be either 'final' or 'raw'; "
            f"received {candidate_stage!r}."
        )
    figure_paths = tuple(
        figure_dir / f"{figure_stem}.{extension}"
        for extension in figure_extensions
    )
    expected_paths = (
        output_dir / f"{output_prefix}coordinates.csv",
        output_dir / f"{output_prefix}run.json",
        *figure_paths,
    )
    existing = [path for path in expected_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "UMAP outputs already exist; use --overwrite to replace: "
            + ", ".join(str(path) for path in existing)
        )

    if candidate_stage == "raw":
        (
            reference_label,
            reference_sequences,
            candidate_sequences,
            reference_metadata,
            candidate_metadata,
        ) = _load_raw_dbaasp_cohorts(root=root, experiment=experiment)
    else:
        (
            reference_label,
            reference_sequences,
            reference_metadata,
        ) = _load_reference_sequences(
            config,
            root=root,
            reference_kind=reference_kind,
        )
        candidate_path, candidate_sequences = _load_ourmethod_sequences(
            config,
            root=root,
            experiment=experiment,
        )
        candidate_metadata = {
            "label": "SCTH-AMP",
            "stage": "ranked final candidates",
            "path": str(candidate_path.relative_to(root)),
            "n_sequences": len(candidate_sequences),
            "sha256": _sha256(candidate_path),
        }
    model_config = dict(config["model"])
    checkpoint_path = _resolve(root, model_config["checkpoint"])
    model, alphabet, torch, device = _load_esm_model(
        checkpoint_path,
        device_name=str(model_config["device"]),
        use_fp16=bool(model_config["use_fp16"]),
    )
    sequences = reference_sequences + candidate_sequences
    embeddings = _embed_sequences(
        sequences,
        model=model,
        alphabet=alphabet,
        torch=torch,
        device=device,
        batch_size=int(model_config["batch_size"]),
    )
    del model
    torch.cuda.empty_cache()
    reduction_config = dict(config["reduction"])
    coordinates = _joint_umap(
        embeddings,
        pca_components=int(reduction_config["pca_components"]),
        n_neighbors=int(reduction_config["n_neighbors"]),
        min_dist=float(reduction_config["min_dist"]),
        metric=str(reduction_config["metric"]),
        random_seed=int(reduction_config["random_seed"]),
    )
    rows = [
        {
            "source": (
                f"{reference_label} reference"
                if index < len(reference_sequences)
                else "SCTH-AMP"
            ),
            "sequence": sequence,
            "umap_1": float(coordinate[0]),
            "umap_2": float(coordinate[1]),
        }
        for index, (sequence, coordinate) in enumerate(zip(sequences, coordinates))
    ]
    _write_csv_atomic(expected_paths[0], fieldnames=COORDINATE_COLUMNS, rows=rows)
    figure_paths = _write_figure(
        coordinates,
        reference_count=len(reference_sequences),
        reference_label=reference_label,
        output_stem=figure_dir / figure_stem,
        show_counts=candidate_stage != "raw",
        output_extensions=figure_extensions,
        complete_frame=candidate_stage == "raw",
    )
    import esm
    import umap

    _write_json_atomic(
        expected_paths[1],
        {
            "experiment": experiment,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "inputs": {
                "reference_kind": reference_kind,
                "reference": reference_metadata,
                "our_method": candidate_metadata,
            },
            "model": {
                **model_config,
                "checkpoint_sha256": _sha256(checkpoint_path),
            },
            "reduction": reduction_config,
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "fair_esm": esm.__version__,
                "umap_learn": umap.__version__,
            },
        },
    )
    return expected_paths[:2] + figure_paths


def _parse_arguments(
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--experiment")
    parser.add_argument(
        "--reference",
        choices=("dbaasp", "real_amp"),
        default="dbaasp",
    )
    parser.add_argument(
        "--candidate-stage",
        choices=("final", "raw"),
        default="final",
    )
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.experiment and re.fullmatch(r"experiment_[0-9]+", arguments.experiment) is None:
        parser.error("--experiment must have the form experiment_NN.")
    return arguments


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = _parse_arguments(argv)
    with arguments.config.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    experiment = arguments.experiment or str(config["default_experiment"])
    output_paths = run_analysis(
        config_path=arguments.config.resolve(),
        experiment=experiment,
        overwrite=bool(arguments.overwrite),
        reference_kind=str(arguments.reference),
        candidate_stage=str(arguments.candidate_stage),
    )
    for path in output_paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
