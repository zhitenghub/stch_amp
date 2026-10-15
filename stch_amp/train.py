from __future__ import annotations

import argparse
import csv
from collections import Counter
from hashlib import blake2b, sha256
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .config_io import (
    RESERVED_FINAL_SAMPLING_SEEDS,
    derive_generator_seeds,
    file_digest as _file_digest,
    load_config,
    read_json as _read_json,
    resolve_experiment_paths as _resolve_experiment_paths,
    resolve_path,
    write_json as _write_json,
)
from .reproducibility import configure_visible_gpus, set_global_determinism, training_strategy
from .sequence.fasta_utils import (
    encode_sequences,
    filter_by_length,
    read_sequence_csv,
)


PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR.parent
ACTIVITY_CONFIG = PROJECT_DIR / "configs/measured_activity.json"
_ACTIVITY_PILOT_SEEDS = RESERVED_FINAL_SAMPLING_SEEDS


def pretraining_stopping_callbacks(
    *, minimum_epochs: int, epochs: int, patience: int, min_delta: float,
    monitor: str = "val_loss",
) -> list[object]:
    """Delay stagnation monitoring but restore the best weights from all epochs."""
    from tensorflow import keras

    if epochs < 1 or not 0 <= minimum_epochs <= epochs:
        raise ValueError("training.minimum_epochs must be between zero and epochs.")
    if patience < 0 or not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("Early-stopping patience and finite min_delta must be non-negative.")
    if monitor not in {"val_loss", "val_residue_loss"}:
        raise ValueError("Checkpoint monitor must be val_loss or val_residue_loss.")

    class RestoreGlobalBest(keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            self.best_loss = math.inf
            self.best_weights = None

        def on_epoch_end(self, epoch, logs=None):
            if monitor not in (logs or {}):
                raise RuntimeError(f"Checkpoint metric {monitor} was not logged.")
            loss = float(logs[monitor])
            if math.isfinite(loss) and loss < self.best_loss:
                self.best_loss = loss
                self.best_weights = self.model.get_weights()

        def on_train_end(self, logs=None):
            if self.best_weights is not None:
                self.model.set_weights(self.best_weights)

    return [
        keras.callbacks.EarlyStopping(
            monitor=monitor, mode="min", patience=patience,
            min_delta=min_delta, start_from_epoch=minimum_epochs,
            restore_best_weights=False,
        ),
        RestoreGlobalBest(),
    ]


def exact_sequence_group_split(
    sequences: list[str],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Assign exact duplicates together using a stable sequence hash."""

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("training.validation_fraction must be in (0, 1).")
    if not sequences or not any(sequence != sequences[0] for sequence in sequences[1:]):
        raise ValueError("At least two distinct sequences are required for validation.")

    denominator = float(2**64)

    def score(sequence: str) -> float:
        payload = f"{seed}\0{sequence}".encode("utf-8")
        digest = blake2b(payload, digest_size=8).digest()
        return int.from_bytes(digest, "big") / denominator

    training: list[str] = []
    validation: list[str] = []
    for sequence in sequences:
        destination = validation if score(sequence) < validation_fraction else training
        destination.append(sequence)
    if not validation:
        selected = min(sequences, key=score)
        validation = [sequence for sequence in sequences if sequence == selected]
        training = [sequence for sequence in sequences if sequence != selected]
    elif not training:
        selected = max(sequences, key=score)
        training = [sequence for sequence in sequences if sequence == selected]
        validation = [sequence for sequence in sequences if sequence != selected]
    return training, validation


def _generation_source(context: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the explicit source experiment's settings and iteration-best weights."""
    if "source_dir" in context:
        directory = Path(context["source_dir"])
        source = _resolve_experiment_paths(_read_json(directory / "intermediate/reproducibility/input_configs/iterative_generation.json"), directory)
        checkpoint = _read_json(directory / "generation/best_checkpoint.json")
        return source, checkpoint
    raise ValueError("Measured activity requires an explicit source experiment.")


def _prepare_pipeline_references(context: Mapping[str, Any]) -> None:
    """Isolate measured training families and local centers from both held-out targets."""
    from stch_amp.gen_iter import _known_kwargs
    from stch_amp.generation.pipeline import _select_final_harvest_centres
    from stch_amp.generation.candidate_quality import CandidateQualityConfig
    from stch_amp.sequence.similarity_groups import kmer_jaccard_groups
    from stch_amp.sequence.fasta_utils import is_standard_sequence

    source_dir = Path(context["source_dir"])
    reference = Path(context["reference_dir"])
    reference.mkdir(parents=True, exist_ok=True)
    source, best = _generation_source(context)
    mic = pd.read_csv(source_dir / "training/properties/mic_split_manifest.csv")
    hc50 = pd.read_csv(source_dir / "training/properties/hc50_split_manifest.csv")
    for frame in (mic, hc50):
        if not {"Sequence", "Split"}.issubset(frame):
            raise ValueError("Measured training manifests need Sequence and Split.")
        if not set(frame.Split).issubset({"train", "validation", "test"}):
            raise ValueError("Unknown measured-manifest split.")
        if not frame.Sequence.map(is_standard_sequence).all():
            raise ValueError("Noncanonical measured-manifest sequences.")
        if "TargetKind" in frame and not frame.TargetKind.eq("measured_label").all():
            raise ValueError("Activity fine-tuning accepts measured labels only.")
    if not {"Species", "MIC_uM"}.issubset(mic):
        raise ValueError("Measured MIC manifest lacks species or micromolar labels.")
    mic["MIC_uM"] = pd.to_numeric(mic.MIC_uM, errors="raise")
    if not np.isfinite(mic.MIC_uM).all() or (mic.MIC_uM <= 0).any():
        raise ValueError("Measured MIC labels must be positive and finite.")
    feedback_path = Path(best.get("feedback_candidates_csv", source_dir / "intermediate/cycles" / f"cycle_{int(best['cycle']):03d}/update_candidates.csv"))
    centers = _select_final_harvest_centres(feedback_path, cycle=int(best["cycle"]), count=256,
        quality_config=CandidateQualityConfig(**_known_kwargs(CandidateQualityConfig, source["candidate_selection"])),
        similarity_threshold=float(source["generation"]["diversity_identity_threshold"]))
    sequences = sorted(set(mic.Sequence) | set(hc50.Sequence) | set(centers.sequence))
    grouping = kmer_jaccard_groups(sequences, kmer_size=3, jaccard_threshold=.5, prefix_filter=True)
    groups = dict(zip(sequences, grouping.labels))
    heldout = set(mic.loc[~mic.Split.eq("train"), "Sequence"]) | set(hc50.loc[~hc50.Split.eq("train"), "Sequence"])
    held_groups = {int(groups[s]) for s in heldout}
    training = set(mic.loc[mic.Split.eq("train"), "Sequence"]) | set(hc50.loc[hc50.Split.eq("train"), "Sequence"])
    references = pd.DataFrame({"Sequence": sequences, "SimilarityGroup": grouping.labels})
    references["is_training"] = references.Sequence.isin(training)
    references["is_heldout"] = references.Sequence.isin(heldout)
    references.to_csv(reference / "measured_references.csv", index=False)
    species = {"SA": "Staphylococcus aureus", "EC": "Escherichia coli", "PA": "Pseudomonas aeruginosa"}
    active = mic.loc[mic.Split.eq("train") & (mic.MIC_uM <= 10) & mic.Sequence.str.len().between(3, 40)]
    active = active.loc[~active.Sequence.map(lambda s: int(groups[s]) in held_groups)]
    eligible = {s: "|".join(short for short, name in species.items() if name in set(frame.Species))
                for s, frame in active.groupby("Sequence", sort=True)}
    active_table = pd.DataFrame([{"Sequence": s, "SimilarityGroup": int(groups[s]), "eligible_species": names}
                                for s, names in eligible.items() if names])
    if active_table.empty:
        raise ValueError("No measured high-activity families remain after held-out isolation.")
    active_table.to_csv(reference / "activity_centers.csv", index=False)
    centers = centers.loc[centers.sequence.str.len().between(3, 40)
                          & ~centers.sequence.map(lambda s: int(groups[s]) in held_groups)].copy()
    if centers.empty:
        raise ValueError("No local feedback centers remain after held-out isolation.")
    centers.to_csv(reference / "control_centers.csv", index=False)
    _write_json(reference / "provenance.json", {"source_experiment": str(source_dir),
        "source_best_cycle": best["cycle"], "feedback_path": str(feedback_path),
        "feedback_sha256": _file_digest(feedback_path), "family_threshold": .5,
        "active_sequences": len(active_table), "local_centers": len(centers),
        "heldout_families_excluded": len(held_groups), "external_predictions_used_for_training": False})


def _measured_generator_prepare(context: Mapping[str, Any]) -> dict[str, Any]:
    """Fine-tune the current generator on real AMP sequences, without proxy rewards."""
    frozen_reference = context["config"].get("experiment", {}).get("fixed_training_reference_dir")
    if frozen_reference is not None:
        raise ValueError("Fixed-reference comparison is retired; use the original measured-activity protocol.")
    master_seed = context["config"].get("experiment", {}).get("generator_seed")
    seeds = derive_generator_seeds(master_seed) if master_seed is not None else {}
    split_start = seeds.get("activity_split", 7747)
    resampling_seed = seeds.get("activity_resampling", 7847)
    from stch_amp.vae.vae_update import sample_empirical_activity_sequences
    root = context["root"]
    source, frozen = _generation_source(context)
    reference = Path(context["reference_dir"])
    source_dir = Path(context["source_dir"])
    active = pd.read_csv(reference / "activity_centers.csv")
    refs = pd.read_csv(reference / "measured_references.csv")
    mic = pd.read_csv(source_dir / "training/properties/mic_split_manifest.csv")
    groups = dict(zip(refs.Sequence, refs.SimilarityGroup))
    bad_groups = set(refs.loc[refs.is_heldout, "SimilarityGroup"])
    ordinary = sorted({s for s in mic.loc[mic.Split.eq("train"), "Sequence"]
                       if 3 <= len(s) <= 40 and groups[s] not in bad_groups and s not in set(active.Sequence)})
    data = pd.concat([active.rename(columns={"Sequence": "sequence"}),
        pd.DataFrame({"sequence": ordinary, "SimilarityGroup": [groups[s] for s in ordinary], "eligible_species": ""})], ignore_index=True)
    data["pool"] = np.where(data.sequence.isin(set(active.Sequence)), "measured_active", "ordinary_amp")
    species = {"SA": "Staphylococcus aureus", "EC": "Escherichia coli", "PA": "Pseudomonas aeruginosa"}
    for split_seed in range(split_start, split_start + 100):
        validation_groups = {int(g) for g in data.SimilarityGroup.unique()
            if int.from_bytes(blake2b(f"{split_seed}\0{int(g)}".encode(), digest_size=8).digest(), "big") / float(2**64) < .2}
        data["Split"] = np.where(data.SimilarityGroup.isin(validation_groups), "validation", "train")
        coverage = all(len(data.loc[data.Split.eq(role) & data.pool.eq("ordinary_amp")]) >= 4 for role in ("train", "validation"))
        coverage &= all(data.loc[data.Split.eq(role), "eligible_species"].fillna("").map(lambda names: short in names.split("|")).sum() >= 4 for role in ("train", "validation") for short in species)
        if coverage: break
    else: raise ValueError("Unable to isolate family validation pools with all three species covered.")
    data_path = root / "fixed_data.csv"; data.to_csv(data_path, index=False)
    train = data.loc[data.Split.eq("train")]
    ordinary_pools = {"ordinary_amp": tuple((row.sequence, int(row.SimilarityGroup)) for row in train.itertuples(index=False) if row.pool == "ordinary_amp")}
    active_pools = {name: tuple((row.sequence, int(row.SimilarityGroup)) for row in train.itertuples(index=False)
                               if short in str(row.eligible_species).split("|")) for short, name in species.items()}
    activity_fraction = float(context.get("activity_fraction", 1.))
    if not math.isfinite(activity_fraction) or not 0 < activity_fraction <= 1:
        raise ValueError("Measured activity fraction must be finite and in (0, 1].")
    active_count = round(4000 * activity_fraction)
    plans = {
        "ordinary": sample_empirical_activity_sequences(ordinary_pools, count=4000, excluded_sequences=(), seed=resampling_seed),
        "activity": sample_empirical_activity_sequences(active_pools, count=active_count, excluded_sequences=(), seed=resampling_seed)
                  + sample_empirical_activity_sequences(ordinary_pools, count=4000-active_count, excluded_sequences=(), seed=seeds.get("ordinary_resampling", 7848)),
    }
    template = _read_json(source_dir / "intermediate/reproducibility/input_configs/pretrain_vae.json")
    configurations, candidates, plan_hashes = {}, {}, {}
    for arm in context.get("training_arms", ("activity",)):
        sequences = plans[arm]
        plan = root / f"{arm}_resampling.csv"; pd.DataFrame({"sequence": sequences}).to_csv(plan, index=False)
        plan_hashes[str(plan)] = _file_digest(plan)
        cfg = json.loads(json.dumps(template)); cfg["project_root"] = str(ROOT)
        cfg["data"].update(pretrain_csv=str(data_path), fixed_split_path=str(data_path), training_resampling_path=str(plan), minimum_length=3, maximum_length=40, max_sequences=None)
        cfg["model"].update(beta=float(source["vae_update"]["beta"]), residue_weight=.5)
        cfg["training"].update(seed=seeds.get("activity_training", 7733), epochs=6, minimum_epochs=6, snapshot_epochs=[1, 3, 6], batch_size=512,
            learning_rate=float(source["vae_update"]["learning_rate"]), checkpoint_metric="val_residue_loss", overwrite=False,
            initial_encoder_path=frozen["encoder"], initial_decoder_path=frozen["decoder"], output_dir=str(root / "models" / arm))
        path = root / "configs" / f"{arm}.json"; _write_json(path, cfg); configurations[arm] = str(path)
        for epoch in (1, 3, 6): candidates[f"{arm}_ep{epoch}"] = str(root / "models" / arm / "checkpoints" / f"epoch_{epoch:03d}")
    result = {"status": "complete", "data": str(data_path), "data_sha256": _file_digest(data_path),
        "configs": configurations, "config_hashes": {arm: _file_digest(Path(path)) for arm, path in configurations.items()},
        "resampling_hashes": plan_hashes, "evaluation_candidates": candidates,
        "rows_by_split_pool": {role: {pool: int(len(data.loc[data.Split.eq(role) & data.pool.eq(pool)]))
                                     for pool in ("measured_active", "ordinary_amp")} for role in ("train", "validation")},
        "family_split_seed": split_seed, "active_unique_centers": len(active), "ordinary_unique_anchors": len(ordinary),
        "generator_master_seed": master_seed, "generator_stage_seeds": seeds,
        "effective_epoch_rows": 4000, "activity_epoch_fraction": active_count/4000,
        "initial_weights": {name: frozen[name] for name in ("encoder", "decoder")},
        "generated_sequences_used_for_training": False, "internal_property_reward_used": False,
        "external_prediction_labels_used_for_training": False, "measured_labels_used_only_to_define_activity_pool": True,
        "sampling_protocol": "original 50% global / 50% feedback-center local, same center IDs/noise/seeds across weights"}
    _write_json(root / "prepare.json", result); return result


def run_measured_activity(
    source_dir: Path, stage: str, *, seed: int = 194297, activity_config: Path | None = None,
) -> dict[str, Any]:
    """Prepare measured training families and continue the iteration-best VAE for six epochs."""
    if stage not in {"check", "prepare", "train", "all"}:
        raise ValueError("Measured training supports check/prepare/train/all only.")
    source_dir = source_dir.resolve()
    activity_config = activity_config.resolve() if activity_config is not None else ACTIVITY_CONFIG
    config, base = load_config(activity_config)
    root = source_dir / "training/measured_activity"
    reference = root / "reference"
    context = {"config": config, "base": base, "root": root,
               "source_dir": source_dir, "reference_dir": reference, "training_arms": ("activity",),
               "activity_fraction": config.get("experiment", {}).get("activity_fraction", 1.),
               "activity_config_path": activity_config}
    if seed in _ACTIVITY_PILOT_SEEDS:
        raise ValueError("Final generation requires a seed distinct from pilot seeds.")
    source, best = _generation_source(context)
    if int(source["vae"]["latent_dim"]) != 64 or not np.isclose(float(source["vae"]["local_fraction"]), .5):
        raise ValueError("Integrated measured activity uses the validated 64-dimensional, 50% local sampling protocol.")
    if not math.isfinite(float(source["vae"]["local_scale"])) or float(source["vae"]["local_scale"]) <= 0:
        raise ValueError("Integrated local sampling requires a positive finite scale.")
    for kind in ("encoder", "decoder"):
        path = Path(best[kind])
        if best.get(f"{kind}_sha256", _file_digest(path)) != _file_digest(path):
            raise ValueError("Iteration best-checkpoint weights changed.")
    if stage == "check":
        return {"status": "ready", "stage": stage, "source_experiment": str(source_dir)}
    root.mkdir(parents=True, exist_ok=True)
    snapshot = source_dir / "intermediate/reproducibility/input_configs"
    feedback = Path(best.get("feedback_candidates_csv", source_dir / "intermediate/cycles" / f"cycle_{int(best['cycle']):03d}/update_candidates.csv"))
    inputs = [Path(__file__), activity_config, ROOT / "stch_amp/train.py", ROOT / "stch_amp/vae/seq_vae.py",
              ROOT / "stch_amp/vae/decoder_utils.py", snapshot / "pretrain_vae.json", snapshot / "iterative_generation.json",
              source_dir / "generation/best_checkpoint.json", Path(best["encoder"]), Path(best["decoder"]), feedback,
              source_dir / "training/properties/mic_split_manifest.csv", source_dir / "training/properties/hc50_split_manifest.csv"]
    if config.get("experiment", {}).get("fixed_training_reference_dir") is not None:
        raise ValueError("Fixed-reference comparison is retired.")
    inputs.extend((ROOT / "stch_amp/config_io.py", ROOT / "stch_amp/generation/pipeline.py"))
    signature = {"protocol": "post_iteration_measured_activity_v2", "seed": seed,
                 "inputs": {str(p): _file_digest(p) for p in inputs}}
    signature_path = root / "input_signature.json"
    if signature_path.exists() and _read_json(signature_path) != signature:
        raise ValueError("Integrated stage inputs changed; retain this experiment and start a new one.")
    _write_json(signature_path, signature)
    if not (root / "prepare.json").exists():
        if stage not in {"prepare", "all"}:
            raise ValueError("Run integrated prepare before training or evaluation.")
        _prepare_pipeline_references(context)
        _measured_generator_prepare(context)
        _write_json(root / "before_fine_tuning.json", {"checkpoint": best,
            "weights": {kind: {"path": best[kind], "sha256": _file_digest(Path(best[kind]))} for kind in ("encoder", "decoder")}})
    prepared = _read_json(root / "prepare.json")
    artifacts = {prepared["data"]: prepared["data_sha256"], **prepared["resampling_hashes"],
                 **{path: prepared["config_hashes"][arm] for arm, path in prepared["configs"].items()}}
    artifacts.update({str(p): _file_digest(p) for p in reference.glob("*.csv")})
    references_path = root / "reference_hashes.json"
    reference_hashes = {str(p): _file_digest(p) for p in reference.glob("*") if p.is_file()}
    if references_path.exists() and _read_json(references_path) != reference_hashes:
        raise ValueError("Integrated measured references changed.")
    _write_json(references_path, reference_hashes)
    for name, digest in artifacts.items():
        if _file_digest(Path(name)) != digest:
            raise ValueError("Prepared measured training data or configuration changed.")
    if stage == "prepare":
        return {"status": "ready", "stage": stage, "training_config": prepared["configs"]["activity"], "output": str(root)}
    model_root = root / "models/activity"
    completion = model_root / "completed.json"
    if stage in {"train", "all"} and not completion.exists():
        train_from_config(prepared["configs"]["activity"])
        metadata = _read_json(model_root / "vae_metadata.json")
        if metadata["config_sha256"] != prepared["config_hashes"]["activity"]:
            raise ValueError("Integrated activity training used a different configuration.")
        files = [model_root / name for name in ("encoder.keras", "decoder.keras", "vae_metadata.json", "vae_training_log.csv")]
        files += [p for p in (model_root / "checkpoints").glob("**/*") if p.is_file()]
        _write_json(completion, {"artifacts": {str(p): _file_digest(p) for p in files}})
    if not completion.exists():
        raise ValueError("Integrated activity training has not completed.")
    for name, digest in _read_json(completion)["artifacts"].items():
        if _file_digest(Path(name)) != digest:
            raise ValueError("Integrated activity weights changed after training.")
    model = model_root / "checkpoints/epoch_006"
    selected = {"epoch": 6, "selection_rule": "predeclared final activity epoch; no external score selection",
                "encoder": str(model / "encoder.keras"), "decoder": str(model / "decoder.keras"),
                "source_best_checkpoint": str(source_dir / "generation/best_checkpoint.json"),
                "encoder_sha256": _file_digest(model / "encoder.keras"), "decoder_sha256": _file_digest(model / "decoder.keras")}
    _write_json(root / "after_fine_tuning.json", selected)
    return {"status": "complete", "stage": stage, "candidate_checkpoint": selected,
            "promoted": False, "output": str(root)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pretrain the short-peptide proposal VAE."
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_DIR / "configs" / "pretrain_vae.json"),
        help="Path to config JSON.",
    )
    parser.add_argument("--measured-activity-from", type=Path,
                        help="Completed iteration experiment for original six-epoch continuation.")
    parser.add_argument("--activity-config", type=Path)
    parser.add_argument("--stage", choices=("check", "prepare", "train", "all"), default="all")
    parser.add_argument("--final-seed", type=int, default=194297)
    args = parser.parse_args()
    if args.measured_activity_from is None and (
        args.activity_config is not None or args.stage != "all" or args.final_seed != 194297
    ):
        parser.error("Activity-stage options require --measured-activity-from.")
    return args


def train_from_config(config_path: str | Path) -> dict[str, object]:
    """Train in a configured directory, optionally resuming frozen initial weights."""
    config, base_dir = load_config(config_path)
    data_config = config["data"]
    model_config = config["model"]
    train_config = config["training"]

    seed = int(train_config.get("seed", 7))

    try:
        import tensorflow as tf
        from tensorflow import keras
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "TensorFlow is required to train the VAE. Use a Python environment with "
            "tensorflow installed, then rerun train.py."
        ) from exc

    from .vae.decoder_utils import DECODER_LENGTH_MODE
    from .vae.seq_vae import build_sequence_vae, inherit_decoder_weights, load_encoder, load_decoder

    configure_visible_gpus(tf)
    strategy = training_strategy(tf)
    set_global_determinism(seed, tf)

    pretrain_path = resolve_path(base_dir, data_config["pretrain_csv"])
    max_length = int(model_config["max_length"])
    minimum_training_length = int(data_config.get("minimum_length", 1))
    maximum_training_length = int(data_config.get("maximum_length", 20))
    if (
        minimum_training_length < 1
        or maximum_training_length < minimum_training_length
        or maximum_training_length > max_length
    ):
        raise ValueError(
            "The configured VAE training length range must be positive and fit "
            "within model.max_length."
        )

    sequence_column = str(data_config.get("sequence_column", "sequence"))
    strict_standard = bool(data_config.get("strict_standard_amino_acids", True))
    max_sequences = data_config.get("max_sequences")
    max_sequences = None if max_sequences in (None, 0) else int(max_sequences)
    sequences = read_sequence_csv(
        pretrain_path,
        column=sequence_column,
        strict_standard=strict_standard,
        max_sequences=max_sequences,
    )

    sequences = filter_by_length(
        sequences,
        min_length=minimum_training_length,
        max_length=maximum_training_length,
    )
    sequences = list(dict.fromkeys(sequences))
    if not sequences:
        raise RuntimeError("No training sequences were loaded.")
    training_length_distribution = Counter(len(sequence) for sequence in sequences)

    val_fraction = float(train_config.get("validation_fraction", 0.1))
    fixed_split = data_config.get("fixed_split_path")
    if fixed_split:
        split_path = resolve_path(base_dir, fixed_split)
        with split_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        by_sequence: dict[str, str] = {}
        for row in rows:
            sequence, role = row[sequence_column], row["Split"]
            if role not in {"train", "validation"} or sequence in by_sequence:
                raise ValueError("Fixed VAE split must contain unique sequences and train/validation roles.")
            by_sequence[sequence] = role
        if set(by_sequence) != set(sequences):
            raise ValueError("Fixed VAE split does not match the complete input sequences.")
        train_sequences = [s for s in sequences if by_sequence[s] == "train"]
        validation_sequences = [s for s in sequences if by_sequence[s] == "validation"]
    else:
        train_sequences, validation_sequences = exact_sequence_group_split(
            sequences, validation_fraction=val_fraction, seed=seed,
        )
    unique_training_count = len(train_sequences)
    resampling_path = data_config.get("training_resampling_path")
    resampling_hash = None
    if resampling_path:
        plan_path = resolve_path(base_dir, resampling_path)
        with plan_path.open(newline="", encoding="utf-8") as handle:
            planned = [row[sequence_column] for row in csv.DictReader(handle)]
        if not planned or not set(planned).issubset(set(train_sequences)):
            raise ValueError("Resampling plan must contain only held-in training sequences.")
        train_sequences = planned
        resampling_hash = sha256(plan_path.read_bytes()).hexdigest()
    output_dir = resolve_path(base_dir, train_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if not train_config.get("overwrite", True) and any((output_dir / name).exists() for name in ("encoder.keras", "decoder.keras", "vae_metadata.json", "vae_training_log.csv")):
        raise ValueError("VAE output already contains training artifacts; use a new output directory.")
    train_tokens = encode_sequences(train_sequences, max_length=max_length)
    val_tokens = encode_sequences(validation_sequences, max_length=max_length)
    condition_dim = int(model_config.get("condition_dim", 0))
    condition_hash = None
    if condition_dim:
        import numpy as np
        path = resolve_path(base_dir, data_config["condition_csv"])
        condition_hash = sha256(path.read_bytes()).hexdigest()
        columns = ("low_sa", "low_ec", "low_pa", "observed_sa", "observed_ec", "observed_pa")
        with path.open(newline="", encoding="utf-8") as handle:
            records = list(csv.DictReader(handle))
        conditions = {row[sequence_column]: [float(row[c]) for c in columns] for row in records}
        if len(conditions) != len(records) or set(conditions) != set(sequences):
            raise ValueError("Condition table must contain each input sequence exactly once.")
        values = np.asarray(list(conditions.values()))
        if condition_dim != 6 or not np.isin(values, (0., 1.)).all() or (values[:, :3] > values[:, 3:]).any():
            raise ValueError("Conditions must be binary flags/masks; missing labels cannot be low-MIC labels.")
        train_tokens = {"tokens": train_tokens, "conditions": np.asarray([conditions[s] for s in train_sequences], dtype=np.float32)}
        val_tokens = {"tokens": val_tokens, "conditions": np.asarray([conditions[s] for s in validation_sequences], dtype=np.float32)}
    batch_size = int(train_config["batch_size"])
    replicas = strategy.num_replicas_in_sync
    if batch_size % replicas:
        raise ValueError("training.batch_size must be divisible by the GPU replica count.")
    train_count = len(train_tokens["tokens"]) if condition_dim else len(train_tokens)
    val_count = len(val_tokens["tokens"]) if condition_dim else len(val_tokens)
    if min(train_count, val_count) < replicas:
        raise ValueError("Training and validation must each contain at least one sequence per GPU.")
    # Keras 3.15 symbolically builds from the first distributed validation batch.
    # Equal first-shard shapes are required; later partial batches remain intact.
    validation_batch_size = min(batch_size, (val_count // replicas) * replicas)
    validation_data = tf.data.Dataset.from_tensor_slices(val_tokens).batch(validation_batch_size)

    with strategy.scope():
        vae, encoder, decoder = build_sequence_vae(
            max_length=max_length,
            latent_dim=int(model_config["latent_dim"]),
            model_dim=int(model_config["model_dim"]),
            num_heads=int(model_config["num_heads"]),
            feed_forward_dim=int(model_config["feed_forward_dim"]),
            num_encoder_blocks=int(model_config["num_encoder_blocks"]),
            num_decoder_blocks=int(model_config["num_decoder_blocks"]),
            beta=float(model_config["beta"]),
            dropout=float(model_config.get("dropout", 0.1)),
            residue_weight=float(model_config.get("residue_weight", .5)),
            condition_dim=condition_dim,
        )
        vae.compile(optimizer=keras.optimizers.Adam(float(train_config["learning_rate"])))
        build_inputs = tf.zeros((1, max_length), dtype=tf.int32)
        if condition_dim:
            build_inputs = {"tokens": build_inputs, "conditions": tf.zeros((1, condition_dim))}
        vae(build_inputs)
        vae.optimizer.build(vae.trainable_weights)
        initial_paths = [train_config.get(f"initial_{kind}_path") for kind in ("encoder", "decoder")]
        if any(initial_paths) and not all(initial_paths):
            raise ValueError("Both initial encoder and decoder are required.")
        initial_hashes = {}
        for kind, path, loader, model in zip(("encoder", "decoder"), initial_paths, (load_encoder, load_decoder), (encoder, decoder)):
            if path:
                resolved = resolve_path(base_dir, path)
                initial_hashes[kind] = sha256(resolved.read_bytes()).hexdigest()
                loaded = loader(str(resolved))
                if kind == "decoder" and condition_dim:
                    inherit_decoder_weights(model, loaded)
                else:
                    model.set_weights(loaded.get_weights())

    checkpoint_metric = str(train_config.get("checkpoint_metric", "val_loss"))
    early_stopping_patience = int(train_config["early_stopping_patience"])
    early_stopping_min_delta = float(train_config["early_stopping_min_delta"])
    minimum_epochs = int(train_config.get("minimum_epochs", 0))
    callbacks = [
        *pretraining_stopping_callbacks(
            minimum_epochs=minimum_epochs,
            epochs=int(train_config["epochs"]),
            patience=early_stopping_patience,
            min_delta=early_stopping_min_delta,
            monitor=checkpoint_metric,
        ),
        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.CSVLogger(str(output_dir / "vae_training_log.csv")),
    ]
    snapshot_epochs = tuple(int(epoch) for epoch in train_config.get("snapshot_epochs", ()))
    if len(set(snapshot_epochs)) != len(snapshot_epochs) or any(epoch < 1 or epoch > int(train_config["epochs"]) for epoch in snapshot_epochs):
        raise ValueError("snapshot_epochs must be unique valid one-based training epochs.")
    if snapshot_epochs:
        class SaveDeclaredEpochs(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                metrics = {name: float(value) for name, value in (logs or {}).items()}
                non_finite = [name for name, value in metrics.items() if not math.isfinite(value)]
                if non_finite:
                    raise RuntimeError(
                        f"VAE epoch {epoch + 1} has non-finite metrics "
                        f"{non_finite}; checkpoint was not written."
                    )
                if epoch + 1 not in snapshot_epochs:
                    return
                snapshot_text = json.dumps(
                    {"epoch": epoch + 1,
                     "config_sha256": sha256(Path(config_path).read_bytes()).hexdigest(),
                     "metrics": metrics},
                    allow_nan=False, indent=2,
                )
                directory = output_dir / "checkpoints" / f"epoch_{epoch + 1:03d}"
                directory.mkdir(parents=True, exist_ok=False)
                self.model.encoder.save(directory / "encoder.keras")
                self.model.decoder.save(directory / "decoder.keras")
                (directory / "snapshot.json").write_text(snapshot_text, encoding="utf-8")
        callbacks.append(SaveDeclaredEpochs())

    history = vae.fit(
        train_tokens,
        validation_data=validation_data,
        epochs=int(train_config["epochs"]),
        batch_size=batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    recorded_losses = {
        name: [float(value) for value in history.history.get(name, [])]
        for name in ("loss", "val_loss", "reconstruction_loss", "kl_loss", "residue_loss", "terminal_loss",
                     "residue_accuracy", "terminal_accuracy", "val_residue_loss", "val_terminal_loss",
                     "val_residue_accuracy", "val_terminal_accuracy")
    }
    if not recorded_losses["loss"] or not recorded_losses["val_loss"]:
        raise RuntimeError("VAE training did not produce loss and validation loss values.")
    if any(
        not math.isfinite(value)
        for values in recorded_losses.values()
        for value in values
    ):
        raise RuntimeError("VAE training produced a non-finite loss; models were not saved.")
    restored_validation_metrics = {
        str(name): float(value)
        for name, value in vae.evaluate(
            validation_data,
            verbose=0,
            return_dict=True,
        ).items()
    }
    if any(
        not math.isfinite(value) for value in restored_validation_metrics.values()
    ):
        raise RuntimeError(
            "The restored VAE checkpoint produced a non-finite validation metric; "
            "models were not saved."
        )

    encoder.save(output_dir / "encoder.keras")
    decoder.save(output_dir / "decoder.keras")

    metadata = {
        "training_replicas": strategy.num_replicas_in_sync,
        "pretrain_csv": str(pretrain_path),
        "sequence_column": sequence_column,
        "strict_standard_amino_acids": strict_standard,
        "max_sequences": max_sequences,
        "num_sequences": len(sequences),
        "training_sequence_min_length_limit": minimum_training_length,
        "training_sequence_max_length_limit": maximum_training_length,
        "training_sequence_min_length": min(training_length_distribution),
        "training_sequence_max_length": max(training_length_distribution),
        "training_sequence_length_distribution": {
            str(length): training_length_distribution[length]
            for length in sorted(training_length_distribution)
        },
        "training_sequences": len(train_sequences),
        "input_unique_training_sequences": unique_training_count,
        "effective_unique_training_sequences": len(set(train_sequences)),
        "training_resampling_sha256": resampling_hash,
        "condition_dim": condition_dim,
        "condition_sha256": condition_hash,
        "condition_schema": ["low_sa", "low_ec", "low_pa", "observed_sa", "observed_ec", "observed_pa"] if condition_dim else [],
        "snapshot_epochs": list(snapshot_epochs),
        "validation_sequences": len(validation_sequences),
        "validation_split": "fixed sequence manifest" if fixed_split else "stable exact-sequence hash; duplicates remain together",
        "validation_sequence_overlap": 0,
        "validation_decoder_latent": "z_mean",
        "max_length": max_length,
        "latent_dim": int(model_config["latent_dim"]),
        "model_type": "small_transformer_vae",
        "decoder_length_mode": DECODER_LENGTH_MODE,
        "model_dim": int(model_config["model_dim"]),
        "num_heads": int(model_config["num_heads"]),
        "feed_forward_dim": int(model_config["feed_forward_dim"]),
        "num_encoder_blocks": int(model_config["num_encoder_blocks"]),
        "num_decoder_blocks": int(model_config["num_decoder_blocks"]),
        "beta": float(model_config["beta"]),
        "residue_weight": float(model_config.get("residue_weight", .5)),
        "checkpoint_metric": checkpoint_metric,
        "best_checkpoint_metric_value": min(recorded_losses[checkpoint_metric]),
        "initial_weight_sha256": initial_hashes,
        "config_sha256": sha256(Path(config_path).read_bytes()).hexdigest(),
        "encoder_parameters": int(encoder.count_params()),
        "decoder_parameters": int(decoder.count_params()),
        "seed": seed,
        "tensorflow_deterministic_ops": True,
        "epochs_requested": int(train_config["epochs"]),
        "minimum_epochs": minimum_epochs,
        "best_checkpoint_scope": f"all_epochs_including_warmup; minimum_{checkpoint_metric}",
        "epochs_completed": int(len(history.history["loss"])),
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_delta": early_stopping_min_delta,
        "last_logged_loss": recorded_losses["loss"][-1],
        "last_logged_validation_loss": recorded_losses["val_loss"][-1],
        "best_logged_validation_loss": min(recorded_losses["val_loss"]),
        "saved_model_validation_loss": restored_validation_metrics["loss"],
        "restored_validation_metrics": restored_validation_metrics,
    }
    with (output_dir / "vae_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)

    print(f"Saved encoder to {output_dir / 'encoder.keras'}")
    print(f"Saved decoder to {output_dir / 'decoder.keras'}")
    return metadata


def main() -> None:
    args = parse_args()
    if args.measured_activity_from is not None:
        result = run_measured_activity(args.measured_activity_from, args.stage,
                                      seed=args.final_seed, activity_config=args.activity_config)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        train_from_config(args.config)


if __name__ == "__main__":
    main()
