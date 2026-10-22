from __future__ import annotations

from hashlib import sha256
from dataclasses import asdict, is_dataclass
import json
import math
import os
import shutil
from numbers import Integral
from pathlib import Path
from typing import Any, Mapping

import numpy as np


OUTPUT_ROOT_VARIABLE = "${AMP_OUTPUT_ROOT}"
RESERVED_FINAL_SAMPLING_SEEDS = (3201, 3202, 3203)
SUPPORT_CALIBRATION_PROTOCOL = "train_reference_validation_v1"


def validate_support_calibration(
    support_path: Path,
    metadata: Mapping[str, Mapping[str, Any]],
    manifest_paths: Mapping[str, Path],
    *,
    support_k: int,
) -> None:
    """Validate new-run support provenance without restricting historical loading."""
    if isinstance(support_k, bool) or not isinstance(support_k, Integral) or support_k < 1:
        raise ValueError("support_k must be a positive integer.")
    artifact_sha256 = file_digest(support_path)
    manifests = {name: file_digest(path) for name, path in manifest_paths.items()}
    with np.load(support_path, allow_pickle=False) as artifact:
        for kind in ("mic", "hc50"):
            region = metadata[kind].get("support_region", {})
            if (region.get("calibration_protocol") != SUPPORT_CALIBRATION_PROTOCOL
                    or region.get("reference_split") != "train"
                    or region.get("calibration_split") != "validation"):
                raise ValueError(f"{kind} support requires {SUPPORT_CALIBRATION_PROTOCOL}; rebuild support in a new predictor output directory.")
            if (region.get("artifact_sha256") != artifact_sha256
                    or region.get("manifest_sha256") != manifests):
                raise ValueError(f"{kind} support resource or split manifest differs from its recorded checksum.")
            if region.get("k") != support_k:
                raise ValueError(f"{kind} support_k differs from its calibration setting.")
            required = {f"{kind}_reference_embeddings", f"{kind}_distance_thresholds"}
            if not required.issubset(artifact.files):
                raise ValueError(f"Missing {kind} support arrays.")
            references = artifact[f"{kind}_reference_embeddings"]
            thresholds = artifact[f"{kind}_distance_thresholds"]
            recorded = np.asarray(region.get("distance_thresholds", []), dtype=np.float32)
            members = metadata[kind].get("training", {}).get("members", [])
            if (references.ndim != 3 or references.shape[0] < 1
                    or (members and references.shape[0] != len(members))
                    or references.shape[1] != region.get("reference_count")
                    or references.shape[1] < support_k or references.shape[2] < 1
                    or thresholds.shape != (references.shape[0],)
                    or recorded.shape != thresholds.shape
                    or not np.isfinite(references).all()
                    or not np.isfinite(thresholds).all() or np.any(thresholds <= 0)
                    or not np.array_equal(recorded, thresholds)
                    or region.get("calibration_count", 0) < 2):
                raise ValueError(f"Invalid {kind} support references, thresholds or calibration counts.")


def to_jsonable(
    value: Any, *, null_nonfinite: bool = True, convert_dataclasses: bool = True,
) -> Any:
    """Convert records while preserving the cache's NumPy/NaN representation."""
    if isinstance(value, (np.ndarray, np.generic)):
        value = value.tolist() if isinstance(value, np.ndarray) else value.item()
        if not null_nonfinite:
            return value
    if isinstance(value, float) and null_nonfinite and not math.isfinite(value):
        return None
    if convert_dataclasses and is_dataclass(value):
        value = asdict(value)
    if isinstance(value, Mapping):
        return {
            str(key): to_jsonable(item, null_nonfinite=null_nonfinite,
                                  convert_dataclasses=convert_dataclasses)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item, null_nonfinite=null_nonfinite,
                           convert_dataclasses=convert_dataclasses) for item in value]
    return value


def derive_generator_seeds(master_seed: int) -> dict[str, int]:
    """Stable stage offsets; predictor training seeds are deliberately excluded."""
    if isinstance(master_seed, bool) or not isinstance(master_seed, int) or not 0 <= master_seed < 2**31:
        raise ValueError("Generator master seed must be an integer in [0, 2147483647].")
    names = (
        "vae_training", "generation", "tchebycheff", "vae_update", "monitor",
        "activity_training", "activity_split", "activity_resampling",
        "ordinary_resampling", "final_sampling",
    )
    seeds = {name: (master_seed + offset) % 2**31 for offset, name in enumerate(names)}
    if seeds["final_sampling"] in RESERVED_FINAL_SAMPLING_SEEDS:
        raise ValueError("Master seed derives a reserved pilot final-sampling seed; choose another master seed.")
    return seeds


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


def validate_feedback_config(
    generation: Mapping[str, Any], update: Mapping[str, Any],
) -> None:
    """Check proposal budgets and feedback quotas before training or generation."""
    if update.get("generated_feedback_only", True) is not True or update.get("empirical_replay_fraction", 0.0) != 0.0:
        raise ValueError("Only generated-feedback VAE updates are supported.")
    target = generation.get("target_selected", 1000)
    budget = generation.get("max_proposals", 20_000)
    minimum = generation.get("min_feasible_before_selection", 1)
    history = generation.get("historical_feedback_count", 0)
    high_performance = generation.get("high_performance_feedback_count", 0)
    fixed_count = generation.get("fixed_candidate_count")
    if fixed_count is not None:
        if isinstance(fixed_count, bool) or not isinstance(fixed_count, Integral) or fixed_count < target:
            raise ValueError("fixed_candidate_count must be an integer covering target_selected.")
        if high_performance:
            raise ValueError("Fixed-candidate feedback requires high_performance_feedback_count=0.")
    for name, value, lower in (
        ("target_selected", target, 1), ("max_proposals", budget, 1),
        ("min_feasible_before_selection", minimum, 1),
        ("historical_feedback_count", history, 0),
        ("high_performance_feedback_count", high_performance, 0),
    ):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
            raise ValueError(f"{name} must be an integer >= {lower}.")
    if fixed_count is None and budget < max(target, minimum):
        raise ValueError("max_proposals must cover target_selected and min_feasible_before_selection.")
    if history >= target or high_performance > target - history:
        raise ValueError("Current and historical feedback quotas must fit target_selected.")
    for name in ("species_resolved_high_performance", "feedback_composition_limits"):
        value = generation.get(name, True)
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be boolean.")
        if not value:
            raise ValueError("Formal species-resolved selection requires constrained feedback.")
    if fixed_count is None and high_performance < 1:
        raise ValueError("Formal feedback requires a positive high-performance target.")
    fixed = update.get("fixed_feedback_count", 2000)
    if (
        isinstance(fixed, bool) or not isinstance(fixed, Integral) or fixed != target
    ):
        raise ValueError("fixed_feedback_count must match generation.target_selected.")
    fraction = float(update.get("historical_candidate_fraction", 0.5))
    if not math.isfinite(fraction) or not 0 <= fraction < 1 or round(target * fraction) != history:
        raise ValueError("VAE historical fraction must match the historical feedback quota.")


def resolve_path(base_dir: Path, value: str | Path) -> Path:
    raw_path = os.fspath(value)
    if raw_path == OUTPUT_ROOT_VARIABLE or raw_path.startswith(
        f"{OUTPUT_ROOT_VARIABLE}/"
    ):
        output_root = os.environ.get("AMP_OUTPUT_ROOT")
        if not output_root:
            raise ValueError(
                "AMP_OUTPUT_ROOT must be set when a configured path starts with "
                f"{OUTPUT_ROOT_VARIABLE}. Use run.sh."
            )
        raw_path = raw_path.replace(OUTPUT_ROOT_VARIABLE, output_root, 1)
    path = Path(raw_path)
    resolved = path if path.is_absolute() else (base_dir / path).resolve()
    # Saved experiment configs can still name inputs from before consolidation.
    if not resolved.exists():
        try:
            relative = resolved.relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            return resolved
        relocated = {
            "data/property_predictor/qmap/dbaasp.json": "data/dbaasp.json",
            "data/property_predictor/labels_esampmic/mic.csv": "data/property_predictor/labels/mic.csv",
            "data/property_predictor/splits_esampmic/mic_official_split.csv": "data/property_predictor/labels/mic_official_split.csv",
        }.get(relative)
        if relocated is not None:
            return (base_dir / relocated).resolve()
    return resolved


def file_digest(path: Path) -> str:
    """Hash an input or artifact without loading the whole file into memory."""
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 experiment record."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    """Save an experiment record using the original terminal-stage serialization."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def resolve_experiment_paths(value: Any, output_root: Path) -> Any:
    """Resolve a saved config against its own experiment, independent of the environment."""
    if isinstance(value, dict):
        return {
            key: resolve_experiment_paths(item, output_root)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [resolve_experiment_paths(item, output_root) for item in value]
    if isinstance(value, str):
        return value.replace("${AMP_OUTPUT_ROOT}", str(output_root))
    return value


def prepare_predictor_run(
    predictor_run: str | Path | None,
    output_root: str | Path,
    generation_config: str | Path,
    *,
    write: bool = False,
    master_seed: int | None = None,
    vae_config: str | Path | None = None,
    activity_config: str | Path | None = None,
    property_config: str | Path | None = None,
) -> dict[str, Any]:
    """Prepare fresh predictor training, or bind a completed frozen ProtT5 run.

    The default is a read-only preflight. Initial VAE weights are never copied
    from the predictor's source experiment. Generated config paths always point
    to this experiment's freshly trained VAE and copied property manifests.
    """
    seeds = derive_generator_seeds(master_seed) if master_seed is not None else None
    if seeds is not None and (vae_config is None or activity_config is None):
        raise ValueError("Seeded full runs require both VAE and measured-activity config templates.")
    run = Path(predictor_run).resolve() if predictor_run is not None else None
    output = Path(output_root).resolve()
    config, base = load_config(generation_config)
    relocations: dict[str, str] = {}
    recorded_base: Path | None = None

    def artifact(value: str | Path) -> Path:
        original = resolve_path(base, value)
        resolved = original
        if recorded_base is not None and recorded_base != base and run.is_relative_to(base):
            # Selecting a copied run binds its artifacts to the copied project,
            # even when the original project is still accessible on this node.
            try:
                resolved = base / original.relative_to(recorded_base)
            except ValueError:
                pass
        try:
            archived = base / "backup" / resolved.relative_to(base / "outputs")
        except ValueError:
            pass
        else:
            # A selected archived run must not load a new outputs/experiment_01.
            if archived.exists() and (run.is_relative_to(base / "backup") or not resolved.exists()):
                resolved = archived
        if resolved != original:
            relocations[str(original)] = str(resolved)
        return resolved

    if config.get("rank_correction", {}).get("enabled", False):
        raise ValueError("Rank correction is retired; use internal frozen-ProtT5 predictions.")
    config.pop("rank_correction", None)
    property_dir = output / "training/properties"
    if run is None:
        # No historical predictor artifacts are needed to prepare a fresh run.
        if property_config is None:
            raise ValueError("Fresh predictor training requires a property config template.")
        properties, property_base = load_config(property_config)
        model = properties["model"]
        if model.get("mic_initial_model_paths") or model.get("mic_pretraining") is not None:
            raise ValueError("Current MIC training uses pretrained ProtT5; legacy MIC initialization is unsupported.")
        if model["max_length"] != 40 or properties["data"].get("auxiliary_species"):
            raise ValueError("Current ProtT5 training requires max_length=40 and no auxiliary species.")
        source, runtime, copies = output, config, {}
        models = {}
        for kind in ("mic", "hc50"):
            member_seeds = properties["training"][f"{kind}_ensemble_seeds"]
            if not member_seeds or len(set(member_seeds)) != len(member_seeds):
                raise ValueError(f"{kind}_ensemble_seeds must contain unique integer seeds.")
            directory = property_dir / "prott5_mic" if kind == "mic" else property_dir
            models[kind] = [str(directory / f"{kind}_model_seed_{seed}.keras") for seed in member_seeds]
        conda = Path(os.environ.get("CONDA_EXE", "<redacted-local-path>")).resolve()
        required = [property_base / "external/esampmic/prot_t5_xl_half_uniref50_enc/pytorch_model.bin",
                    conda.parent.parent / "envs/mic_hc50/bin/python"]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing ProtT5 training inputs: " + ", ".join(missing))
    else:
        summary = read_json(run / "training_summary.json")
        runtime, recorded_base = load_config(run / "generation_config.json")
        source = artifact(summary["source_experiment"])
        mic_metadata = artifact(summary["mic_metadata"])
        metadata = read_json(mic_metadata)
        prott5 = metadata.get("prott5", {})
        adapter = prott5.get("lora")
        if metadata.get("target_kind") != "measured_label" or not prott5:
            raise ValueError("A completed measured-label ProtT5 predictor is required.")
        if adapter:
            adapter["path"] = str(artifact(adapter["path"]))
        prott5["model_path"] = str(artifact(prott5["model_path"]))
        copies = {
            property_dir / "mic_metadata.json": mic_metadata,
            property_dir / "hc50_metadata.json": artifact(summary["hc50_metadata"]),
            property_dir / "property_support.npz": artifact(summary["support_artifact"]),
            **{property_dir / name: source / "training/properties" / name
               for name in ("mic_split_manifest.csv", "hc50_split_manifest.csv")},
        }
        models = {kind: [str(artifact(p)) for p in summary[f"{kind}_models"]]
                  for kind in ("mic", "hc50")}
        required = [*copies.values(),
                    Path(prott5["model_path"]) / "pytorch_model.bin",
                    Path(prott5["python_executable"]),
                    *(Path(p) for paths in models.values() for p in paths)]
        if adapter:
            required.append(Path(adapter["path"]))
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing predictor inputs: " + ", ".join(missing))
        if adapter and file_digest(Path(adapter["path"])) != adapter["sha256"]:
            raise ValueError("LoRA adapter differs from its recorded checksum.")
        if summary.get("status") != "complete":
            raise ValueError("Predictor training must be complete before reuse.")
        checkpoint_digest = prott5.get("checkpoint_sha256")
        if checkpoint_digest is not None and file_digest(Path(prott5["model_path"]) / "pytorch_model.bin") != checkpoint_digest:
            raise ValueError("ProtT5 checkpoint differs from its recorded checksum.")
        for kind in ("mic", "hc50"):
            model_metadata = metadata if kind == "mic" else read_json(copies[property_dir / "hc50_metadata.json"])
            members = model_metadata.get("training", {}).get("members", [])
            if members:
                if len(members) != len(models[kind]):
                    raise ValueError(f"{kind} model count differs from recorded members.")
                for path, member in zip(models[kind], members):
                    expected = member.get("model_sha256")
                    if expected is not None and file_digest(Path(path)) != expected:
                        raise ValueError(f"{kind} predictor differs from its recorded checksum: {path}")
        support_metadata = {"mic": metadata, "hc50": read_json(copies[property_dir / "hc50_metadata.json"])}
        validate_support_calibration(
            copies[property_dir / "property_support.npz"], support_metadata,
            {kind: copies[property_dir / f"{kind}_split_manifest.csv"] for kind in ("mic", "hc50")},
            support_k=config["predictor"].get("robust_objectives", {}).get("support_k", 5),
        )
    config["project_root"] = str(base)
    for name in ("encoder", "decoder"):
        config["vae"][f"{name}_path"] = str(output / "training/vae" / f"{name}.keras")
    config["vae"]["metadata_path"] = str(output / "training/vae/vae_metadata.json")
    # Bind every new output path independently of the caller's AMP_OUTPUT_ROOT.
    config = resolve_experiment_paths(config, output)
    predictor = config["predictor"]
    predictor.update(
        mic_model_paths=models["mic"], hc50_model_paths=models["hc50"],
        mic_metadata_path=str(property_dir / "mic_metadata.json"),
        hc50_metadata_path=str(property_dir / "hc50_metadata.json"),
        support_path=str(property_dir / "property_support.npz"),
    )
    for key, default in (("prott5_dtype", "float32"),
                         ("prott5_microbatch", 16),
                         ("prott5_matmul_precision", "highest")):
        predictor[key] = predictor.get(key, runtime["predictor"].get(key, default))
    predictor["objective_calibration"].update(
        mic_manifest_path=str(property_dir / "mic_split_manifest.csv"),
        hc50_manifest_path=str(property_dir / "hc50_split_manifest.csv"),
    )
    if seeds is not None:
        config["generation"]["seed"] = seeds["generation"]
        config["tchebycheff"]["seed"] = seeds["tchebycheff"]
        config["vae_update"]["seed"] = seeds["vae_update"]
        config["stopping"]["monitor_seed"] = seeds["monitor"]
    snapshot_dir = output / "intermediate/reproducibility/input_configs"
    config_path = snapshot_dir / "iterative_generation.json"
    templates = {}
    for name, template in (("pretrain_vae.json", vae_config), ("measured_activity.json", activity_config),
                           ("property_model.json", property_config)):
        if template is not None:
            prepared, template_base = load_config(template)
            prepared["project_root"] = str(template_base)
            if seeds is not None:
                if name == "pretrain_vae.json":
                    prepared["training"]["seed"] = seeds["vae_training"]
                elif name == "measured_activity.json":
                    prepared.setdefault("experiment", {})["generator_seed"] = master_seed
            templates[snapshot_dir / name] = resolve_experiment_paths(prepared, output)
    seed_path = output / "intermediate/reproducibility/generator_seeds.json"
    result = {
        "predictor_run": str(run) if run is not None else None, "source_experiment": str(source),
        "generation_config": str(config_path), "vae_reused": False,
        "predictors_reused": run is not None, "predictor_training_repeated": run is None,
        "relocated_paths": relocations,
        "master_seed": master_seed, "stage_seeds": seeds,
        "final_seed": seeds["final_sampling"] if seeds is not None else 194297,
    }
    setup_path = output / "intermediate/reproducibility" / ("reused_inputs.json" if run is not None else "predictor_training.json")
    if write:
        destinations = [*copies, property_dir / "training_summary.json", config_path,
                        *([property_dir / "generation_config.json"] if run is not None else []),
                        *templates, setup_path,
                        *([seed_path] if seeds is not None else [])]
        if any(p.exists() for p in destinations):
            raise FileExistsError("Predictor setup requires fresh property/config destinations.")
        copied = {}
        for destination, path in copies.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            if destination == property_dir / "mic_metadata.json":
                # Only the new experiment's metadata is rebased. Archives and
                # trained model/adapter bytes retain their original contents.
                write_json(destination, metadata)
            copied[str(destination)] = file_digest(destination)
        if run is not None:
            write_json(property_dir / "training_summary.json", {
                **summary, "mic_metadata": predictor["mic_metadata_path"],
                "hc50_metadata": predictor["hc50_metadata_path"],
                "support_artifact": predictor["support_path"], "reused_from": str(run),
                "source_experiment": str(source), "mic_models": models["mic"],
                "hc50_models": models["hc50"], "prott5": prott5,
            })
        write_json(config_path, config)
        if run is not None:
            write_json(property_dir / "generation_config.json", config)
        for path, prepared in templates.items():
            write_json(path, prepared)
        if seeds is not None:
            write_json(seed_path, {
                "scheme": "generator_stage_offsets_v1", "master_seed": master_seed,
                "python_hash_seed": master_seed, "stage_seeds": seeds,
                "generation_cycle_stride": 10_000, "vae_update_cycle_stride": 1,
                "activity_split_search_trials": 100,
                "predictor_training_seeds_changed": False,
            })
        write_json(setup_path,
                   {**result, "copied_sha256": copied})
    return result
