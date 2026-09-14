"""APEX feedback orchestration; TensorFlow and PyTorch live in separate workers."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config_io import load_config, resolve_path
from .apex_selection import (
    MIC_COLUMNS, TARGET_COLUMNS, align_predictions, fit_scale, mic_summary,
    rank_candidates, sample_history, valid_sequence,
)

LOGGER = logging.getLogger(__name__)
VERSION_DIR = Path(__file__).resolve().parents[2]


def write_json(path: Path, value: object) -> None:
    """Write metadata with strict finite JSON values."""
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def visible_gpu_ids(value: str | None) -> tuple[str, ...]:
    """Return scheduler-visible physical GPU identifiers in stable user order."""
    if value is None:
        raise ValueError("CUDA_VISIBLE_DEVICES must be set by run_generation.sh")
    identifiers = tuple(item.strip() for item in value.split(",") if item.strip())
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("CUDA_VISIBLE_DEVICES must contain unique GPU identifiers")
    return identifiers


def apex_shards(frame: pd.DataFrame, gpu_ids: tuple[str, ...]) -> list[pd.DataFrame]:
    """Split a unique ordered APEX input into non-empty contiguous GPU shards."""
    if "sequence" not in frame or not len(frame) or frame.sequence.duplicated().any():
        raise ValueError("APEX sharding requires non-empty unique sequence input")
    count = min(len(frame), len(gpu_ids))
    return [
        frame.iloc[indices].reset_index(drop=True)
        for indices in np.array_split(np.arange(len(frame)), count)
        if len(indices)
    ]


def check_config(config: dict, base: Path) -> dict[str, str]:
    """Fail before generation when environments, assets or critical settings are invalid."""
    for section, names in {
        "generation": ("max_proposals", "proposal_batch_size", "guidance_batch_size"),
        "stopping": ("max_cycles", "monitor_sample_count"),
        "apex_feedback": ("feedback_count", "batch_size", "timeout_seconds"),
        "runtime": ("stage_timeout_seconds",),
    }.items():
        for name in names:
            value = config[section][name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{section}.{name} must be a positive integer")
    apex = config["apex_feedback"]
    if config["generation"]["max_proposals"] < apex["feedback_count"]:
        raise ValueError("Proposal budget must be at least feedback_count")
    quantiles = np.asarray(apex["quantiles"], dtype=float)
    if quantiles.shape != (2,) or not 0 <= quantiles[0] < quantiles[1] <= 1:
        raise ValueError("Expected two ordered quantiles in [0, 1]")
    if not np.isfinite(apex["minimum_log_scale"]) or apex["minimum_log_scale"] <= 0:
        raise ValueError("minimum_log_scale must be finite and positive")
    vae = config["vae"]
    update = config["vae_update"]
    if not 1 <= update["feedback_max_length"] == update["max_length"] <= 40:
        raise ValueError("Feedback and VAE domains must both be 1–40 aa")
    if len(config["tchebycheff"]["preference_vectors"]) != 5:
        raise ValueError("This version requires the five inner preference vectors")
    if update["property_loss_weight"] <= 0 or not config["tchebycheff"]["enabled"]:
        raise ValueError("Both inner STCH and VAE property loss must remain enabled")
    if (update["current_candidate_fraction"], update["historical_candidate_fraction"],
            update["no_history_current_candidate_fraction"]) != (0.25, 0.25, 0.5):
        raise ValueError("Use current/history/replay fractions 0.25/0.25/0.50")
    if update["min_training_size"] != 4 * apex["feedback_count"]:
        raise ValueError("min_training_size must equal 4 * feedback_count")
    dummy = pd.DataFrame({"sequence": ["A"], **{column: [1.0] for column in TARGET_COLUMNS}})
    rank_candidates(dummy, apex, {"origin": [0, 0, 0], "width": [1, 1, 1]})
    paths = [resolve_path(base, vae[key]) for key in ("encoder_path", "decoder_path", "replay_csv")]
    predictor = config["predictor"]
    paths.extend(resolve_path(base, value) for key in ("mic_model_paths", "hc50_model_paths") for value in predictor[key])
    paths.extend(resolve_path(base, predictor[key]) for key in ("mic_metadata_path", "hc50_metadata_path", "support_path"))
    script = resolve_path(base, apex["script"])
    paths.extend([script, Path(apex["python"]), script.parent / "upstream/asset_manifest.json"])
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    from ..vae.decoder_utils import DECODER_LENGTH_MODE
    metadata = json.loads(paths[1].with_name("vae_metadata.json").read_text(encoding="utf-8"))
    if metadata.get("decoder_length_mode") != DECODER_LENGTH_MODE:
        raise ValueError("Initial VAE must support learned terminal lengths")
    if metadata.get("training_sequence_max_length_limit") != update["feedback_max_length"]:
        raise ValueError("Pretrained VAE length domain differs from feedback domain")
    probe = "import json,platform; from importlib.metadata import version; print(json.dumps({'python':platform.python_version(),'numpy':version('numpy'),'pandas':version('pandas'),'framework':version(%r)}))"
    environments = {}
    for name, executable, framework in (("iter", sys.executable, "tensorflow"), ("apex11", apex["python"], "torch")):
        result = subprocess.run([executable, "-c", probe % framework], check=True, text=True, capture_output=True, timeout=60)
        environments[name] = json.loads(result.stdout)
    LOGGER.info("Environments: %s", environments)
    return {str(path): sha256(path) for path in paths if path != Path(apex["python"])}


def run_process(arguments: list[str], *, log: Path, timeout: int, env: dict[str, str]) -> None:
    """Run one bounded stage; stdout/stderr remain available on failure."""
    LOGGER.info("Starting %s; log=%s", arguments[0], log)
    with log.open("x", encoding="utf-8") as handle:
        subprocess.run(arguments, stdout=handle, stderr=subprocess.STDOUT, check=True, timeout=timeout, env=env)


def run_apex_shards(
    frame: pd.DataFrame,
    *,
    cycle_dir: Path,
    config: dict,
    base: Path,
    gpu_ids: tuple[str, ...],
    parent_env: dict[str, str],
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Predict independent shards concurrently, then validate a sequence-keyed merge."""
    apex = config["apex_feedback"]
    root = cycle_dir / "apex"
    root.mkdir()
    processes: list[tuple[subprocess.Popen[str], object, Path, dict[str, object]]] = []
    started = time.monotonic()
    try:
        for index, shard in enumerate(apex_shards(frame, gpu_ids)):
            shard_dir = root / f"shard_{index:03d}"
            shard_input = root / f"shard_{index:03d}_input.csv"
            shard.to_csv(shard_input, index=False)
            log_path = cycle_dir / f"apex_shard_{index:03d}.log"
            child_env = parent_env.copy()
            child_env["CUDA_VISIBLE_DEVICES"] = gpu_ids[index]
            arguments = [
                apex["python"], "-B", str(resolve_path(base, apex["script"])),
                "--input", str(shard_input), "--output", str(shard_dir),
                "--expected-count", str(len(shard)), "--batch-size", str(apex["batch_size"]),
                "--device", "cuda:0",
            ]
            handle = log_path.open("x", encoding="utf-8")
            process = subprocess.Popen(arguments, stdout=handle, stderr=subprocess.STDOUT, text=True, env=child_env)
            processes.append((process, handle, shard_dir, {
                "shard": index, "gpu_identifier": gpu_ids[index], "logical_device": "cuda:0",
                "input_count": len(shard), "input": str(shard_input), "output": str(shard_dir),
                "log": str(log_path),
            }))
        deadline = started + apex["timeout_seconds"]
        for process, handle, _, metadata in processes:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(process.args, apex["timeout_seconds"])
            return_code = process.wait(timeout=remaining)
            handle.close()
            metadata["return_code"] = return_code
            if return_code:
                raise subprocess.CalledProcessError(return_code, process.args)
    except BaseException:
        for process, handle, _, _ in processes:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if not handle.closed:
                handle.close()
        raise
    elapsed = time.monotonic() - started
    prediction_frames = []
    member_frames = []
    for _, _, shard_dir, metadata in processes:
        predicted = pd.read_csv(shard_dir / "predictions.csv", keep_default_na=False)
        member = pd.read_csv(shard_dir / "member_predictions.csv", keep_default_na=False)
        metadata["output_count"] = len(predicted)
        if metadata["output_count"] != metadata["input_count"]:
            raise RuntimeError("APEX shard output count does not match its input")
        prediction_frames.append(predicted)
        member_frames.append(member)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    members = pd.concat(member_frames, ignore_index=True)
    if len(predictions) != len(frame) or predictions.sequence.duplicated().any():
        raise RuntimeError("Combined APEX predictions are incomplete or duplicated")
    if len(members) != 8 * len(frame):
        raise RuntimeError("Combined APEX member predictions do not contain eight members per sequence")
    predictions = frame[["sequence"]].merge(predictions, on="sequence", how="left", validate="one_to_one")
    if predictions.loc[:, MIC_COLUMNS].isna().any().any():
        raise RuntimeError("Combined APEX predictions lost one or more sequences")
    predictions.to_csv(root / "predictions.csv", index=False)
    members.to_csv(root / "member_predictions.csv", index=False)
    shard_runs = [
        json.loads((shard_dir / "run.json").read_text(encoding="utf-8"))
        for _, _, shard_dir, _ in processes
    ]
    for _, _, _, metadata in processes:
        metadata["elapsed_seconds_shared"] = elapsed
    write_json(root / "run.json", {
        "status": "complete",
        "aggregation": "sequence-keyed merge of disjoint APEX GPU shards",
        "input_count": len(frame),
        "member_prediction_count": len(members),
        "elapsed_seconds": elapsed,
        "shards": [metadata for _, _, _, metadata in processes],
        "apex_runs": shard_runs,
    })
    return predictions, [metadata for _, _, _, metadata in processes]


def run_pipeline(config_path: Path, output: Path, *, smoke: bool = False) -> dict[str, object]:
    """Execute fixed-cycle generation, APEX scoring, feedback assembly and fine-tuning."""
    config, base = load_config(config_path)
    if smoke:
        config["stopping"].update(max_cycles=3, monitor_sample_count=8)
        config["generation"].update(max_proposals=32, proposal_batch_size=16, guidance_batch_size=16)
        config["apex_feedback"].update(feedback_count=8, batch_size=32)
        config["vae_update"].update(min_training_size=32, batch_size=16, epochs=1, diagnostic_samples=8, show_progress=False)
        config["tchebycheff"].update(steps=2, show_progress=False)
        config["vae"].update(latent_center_count=8)
    assets = check_config(config, base)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    records = output / "records"
    records.mkdir()
    resolved = records / "config.json"
    config["project_root"] = str(base)
    write_json(resolved, config)
    write_json(records / "assets.json", assets)
    write_json(records / "source.json", {
        str(path.relative_to(VERSION_DIR)): sha256(path)
        for path in VERSION_DIR.rglob("*.py") if "outputs" not in path.parts
    })
    gpu_ids = visible_gpu_ids(os.environ.get("CUDA_VISIBLE_DEVICES"))
    write_json(records / "environment.json", {
        "iter_python": sys.executable, "python_version": platform.python_version(),
        "apex_python": config["apex_feedback"]["python"],
        "CUDA_VISIBLE_DEVICES": ",".join(gpu_ids),
        "visible_gpu_identifiers": list(gpu_ids),
        "generation_gpu_count": len(gpu_ids),
        "apex_gpu_count": len(gpu_ids),
        "vae_update_gpu": gpu_ids[0],
    })
    env = os.environ.copy()
    env["PYTHONPATH"] = str(VERSION_DIR)
    env["PYTHONHASHSEED"] = str(config["generation"]["seed"])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for name, value in {"TF_DETERMINISTIC_OPS": "1", "TF_CUDNN_DETERMINISTIC": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "TF_FORCE_GPU_ALLOW_GROWTH": "true"}.items():
        env[name] = value
    apex = config["apex_feedback"]
    current_encoder = str(resolve_path(base, config["vae"]["encoder_path"]))
    current_decoder = str(resolve_path(base, config["vae"]["decoder_path"]))
    archive: pd.DataFrame | None = None
    all_candidates: list[pd.DataFrame] = []
    centres: list[str] = []
    centre_origins: list[str] = []
    reference_scale = None
    summaries = []
    cycles = config["stopping"]["max_cycles"]
    write_json(output / "status.json", {"status": "running", "cycles_completed": 0})
    try:
        for cycle in range(cycles):
            directory = output / f"cycle_{cycle:03d}"
            directory.mkdir()
            write_json(directory / "state.json", {
                "cycle": cycle, "encoder": current_encoder, "decoder": current_decoder,
                "latent_centres": centres, "latent_centre_origins": centre_origins,
            })
            worker = [sys.executable, "-B", "-m", "amp_iterative_gen.generation.feedback_worker"]
            common = ["--config", str(resolved), "--cycle-dir", str(directory)]
            run_process(worker + ["generate", *common], log=directory / "generate.log", timeout=config["runtime"]["stage_timeout_seconds"], env=env)
            candidates = pd.read_csv(directory / "basic_feasible_unique.csv", keep_default_na=False)
            fixed = pd.read_csv(directory / "fixed_samples.csv", keep_default_na=False)
            fixed = fixed.loc[fixed.sequence.map(lambda seq: valid_sequence(seq, config["vae_update"]["max_length"]))]
            # Add fixed decoder samples for a diagnostic independent of top-K selection.
            prediction_input = pd.concat([candidates[["sequence"]], fixed[["sequence"]]], ignore_index=True).drop_duplicates("sequence")
            prediction_input.to_csv(directory / "apex_input.csv", index=False)
            predictions, apex_shard_metrics = run_apex_shards(
                prediction_input, cycle_dir=directory, config=config, base=base,
                gpu_ids=gpu_ids, parent_env=env,
            )
            aligned = align_predictions(prediction_input, predictions)
            scored = candidates.merge(aligned, on="sequence", validate="one_to_one")
            scale = fit_scale(scored, apex)
            if reference_scale is None:
                reference_scale = scale
                write_json(records / "reference_scale.json", reference_scale)
            scored = rank_candidates(scored, apex, reference_scale, score_column="reference_stch_score")
            ranked = rank_candidates(scored, apex, scale)
            write_json(directory / "stch_scale.json", {"cycle_scale": scale, "reference_scale": reference_scale, "settings": apex})
            ranked.to_csv(directory / "apex_ranked.csv", index=False)
            all_candidates.append(ranked)
            selected = ranked.head(apex["feedback_count"]).copy()
            if archive is None:
                archive = selected.iloc[:0].copy()
            repeated = int(selected.sequence.isin(archive.sequence).sum())
            historical = sample_history(archive, selected, count=apex["feedback_count"], seed=config["vae_update"]["seed"] + cycle)
            last_cycle = cycle == cycles - 1
            update_result = {"accepted": False, "skipped": True, "reason": "final_cycle_no_finetuning"}
            if not last_cycle:
                selected.to_csv(directory / "apex_feedback.csv", index=False)
                historical.to_csv(directory / "historical_feedback.csv", index=False)
                run_process(worker + ["update", *common], log=directory / "update.log", timeout=config["runtime"]["stage_timeout_seconds"], env=env)
                update_result = json.loads((directory / "vae_update_result.json").read_text(encoding="utf-8"))
                if update_result["accepted"]:
                    current_encoder = update_result["encoder_path"]
                    current_decoder = update_result["decoder_path"]
                    centres = selected.sequence.head(config["vae"]["latent_center_count"]).tolist()
                    centre_origins = [f"cycle={cycle}:apex_rank={i + 1}" for i in range(len(centres))]
                archive = pd.concat([archive, selected], ignore_index=True).drop_duplicates("sequence", keep="first")
            fixed_scored = fixed.merge(aligned, on="sequence", validate="many_to_one")
            fixed_scored.to_csv(directory / "fixed_apex_scores.csv", index=False)
            fixed_metrics = mic_summary(fixed_scored) if len(fixed_scored) else {"count": 0}
            metrics = {
                "cycle": cycle, **json.loads((directory / "generation_metrics.json").read_text(encoding="utf-8")),
                "apex_predicted_unique_count_including_monitor": len(aligned),
                "apex_shards": apex_shard_metrics,
                "generation_visible_gpu_count": len(gpu_ids),
                "vae_update_gpu": gpu_ids[0],
                "candidate_mic": mic_summary(ranked), "top_k_mic": mic_summary(selected),
                "fixed_decoder_mic": fixed_metrics,
                "top_k_reference_score_median": float(selected.reference_stch_score.median()),
                "feedback_count": 0 if last_cycle else len(selected),
                "feedback_shortfall": 0 if last_cycle else max(0, apex["feedback_count"] - len(selected)),
                "history_count": 0 if last_cycle else len(historical),
                "top_k_history_exact_repeat_fraction": repeated / len(selected),
                "vae_update": update_result, "active_encoder": current_encoder, "active_decoder": current_decoder,
            }
            write_json(directory / "metrics.json", metrics)
            summaries.append(metrics)
            write_json(output / "status.json", {"status": "running", "cycles_completed": len(summaries)})
            LOGGER.info("cycle=%d candidates=%d feedback=%d update_accepted=%s", cycle, len(ranked), metrics["feedback_count"], update_result["accepted"])
        # Preserve discoveries from every cycle, rather than discarding earlier good peptides.
        union = pd.concat(all_candidates, ignore_index=True).drop_duplicates("sequence", keep="first")
        final = rank_candidates(union.drop(columns=["apex_stch_score"]), apex, reference_scale)
        final = final.rename(columns={"apex_stch_score": "final_apex_stch_score"})
        final.to_csv(output / "all_candidates_ranked.csv", index=False)
        with (output / "all_candidates.fasta").open("x", encoding="utf-8") as handle:
            for index, sequence in enumerate(final.sequence, start=1):
                handle.write(f">apex_{index:06d}\n{sequence}\n")
        summary = {"status": "complete", "cycles_completed": cycles, "unique_candidates": len(final),
                   "final_encoder": current_encoder, "final_decoder": current_decoder, "cycles": summaries}
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": "complete", "cycles_completed": cycles})
        return summary
    except BaseException as error:
        # Record failure/interruption at the outer task boundary, then propagate it.
        write_json(output / "status.json", {"status": "failed", "cycles_completed": len(summaries), "error": f"{type(error).__name__}: {error}"})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=VERSION_DIR / "configs/generation.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="3 real cycles, 32 proposals/cycle, 8 feedback/cycle; validation only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.check:
        config, base = load_config(args.config)
        check_config(config, base)
        LOGGER.info("Configuration, model assets and both environments verified")
    else:
        if args.output is None:
            parser.error("--output is required unless --check is specified")
        run_pipeline(args.config, args.output, smoke=args.smoke)


if __name__ == "__main__":
    main()
