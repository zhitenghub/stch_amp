"""Short-lived TensorFlow workers; exiting releases GPU memory before APEX."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from ..config_io import load_config, resolve_path
from ..gen_iter import (
    _generate_vae_population_result, _load_vae_models, generate_fixed_vae_samples,
)
from ..predictors.property_model import DifferentiablePropertyPredictor, RobustObjectiveConfig
from ..reproducibility import configure_visible_gpus, set_global_determinism
from ..vae.decoder_utils import DECODER_LENGTH_MODE
from ..vae.tchebycheff import TchebycheffConfig
from ..vae.vae_update import VAEUpdateConfig, sample_replay_sequences, update_vae
from .apex_selection import valid_sequence
from .parallel_guidance import GuidanceWorker

LOGGER = logging.getLogger(__name__)


def build_predictor(config: dict, base: Path) -> DifferentiablePropertyPredictor:
    """Load the original differentiable MIC/HC50 ensemble, without CNN audit."""
    values = config["predictor"]
    return DifferentiablePropertyPredictor(
        mic_model_paths=[resolve_path(base, path) for path in values["mic_model_paths"]],
        mic_metadata_path=resolve_path(base, values["mic_metadata_path"]),
        hc50_model_paths=[resolve_path(base, path) for path in values["hc50_model_paths"]],
        hc50_metadata_path=resolve_path(base, values["hc50_metadata_path"]),
        support_path=resolve_path(base, values["support_path"]),
        objective_config=RobustObjectiveConfig(**values["robust_objectives"]),
    )


def generate(config: dict, base: Path, cycle_dir: Path) -> None:
    """Exhaust the raw proposal budget; retain the first provenance for duplicates."""
    vae = config["vae"]
    generation = config["generation"]
    state = json.loads((cycle_dir / "state.json").read_text(encoding="utf-8"))
    cycle = state["cycle"]
    seed = generation["seed"] + cycle * 10_000
    devices = configure_visible_gpus(tf) or ("/CPU:0",)
    set_global_determinism(seed, tf)
    maximum_length = config["vae_update"]["max_length"]
    guidance = TchebycheffConfig(**config["tchebycheff"])
    with tf.device(devices[0]):
        predictor = build_predictor(config, base)
        encoder, decoder = _load_vae_models(
            state["encoder"], state["decoder"],
            latent_dim=vae["latent_dim"], max_length=maximum_length,
        )
    workers = [GuidanceWorker(device=devices[0], decoder=decoder, predictor=predictor)]
    for device in devices[1:]:
        with tf.device(device):
            _, replica = _load_vae_models(
                None, state["decoder"], latent_dim=vae["latent_dim"], max_length=maximum_length,
            )
            workers.append(GuidanceWorker(device=device, decoder=replica, predictor=build_predictor(config, base)))
    centres = state["latent_centres"]
    origins = state["latent_centre_origins"]
    unique: dict[str, dict] = {}
    raw_rows: list[dict] = []
    diagnostics: list[dict] = []
    histories: list[dict] = []
    raw_count = 0
    batch_index = 0
    latent_batches: list[np.ndarray] = []
    latent_offset = 0
    while raw_count < generation["max_proposals"]:
        batch_size = min(generation["proposal_batch_size"], generation["max_proposals"] - raw_count)
        result = _generate_vae_population_result(
            state["decoder"], property_predictor=predictor, guidance_config=guidance,
            encoder_path=state["encoder"], latent_center_sequences=centres,
            latent_center_origin_ids=origins, latent_dim=vae["latent_dim"],
            population_size=batch_size, max_length=maximum_length,
            feedback_max_length=config["vae_update"]["feedback_max_length"],
            temperature=vae["temperature"], oversample_factor=1,
            local_fraction=vae["local_fraction"], local_scale=vae["local_scale"],
            max_batches=1, seed=seed + batch_index, preference_offset=raw_count,
            loaded_encoder=encoder, loaded_decoder=decoder, guidance_workers=tuple(workers),
            guidance_batch_size=generation["guidance_batch_size"],
        )
        if len(result.raw_sequences) != batch_size:
            raise RuntimeError("Decoded count differs from proposal budget")
        for index, sequence in enumerate(result.raw_sequences):
            raw_rows.append({
                "sequence": sequence, "length": len(sequence), "source_cycle": cycle,
                "proposal_index": raw_count + index,
                "tchebycheff_preference_index": (raw_count + index) % len(guidance.preference_vectors),
                "legal": valid_sequence(sequence, maximum_length),
            })
        for index, sequence in enumerate(result.sequences):
            if not valid_sequence(sequence, maximum_length):
                continue
            preference = int(result.preference_indices[index])
            unique.setdefault(sequence, {
                "sequence": sequence, "length": len(sequence), "source_cycle": cycle,
                "source_batch": batch_index, "latent_row": latent_offset + index,
                "latent_origin": result.latent_origin_ids[index],
                "tchebycheff_preference_index": preference,
                "tchebycheff_preference_weights": json.dumps(guidance.preference_vectors[preference]),
            })
        latent_batches.append(result.sampled_latents)
        latent_offset += len(result.sampled_latents)
        diagnostics.append({"batch": batch_index, **result.latent_guidance})
        histories.extend({**row, "proposal_batch": batch_index} for row in result.latent_history)
        raw_count += batch_size
        batch_index += 1
        LOGGER.info("cycle=%d generated=%d/%d legal_unique=%d", cycle, raw_count, generation["max_proposals"], len(unique))
    pd.DataFrame(raw_rows).to_csv(cycle_dir / "generated_raw.csv", index=False)
    if not unique:
        raise RuntimeError("No legal unique candidates; VAE update cannot proceed")
    pd.DataFrame(unique.values()).to_csv(cycle_dir / "basic_feasible_unique.csv", index=False)
    np.savez_compressed(cycle_dir / "generated_latents.npz", latents=np.concatenate(latent_batches))
    (cycle_dir / "latent_guidance.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    pd.DataFrame(histories).to_csv(cycle_dir / "latent_guidance_history.csv", index=False)
    fixed = generate_fixed_vae_samples(
        state["decoder"], latent_dim=vae["latent_dim"],
        sample_count=config["stopping"]["monitor_sample_count"], max_length=maximum_length,
        temperature=vae["temperature"], seed=config["stopping"]["monitor_seed"], loaded_decoder=decoder,
    )
    pd.DataFrame({"sequence": fixed}).to_csv(cycle_dir / "fixed_samples.csv", index=False)
    summary = {
        "raw_generated_count": raw_count, "legal_unique_count": len(unique),
        "legal_raw_count": sum(row["legal"] for row in raw_rows),
        "fixed_sample_count": len(fixed), "fixed_unique_count": len(set(fixed)),
        "fixed_legal_count": sum(valid_sequence(seq, maximum_length) for seq in fixed),
        "seed": seed, "devices": devices, "tensorflow": tf.__version__,
    }
    (cycle_dir / "generation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def finetune(config: dict, base: Path, cycle_dir: Path) -> None:
    """Continue previous VAE weights with APEX feedback and the original STCH loss."""
    configure_visible_gpus(tf)
    state = json.loads((cycle_dir / "state.json").read_text(encoding="utf-8"))
    update_config = replace(VAEUpdateConfig(**config["vae_update"]), seed=config["vae_update"]["seed"] + state["cycle"])
    set_global_determinism(update_config.seed, tf)
    current = pd.read_csv(cycle_dir / "apex_feedback.csv", keep_default_na=False)
    historical = pd.read_csv(cycle_dir / "historical_feedback.csv", keep_default_na=False)
    predictor = build_predictor(config, base)
    replay = sample_replay_sequences(
        resolve_path(base, config["vae"]["replay_csv"]), config["vae"]["replay_pool_size"],
        sequence_column=config["vae"]["sequence_column"], max_length=update_config.feedback_max_length,
        seed=config["vae_update"]["seed"],
    )
    result = update_vae(
        state["encoder"], state["decoder"], current.sequence.tolist(), replay,
        predictor, cycle_dir / "vae_update",
        current_preference_indices=current.tchebycheff_preference_index.to_numpy(dtype=np.int32),
        historical_sequences=historical.sequence.tolist(),
        historical_preference_indices=historical.tchebycheff_preference_index.to_numpy(dtype=np.int32),
        config=update_config, guidance_config=TchebycheffConfig(**config["tchebycheff"]),
    )
    (cycle_dir / "vae_update_result.json").write_text(json.dumps(asdict(result), indent=2, allow_nan=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "update"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cycle-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config, base = load_config(args.config)
    if args.stage == "generate":
        generate(config, base, args.cycle_dir)
    else:
        finetune(config, base, args.cycle_dir)


if __name__ == "__main__":
    main()
