"""Compare decoded-sequence selection with the frozen experiment 05 workflow."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from amp_iterative_gen.stch_amp.config_io import resolve_path
from amp_iterative_gen.stch_amp.generation.candidate_quality import CandidateQualityConfig
from amp_iterative_gen.stch_amp.generation.candidate_quality import candidate_quality_mask
from amp_iterative_gen.stch_amp.generation.candidate_evaluator import CandidateEvaluator
from amp_iterative_gen.stch_amp.generation.parallel_guidance import GuidanceWorker
from amp_iterative_gen.stch_amp.generation.pipeline import (
    _build_property_predictors,
    _load_final_harvest_source,
    _select_final_harvest_centres,
)
from amp_iterative_gen.stch_amp.gen_iter import (
    _generate_vae_population_result,
    _known_kwargs,
    _load_vae_models,
)
from amp_iterative_gen.stch_amp.predictors.property_model import RobustObjectiveConfig
from amp_iterative_gen.stch_amp.reproducibility import configure_visible_gpus, set_global_determinism
from amp_iterative_gen.stch_amp.sequence.sequence_constraints import ConstraintConfig
from amp_iterative_gen.stch_amp.vae.decoder_utils import infer_decoder_lengths, sample_decoder
from amp_iterative_gen.stch_amp.vae.tchebycheff import TchebycheffConfig
from amp_iterative_gen.stch_amp.vae.vae_update import VAEUpdateConfig


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/experiment_05"
SCORING_CONFIG = ROOT / "analysis/compare/results/mic_hc50/analysis/config_10000.json"
OUTPUT = ROOT / "outputs/decoded_sequence_selection_pilot_02"
LOGGER = logging.getLogger("latent_guidance_diagnostic")
CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")
SEEDS = (2029, 130758, 259487)
CHECKPOINTS = (0, 10, 20, 30, 40, 50)
METHODS = ("Initial", "OriginalGuided", "DecodedSelected")


def _sequence_is_scoreable(sequence: str) -> bool:
    return 3 <= len(sequence) <= 40 and set(sequence).issubset(CANONICAL)


def _json_fallback(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _make_workers(config: dict, base_dir: Path, encoder_path: Path, decoder_path: Path,
                  latent_dim: int, max_length: int,
                  objective: RobustObjectiveConfig) -> tuple[list[GuidanceWorker], object]:
    import tensorflow as tf

    devices = configure_visible_gpus(tf) or ("/CPU:0",)
    workers: list[GuidanceWorker] = []
    encoder = None
    for index, device in enumerate(devices):
        with tf.device(device):
            predictor, _ = _build_property_predictors(
                base_dir, config["predictor"], objective, include_audit=False,
            )
            loaded_encoder, decoder = _load_vae_models(
                encoder_path if index == 0 else None,
                decoder_path, latent_dim=latent_dim, max_length=max_length,
            )
        if index == 0:
            encoder = loaded_encoder
        workers.append(GuidanceWorker(device=device, decoder=decoder, predictor=predictor))
    if encoder is None:
        raise RuntimeError("Could not load the frozen experiment 05 encoder")
    return workers, encoder


def _write_scoring_config(output: Path, paired_count: int) -> Path:
    config = json.loads(SCORING_CONFIG.read_text(encoding="utf-8"))
    config["comparison_count"] = paired_count
    config["our_method"] = {
        "method": "DecodedSelected",
        "path_template": str(output / "decoded_selected_sequences.csv"),
        "ranking_column": "",
    }
    config["baselines"] = [
        {
            "method": "Initial",
            "path": str(output / "initial_sequences.csv"),
            "show_in_figures": False,
        },
        {
            "method": "OriginalGuided",
            "path": str(output / "original_guided_sequences.csv"),
            "show_in_figures": False,
        },
    ]
    config["output_root"] = str(output / "scoring")
    config["use_all_eligible"] = True
    config["minimum_length"] = 3
    destination = output / "scoring_config.json"
    destination.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return destination


def _paired_summary(pairs: pd.DataFrame, predictions: pd.DataFrame) -> dict:
    value_columns = ("mic_sa_um", "mic_ec_um", "mic_pa_um", "hc50_um")
    lookup = predictions.set_index(["method", "sequence"])[list(value_columns)]
    sequence_columns = {
        "Initial": "initial_sequence",
        "OriginalGuided": "original_guided_sequence",
        "DecodedSelected": "decoded_selected_sequence",
    }
    sequences = {
        method: pairs[column].astype(str).to_numpy()
        for method, column in sequence_columns.items()
    }
    scoreable = np.ones(len(pairs), dtype=bool)
    for values in sequences.values():
        scoreable &= np.asarray([_sequence_is_scoreable(value) for value in values])
    if not np.any(scoreable):
        raise ValueError("No fully scoreable matched rows remain across all three arms")
    scores = {
        method: lookup.reindex(pd.MultiIndex.from_arrays(
            [np.repeat(method, int(np.count_nonzero(scoreable))), sequences[method][scoreable]],
            names=("method", "sequence"),
        )).to_numpy(float)
        for method in METHODS
    }
    if any(not np.isfinite(values).all() for values in scores.values()):
        raise ValueError("External scorer omitted a scoreable matched sequence")
    rng = np.random.default_rng(20261005)
    report: dict[str, object] = {
        "paired_total": int(len(pairs)),
        "paired_scoreable": int(np.count_nonzero(scoreable)),
        "excluded_unscoreable_pairs": int(len(pairs) - np.count_nonzero(scoreable)),
        "checkpoint_selection_counts": {
            str(step): int((pairs.selected_checkpoint == step).sum())
            for step in CHECKPOINTS
        },
        "external_metrics": {},
        "paired_vs_original_guidance": {},
        "cohort_metrics": {},
        "by_seed": {},
    }

    for method, values in scores.items():
        report["external_metrics"][method] = {
            column: float(np.median(values[:, index]))
            for index, column in enumerate(value_columns)
        }

    selected = scores["DecodedSelected"]
    original = scores["OriginalGuided"]
    for column_index, column in enumerate(value_columns):
        delta = selected[:, column_index] - original[:, column_index]
        log_delta = np.log10(selected[:, column_index]) - np.log10(original[:, column_index])
        samples = np.empty(2000, dtype=np.float64)
        for index in range(len(samples)):
            samples[index] = np.median(rng.choice(log_delta, size=len(log_delta), replace=True))
        report["paired_vs_original_guidance"][column] = {
            "original_median_um": float(np.median(original[:, column_index])),
            "selected_median_um": float(np.median(selected[:, column_index])),
            "median_paired_delta_log10_um": float(np.median(log_delta)),
            "median_delta_bootstrap_95pct_log10_um": [
                float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975)),
            ],
            "selected_better_fraction": float(np.mean(delta < 0 if column != "hc50_um" else delta > 0)),
            "tie_fraction": float(np.mean(delta == 0)),
        }

    joint_pass = {
        method: (
            (values[:, 0] <= 10.0)
            & (values[:, 1] <= 10.0)
            & (values[:, 2] <= 10.0)
            & (values[:, 3] >= 100.0)
        )
        for method, values in scores.items()
    }
    for method in METHODS:
        report["cohort_metrics"][method] = {
            "unique_sequence_fraction": float(len(set(sequences[method][scoreable])) / np.count_nonzero(scoreable)),
            "joint_mic_hc50_pass_fraction": float(np.mean(joint_pass[method])),
        }
    selected_metrics = report["cohort_metrics"]["DecodedSelected"]
    original_metrics = report["cohort_metrics"]["OriginalGuided"]
    gates = {
        "sa_mic_median_reduction_at_least_10pct": (
            np.median(selected[:, 0]) <= 0.90 * np.median(original[:, 0])
        ),
        "sa_paired_log10_ci_upper_below_zero": (
            report["paired_vs_original_guidance"]["mic_sa_um"][
                "median_delta_bootstrap_95pct_log10_um"
            ][1] < 0.0
        ),
        "pa_mic_median_reduction_at_least_10pct": (
            np.median(selected[:, 2]) <= 0.90 * np.median(original[:, 2])
        ),
        "pa_paired_log10_ci_upper_below_zero": (
            report["paired_vs_original_guidance"]["mic_pa_um"][
                "median_delta_bootstrap_95pct_log10_um"
            ][1] < 0.0
        ),
        "ec_mic_median_increase_at_most_5pct": (
            np.median(selected[:, 1]) <= 1.05 * np.median(original[:, 1])
        ),
        "hc50_median_decrease_at_most_5pct": (
            np.median(selected[:, 3]) >= 0.95 * np.median(original[:, 3])
        ),
        "unique_fraction_not_lower": (
            selected_metrics["unique_sequence_fraction"]
            >= original_metrics["unique_sequence_fraction"]
        ),
        "joint_pass_fraction_not_lower": (
            selected_metrics["joint_mic_hc50_pass_fraction"]
            >= original_metrics["joint_mic_hc50_pass_fraction"]
        ),
        "all_matched_rows_scoreable": bool(np.all(scoreable)),
    }
    report["acceptance_gates"] = {
        "checks": gates,
        "passed": all(gates.values()),
    }
    for seed, frame in pairs.groupby("seed", sort=True):
        seed_rows = np.flatnonzero((pairs.seed.to_numpy() == seed) & scoreable)
        seed_report: dict[str, object] = {"n": int(len(seed_rows)), "endpoints": {}}
        for column_index, column in enumerate(value_columns):
            delta = np.log10(selected[seed_rows, column_index]) - np.log10(original[seed_rows, column_index])
            seed_report["endpoints"][column] = {
                "original_median_um": float(np.median(original[seed_rows, column_index])),
                "selected_median_um": float(np.median(selected[seed_rows, column_index])),
                "median_paired_delta_log10_um": float(np.median(delta)),
            }
        report["by_seed"][str(seed)] = seed_report
    return report


def _select_decoded_sequences(
    candidates: dict[int, tuple[str, ...]],
    checkpoint_latents: dict[int, np.ndarray],
    initial_latents: np.ndarray,
    preference_indices: np.ndarray,
    evaluator: CandidateEvaluator,
    quality_config: CandidateQualityConfig,
    guidance_config: TchebycheffConfig,
) -> tuple[tuple[str, ...], np.ndarray, dict[str, object]]:
    sample_count = len(initial_latents)
    preference_indices = np.asarray(preference_indices, dtype=np.int32)
    if preference_indices.shape != (sample_count,):
        raise ValueError("preference_indices must align with the starting latents.")
    preference_vectors = np.asarray(
        guidance_config.preference_vectors,
        dtype=np.float64,
    )
    preferences = preference_vectors[preference_indices]
    if set(candidates) != set(CHECKPOINTS) or set(checkpoint_latents) != set(CHECKPOINTS):
        raise ValueError("Decoded sequence selection requires every configured checkpoint.")
    flat_sequences = tuple(
        sequence
        for step in CHECKPOINTS
        for sequence in candidates[step]
    )
    batch = evaluator.evaluate(flat_sequences)
    objectives = np.asarray(batch.objectives, dtype=np.float64)
    eligible = np.asarray(batch.feasible, dtype=bool)
    feasible_indices = np.flatnonzero(eligible)
    if len(feasible_indices):
        eligible[feasible_indices] &= candidate_quality_mask(
            objectives[feasible_indices],
            tuple(batch.records[index] for index in feasible_indices),
            quality_config,
        )
    robust_hc50 = np.asarray(
        [float(record.get("robust_log10_hc50", -np.inf)) for record in batch.records],
        dtype=np.float64,
    )
    baseline_hc50 = robust_hc50[:sample_count]
    eligible &= np.tile(baseline_hc50, len(CHECKPOINTS)) <= robust_hc50 + 1e-8

    scores = np.full(len(flat_sequences), np.inf, dtype=np.float64)
    for checkpoint_index, step in enumerate(CHECKPOINTS):
        start = checkpoint_index * sample_count
        stop = start + sample_count
        weights = preferences
        scaled = weights * (
            objectives[start:stop] - np.asarray(guidance_config.ideal_point)
        )
        temperature = guidance_config.smooth_temperature
        property_score = temperature * np.logaddexp.reduce(
            scaled / temperature,
            axis=1,
        )
        displacement = checkpoint_latents[step] - initial_latents
        distance_score = guidance_config.distance_weight * np.mean(
            np.square(displacement), axis=1,
        )
        scores[start:stop] = property_score + distance_score

    selected_sequences: list[str] = []
    selected_steps = np.zeros(sample_count, dtype=np.int32)
    selected_scores = np.full(sample_count, np.nan, dtype=np.float64)
    for row in range(sample_count):
        candidate_indices = [
            index * sample_count + row
            for index in range(len(CHECKPOINTS))
            if eligible[index * sample_count + row]
        ]
        if candidate_indices:
            best_index = min(candidate_indices, key=lambda index: scores[index])
            checkpoint_index = best_index // sample_count
            selected_sequences.append(flat_sequences[best_index])
            selected_steps[row] = CHECKPOINTS[checkpoint_index]
            selected_scores[row] = scores[best_index]
        else:
            selected_sequences.append(candidates[0][row])
    diagnostics = {
        "candidate_count": len(flat_sequences),
        "eligible_candidate_count": int(np.count_nonzero(eligible)),
        "hc50_rule": "candidate robust_log10_hc50 >= initial robust_log10_hc50",
        "quality_rule": "existing sequence, broad MIC/HC50, uncertainty and OOD rules",
        "selection_objective": "per-sequence smooth STCH score plus latent distance penalty",
        "fallback_count": int(np.count_nonzero(~np.isfinite(selected_scores))),
        "mean_selected_score": (
            float(np.nanmean(selected_scores))
            if np.any(np.isfinite(selected_scores)) else None
        ),
    }
    return tuple(selected_sequences), selected_steps, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-per-seed", type=int, default=512)
    parser.add_argument("--finalize-existing", action="store_true")
    args = parser.parse_args()
    if args.samples_per_seed < 1:
        parser.error("--samples-per-seed must be positive")
    if args.finalize_existing:
        if not OUTPUT.is_dir():
            raise FileNotFoundError(f"No existing pilot output at {OUTPUT}")
        config, _, provenance = _load_final_harvest_source(SOURCE)
        pairs = pd.read_csv(OUTPUT / "matched_sequences.csv")
        scored = pd.read_csv(OUTPUT / "scoring/latent_guidance/predictions.csv")
        previous_pairs = pd.read_csv(
            ROOT / "outputs/latent_guidance_pilot_01/matched_sequences.csv",
        )
        if len(previous_pairs) != len(pairs) or not (
            pairs.initial_sequence.astype(str).to_numpy()
            == previous_pairs.unguided_sequence.astype(str).to_numpy()
        ).all() or not (
            pairs.original_guided_sequence.astype(str).to_numpy()
            == previous_pairs.guided_sequence.astype(str).to_numpy()
        ).all():
            raise RuntimeError("Saved original-guidance cohort no longer matches this pilot")
        previous_report = json.loads(
            (ROOT / "outputs/latent_guidance_pilot_01/report.json").read_text(
                encoding="utf-8",
            ),
        )
        generation_runs = []
        for seed, frame in pairs.groupby("seed", sort=True):
            prior_seed = next(
                item for item in previous_report["generation_diagnostics"]
                if int(item["seed"]) == int(seed)
            )
            generation_runs.append({
                "seed": int(seed),
                "original_guided_diagnostics": prior_seed,
                "decoded_selection": {
                    "selected_checkpoint_counts": {
                        str(step): int((frame.selected_checkpoint == step).sum())
                        for step in CHECKPOINTS
                    },
                    "selected_identical_to_initial_count": int(
                        frame.selected_identical_to_initial.sum()
                    ),
                },
            })
        report = {
            "purpose": "paired pilot of decoded-sequence STCH selection on frozen experiment_05 models; no production output changed",
            "source_experiment": str(SOURCE),
            "source_manifest": provenance,
            "samples_per_seed": args.samples_per_seed,
            "seeds": list(SEEDS),
            "sampling": {
                "same_seed_and_initial_latent_draws_per_pair": True,
                "decoded_checkpoints": list(CHECKPOINTS),
                "selection_requires_existing_quality_rules": True,
                "selection_requires_robust_hc50_not_below_initial": True,
                "selection_fallback": "initial decoded sequence",
                "tchebycheff": asdict(replace(
                    TchebycheffConfig(**_known_kwargs(TchebycheffConfig, config["tchebycheff"])),
                    show_progress=False,
                )),
                "checkpoint_trajectory_tchebycheff": asdict(replace(
                    TchebycheffConfig(**_known_kwargs(TchebycheffConfig, config["tchebycheff"])),
                    steps=CHECKPOINTS[-1], min_steps=CHECKPOINTS[-1],
                    patience=CHECKPOINTS[-1], show_progress=False,
                )),
            },
            "generation_diagnostics": generation_runs,
            "original_guidance_sequence_source": str(
                ROOT / "outputs/latent_guidance_pilot_01/matched_sequences.csv"
            ),
            "original_guidance_pairing_verified": True,
            "generation_diagnostics_note": "Original-guidance telemetry is reused from the matching prior paired run; checkpoint counts are recovered from this pilot's saved pairs.",
            "external_scoring": "frozen esAMPMIC MIC and HemoPI2 HC50 predictors",
            "paired_external_metrics": _paired_summary(pairs, scored),
            "scoring_run": str(OUTPUT / "scoring/latent_guidance/run.json"),
        }
        (OUTPUT / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=_json_fallback) + "\n",
            encoding="utf-8",
        )
        LOGGER.info("Recovered pilot report from saved outputs: %s", OUTPUT / "report.json")
        return
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostic output: {OUTPUT}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config, run_summary, provenance = _load_final_harvest_source(SOURCE)
    base_dir = Path(config["project_root"])
    best = run_summary["best_checkpoint"]
    encoder_path = resolve_path(base_dir, best["encoder"])
    decoder_path = resolve_path(base_dir, best["decoder"])
    latent_dim = int(config["vae"]["latent_dim"])
    max_length = int(config["vae"]["decoder_max_length"] if "decoder_max_length" in config["vae"] else config["constraints"]["max_length"])
    update_config = VAEUpdateConfig(**_known_kwargs(VAEUpdateConfig, config["vae_update"]))
    guidance_config = replace(
        TchebycheffConfig(**_known_kwargs(TchebycheffConfig, config["tchebycheff"])),
        show_progress=False,
    )
    trajectory_config = replace(
        guidance_config,
        steps=CHECKPOINTS[-1],
        min_steps=CHECKPOINTS[-1],
        patience=CHECKPOINTS[-1],
    )
    objective = RobustObjectiveConfig(**config["predictor"]["robust_objectives"])
    generation_seed = int(config["generation"]["seed"])
    import tensorflow as tf
    set_global_determinism(generation_seed, tf)
    quality_config = CandidateQualityConfig(**_known_kwargs(CandidateQualityConfig, config["candidate_selection"]))
    generation = config["generation"]
    centres = _select_final_harvest_centres(
        Path(provenance["feedback_candidates_csv"]),
        cycle=int(best["cycle"]),
        count=int(config["vae"].get("latent_center_count", 256)),
        quality_config=quality_config,
        similarity_threshold=float(generation["diversity_identity_threshold"]),
    )
    workers, encoder = _make_workers(
        config, base_dir, encoder_path, decoder_path, latent_dim, max_length, objective,
    )
    constraints = ConstraintConfig(
        **_known_kwargs(ConstraintConfig, config.get("constraints", {})),
    )
    evaluator = CandidateEvaluator(
        property_predictor=workers[0].predictor,
        constraint_config=constraints,
    )
    output = OUTPUT
    output.mkdir(parents=True, exist_ok=False)

    pair_frames: list[pd.DataFrame] = []
    generation_runs: list[dict[str, object]] = []
    arms: dict[str, list[str]] = {method: [] for method in METHODS}
    centre_sequences = tuple(centres.sequence.astype(str))
    centre_origins = tuple(centres.latent_origin_id.astype(str))
    local_fraction = float(config["vae"].get("local_fraction", 0.5))
    local_scale = float(config["vae"].get("local_scale", 0.35))
    temperature = float(config["vae"].get("temperature", 0.85))
    for seed_index, seed in enumerate(SEEDS):
        sample_seed = generation_seed + 10_000_000 + seed_index * 104_729
        LOGGER.info("Generating paired cohort for seed %d (%d sequences per arm)", seed, args.samples_per_seed)
        common = {
            "encoder_path": encoder_path,
            "latent_center_sequences": centre_sequences,
            "latent_center_origin_ids": centre_origins,
            "latent_dim": latent_dim,
            "population_size": args.samples_per_seed,
            "max_length": max_length,
            "temperature": temperature,
            "feedback_max_length": update_config.feedback_max_length,
            "oversample_factor": 1,
            "local_fraction": local_fraction,
            "local_scale": local_scale,
            "max_batches": 1,
            "seed": sample_seed,
            "loaded_encoder": encoder,
            "loaded_decoder": workers[0].decoder,
            "guidance_workers": workers,
            "guidance_batch_size": int(generation["guidance_batch_size"]),
        }
        unguided = _generate_vae_population_result(
            decoder_path,
            property_predictor=workers[0].predictor,
            guidance_config=replace(guidance_config, enabled=False),
            checkpoint_steps=(0,),
            **common,
        )
        trajectory = _generate_vae_population_result(
            decoder_path,
            property_predictor=workers[0].predictor,
            guidance_config=trajectory_config,
            preference_offset=seed_index * args.samples_per_seed,
            checkpoint_steps=CHECKPOINTS,
            **common,
        )
        original_guided = _generate_vae_population_result(
            decoder_path,
            property_predictor=workers[0].predictor,
            guidance_config=guidance_config,
            preference_offset=seed_index * args.samples_per_seed,
            **common,
        )
        before = unguided.raw_sequences
        after = original_guided.raw_sequences
        if len(before) != args.samples_per_seed or len(after) != args.samples_per_seed:
            raise RuntimeError("Paired generation did not return the requested raw sequence count")
        if unguided.raw_sampled_latents is None or trajectory.raw_sampled_latents is None:
            raise RuntimeError("Generation did not preserve its paired initial latents")
        if not np.array_equal(unguided.raw_sampled_latents, trajectory.raw_sampled_latents):
            raise RuntimeError("Paired arms did not receive identical initial latent draws")
        checkpoint_latents = dict(trajectory.raw_checkpoint_latents)
        if tuple(sorted(checkpoint_latents)) != CHECKPOINTS:
            raise RuntimeError(
                f"Guidance stopped before all requested checkpoints: {sorted(checkpoint_latents)}"
            )
        if not np.array_equal(
            checkpoint_latents[0], unguided.raw_sampled_latents,
        ):
            raise RuntimeError("Step-zero checkpoint differs from the initial latent draw")
        initial_logits = np.asarray(
            workers[0].decoder.predict(unguided.raw_sampled_latents, verbose=0),
            dtype=np.float32,
        )[:, :max_length, :]
        initial_lengths = infer_decoder_lengths(initial_logits)
        candidates = {0: tuple(before)}
        for step in CHECKPOINTS[1:]:
            candidates[step] = tuple(sample_decoder(
                workers[0].decoder,
                checkpoint_latents[step],
                initial_lengths,
                temperature=temperature,
                seed=sample_seed + step,
            ))
        selected, selected_steps, selection_diagnostics = _select_decoded_sequences(
            candidates,
            checkpoint_latents,
            unguided.raw_sampled_latents,
            (
                np.arange(args.samples_per_seed, dtype=np.int32)
                + seed_index * args.samples_per_seed
            ) % len(guidance_config.preference_vectors),
            evaluator,
            quality_config,
            guidance_config,
        )
        arms["Initial"].extend(before)
        arms["OriginalGuided"].extend(after)
        arms["DecodedSelected"].extend(selected)
        pair_frames.append(pd.DataFrame({
            "seed": seed,
            "pair_index": np.arange(args.samples_per_seed),
            "initial_sequence": before,
            "original_guided_sequence": after,
            "decoded_selected_sequence": selected,
            "selected_checkpoint": selected_steps,
            "initial_length": [len(value) for value in before],
            "original_guided_length": [len(value) for value in after],
            "decoded_selected_length": [len(value) for value in selected],
            "selected_identical_to_initial": np.asarray(before) == np.asarray(selected),
            "selected_identical_to_original_guided": np.asarray(after) == np.asarray(selected),
        }))
        generation_runs.append({
            "seed": seed,
            "sample_seed": sample_seed,
            "original_guided_diagnostics": original_guided.latent_guidance["batches"][0],
            "checkpoint_trajectory_diagnostics": trajectory.latent_guidance["batches"][0],
            "unguided_length_summary": unguided.latent_guidance,
            "original_guided_length_summary": original_guided.latent_guidance,
            "decoded_selection": selection_diagnostics,
        })

    pairs = pd.concat(pair_frames, ignore_index=True)
    pairs.to_csv(output / "matched_sequences.csv", index=False)
    evaluator.close()
    count = len(pairs)
    for method, sequences in arms.items():
        column_name = {
            "Initial": "initial_sequences.csv",
            "OriginalGuided": "original_guided_sequences.csv",
            "DecodedSelected": "decoded_selected_sequences.csv",
        }[method]
        pd.DataFrame({"sequence": sequences}).to_csv(output / column_name, index=False)
    scorer_config = _write_scoring_config(output, count)
    subprocess.run(
        [
            "conda", "run", "--no-capture-output", "-n", "mic_hc50", "python", "-m",
            "amp_iterative_gen.analysis.compare.results.mic_hc50.analysis.run",
            "--config", str(scorer_config), "--experiment", "latent_guidance", "--overwrite",
        ],
        cwd=ROOT.parent,
        check=True,
    )
    scored = pd.read_csv(output / "scoring/latent_guidance/predictions.csv")
    report = {
        "purpose": "paired pilot of decoded-sequence STCH selection on frozen experiment_05 models; no production output changed",
        "source_experiment": str(SOURCE),
        "source_manifest": provenance,
        "samples_per_seed": args.samples_per_seed,
        "seeds": list(SEEDS),
        "sampling": {
            "local_fraction": local_fraction,
            "local_scale": local_scale,
            "centres": len(centre_sequences),
            "same_seed_and_initial_latent_draws_per_pair": True,
            "same_decoder_sampling_seed_per_pair": True,
            "tchebycheff": asdict(guidance_config),
            "decoded_checkpoints": list(CHECKPOINTS),
            "selection_requires_existing_quality_rules": True,
            "selection_requires_robust_hc50_not_below_initial": True,
            "selection_fallback": "initial decoded sequence",
        },
        "generation_diagnostics": generation_runs,
        "external_scoring": "frozen esAMPMIC MIC and HemoPI2 HC50 predictors",
        "paired_external_metrics": _paired_summary(pairs, scored),
        "scoring_run": str(output / "scoring/latent_guidance/run.json"),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=_json_fallback) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("Paired diagnostic complete: %s", output / "report.json")


if __name__ == "__main__":
    main()
