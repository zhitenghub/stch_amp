"""Run paired STCH-AMP generator development experiments."""

from __future__ import annotations

import argparse
from hashlib import blake2b, sha256
import json
import math
import subprocess
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from stch_amp.config_io import load_config, resolve_path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_CONFIG = ROOT / "outputs/experiment_05/intermediate/reproducibility/input_configs/iterative_generation.json"
DEFAULT_BASELINE_SUMMARY = ROOT / "outputs/experiment_05/analysis/figure_04_10000/comparison_summary.csv"
SEEDS = (3201, 3202, 3203)
ACTIVITY_CONFIG = ROOT / "stch_amp/configs/measured_activity.json"


def _file_digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def _resolve_experiment_paths(value: Any, output_root: Path) -> Any:
    if isinstance(value, dict):
        return {
            key: _resolve_experiment_paths(item, output_root)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_resolve_experiment_paths(item, output_root) for item in value]
    if isinstance(value, str):
        return value.replace("${AMP_OUTPUT_ROOT}", str(output_root))
    return value


def _run(command: list[str], *, cwd: Path, env: Mapping[str, str] | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=dict(env) if env else None, check=True)


def _joint_pass(frame: pd.DataFrame) -> np.ndarray:
    return (
        (frame["mic_sa_um"] <= 10.0)
        & (frame["mic_ec_um"] <= 10.0)
        & (frame["mic_pa_um"] <= 10.0)
        & (frame["hc50_um"] >= 100.0)
    ).to_numpy()


SCORE_COLUMNS = ("mic_sa_um", "mic_ec_um", "mic_pa_um", "hc50_um")


def _external_command(arguments: list[str], *, environment: str = "mic_hc50") -> None:
    conda = os.environ.get("CONDA_EXE", "/data/zzt/app/miniconda3/bin/conda")
    variables = os.environ.copy()
    variables.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        variables.setdefault(name, "2")
    _run([conda, "run", "--no-capture-output", "-n", environment, "python", *arguments], cwd=ROOT, env=variables)


def _external_assets(context: Mapping[str, Any], *, persist: bool = True) -> dict[str, Any]:
    preparation = context["config"]["external_evaluation"]
    base, root = context["base"], context["root"]
    model_dir = resolve_path(base, preparation["esampmic_model_dir"])
    paths = [model_dir / name for name in ("T5_Three_CNN_40.h5", "T5_Three_Bi_40.h5", "T5_Three_MB_40.h5")]
    paths += [resolve_path(base, preparation[key]) for key in
              ("prott5_weights_path", "prott5_tokenizer_path", "hemopi2_model_path")]
    paths += [model_dir.parent / "data" / f"{strain}_X_test_40.csv" for strain in ("SA", "EC", "PA")]
    paths += [ROOT / "analysis/compare/results/mic_hc50/analysis/esampmic.py",
              ROOT / "analysis/compare/results/mic_hc50/analysis/hemopi2.py",
              ROOT / "external/hemopi2/upstream/hemopi2_regression.py",
              ROOT / "external/hemopi2/upstream/Model/composition_calculate_hemopi2_2.py"]
    records = {str(p): _file_digest(p) for p in paths}
    fingerprint = sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    result = {"fingerprint": fingerprint, "assets": records}
    if not persist:
        return result
    path = root / "external_assets.json"
    if path.exists() and _read_json(path) != result:
        raise ValueError("External model assets changed. Resume is refused; use a new experiment directory.")
    _write_json(path, result)
    return result


def _external_hc_batches(context: Mapping[str, Any], sequences: list[str], batch_size: int) -> None:
    """Produce independent retained HC50 batches, bounding CPU concurrency."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    root, preparation = context["root"], context["config"]["external_evaluation"]
    chunks = [sequences[i:i + batch_size] for i in range(0, len(sequences), batch_size)]
    def run_batch(selected: list[str]) -> Path:
        key = sha256(("hc50\n" + "\n".join(selected)).encode()).hexdigest()[:20]
        job = root / "external_queries" / key
        job.mkdir(parents=True, exist_ok=True)
        input_path, output_path = job / "input.csv", job / "hc50.csv"
        if not output_path.exists():
            pd.DataFrame({"sequence": selected}).to_csv(input_path, index=False)
            _external_command(["-m", "analysis.compare.results.mic_hc50.analysis.hemopi2",
                              "--input", str(input_path), "--output", str(output_path), "--root",
                              str(resolve_path(context["base"], preparation["hemopi2_model_path"]).parents[1]),
                              "--work-dir", str(job / "hemopi2_work")])
        return output_path
    workers = min(int(preparation.get("query_workers", 8)), os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_batch, selected) for selected in chunks]
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            print(f"HC50 retained batches ready: {i}/{len(chunks)}", flush=True)


def _external_query(
    context: Mapping[str, Any], sequences: list[str], *, kind: str, purpose: str,
) -> pd.DataFrame:
    """Query unique valid sequences in resumable, retained subprocess batches."""
    root, config = context["root"], context["config"]
    canonical = set("ACDEFGHIKLMNPQRSTVWY")
    sequences = sorted(set(sequences))
    if any(not 3 <= len(s) <= 40 or not set(s).issubset(canonical) for s in sequences):
        raise ValueError("External query contains an invalid sequence; no truncation or replacement is allowed.")
    columns = list(SCORE_COLUMNS[:3]) if kind == "mic" else ["hc50_um"]
    cache_path = root / f"external_{kind}_cache.csv"
    cache = pd.read_csv(cache_path) if cache_path.exists() else pd.DataFrame(columns=["sequence", *columns])
    for column in columns:
        cache[column] = pd.to_numeric(cache[column], errors="raise").astype(float)
    missing = [s for s in sequences if s not in set(cache["sequence"])]
    ledger_path = root / "query_ledger.json"
    ledger = _read_json(ledger_path) if ledger_path.exists() else {"queries": []}
    _write_json(ledger_path, ledger)
    batch_size = int(config["external_evaluation"]["query_batch_size"]) * (4 if kind == "mic" else 1)
    preparation = config["external_evaluation"]
    if kind == "hc50" and missing:
        _external_hc_batches(context, missing, batch_size)
    for start in range(0, len(missing), batch_size):
        selected = missing[start:start + batch_size]
        key = sha256((kind + "\n" + "\n".join(selected)).encode()).hexdigest()[:20]
        job = root / "external_queries" / key
        job.mkdir(parents=True, exist_ok=True)
        input_path, output_path = job / "input.csv", job / f"{kind}.csv"
        pd.DataFrame({"sequence": selected}).to_csv(input_path, index=False)
        if not output_path.exists():
            if kind == "mic":
                embed_path = job / "embeddings.npy"
                if not embed_path.exists():
                    _external_command(["-m", "analysis.compare.results.mic_hc50.analysis.esampmic", "embed",
                                      "--input", str(input_path), "--output", str(embed_path), "--model-dir",
                                      str(resolve_path(context["base"], preparation["prott5_weights_path"]).parent),
                                      "--batch-size", "64", "--device", "auto"])
                _external_command(["-m", "analysis.compare.results.mic_hc50.analysis.esampmic", "predict",
                                  "--input", str(input_path), "--output", str(output_path), "--embeddings", str(embed_path),
                                  "--esampmic-root", str(resolve_path(context["base"], preparation["esampmic_model_dir"]).parent),
                                  "--batch-size", "64"])
            elif kind == "hc50":
                _external_command(["-m", "analysis.compare.results.mic_hc50.analysis.hemopi2",
                                  "--input", str(input_path), "--output", str(output_path), "--root",
                                  str(resolve_path(context["base"], preparation["hemopi2_model_path"]).parents[1]),
                                  "--work-dir", str(job / "hemopi2_work")])
            else:
                raise ValueError("External model kind must be mic or hc50.")
        values = pd.read_csv(output_path)
        if values["sequence"].tolist() != selected or not set(columns).issubset(values):
            raise ValueError(f"Misaligned external model output: {output_path}")
        scores = values[columns].to_numpy(dtype=float)
        if not np.isfinite(scores).all() or np.any(scores <= 0):
            raise ValueError(f"Nonpositive/nonfinite external model output: {output_path}")
        cache = pd.concat([cache, values[["sequence", *columns]]], ignore_index=True).drop_duplicates("sequence")
        cache[columns] = cache[columns].astype(float)
        temporary = cache_path.with_suffix(".pending.csv")
        cache.to_csv(temporary, index=False)
        temporary.replace(cache_path)
        if not any(item["output"] == str(output_path) for item in ledger["queries"]):
            ledger["queries"].append({"kind": kind, "purpose": purpose, "n": len(selected), "output": str(output_path), "sha256": _file_digest(output_path)})
        _write_json(ledger_path, ledger)
        print(f"External {kind} {purpose}: {min(start + batch_size, len(missing))}/{len(missing)}", flush=True)
    return pd.DataFrame({"sequence": sequences}).merge(cache, on="sequence", validate="one_to_one")


def _external_score_rows(context: Mapping[str, Any], rows: pd.DataFrame, purpose: str) -> pd.DataFrame:
    """Cache unique external inferences, then backfill every sample_id including duplicates."""
    if rows["sample_id"].duplicated().any():
        raise ValueError("Audit sample_id must be unique.")
    valid = rows["sequence"].map(lambda s: isinstance(s, str) and 3 <= len(s) <= 40 and set(s).issubset(set("ACDEFGHIKLMNPQRSTVWY")))
    sequences = rows.loc[valid, "sequence"].tolist()
    if sequences:
        mic = _external_query(context, sequences, kind="mic", purpose=purpose)
        hc = _external_query(context, sequences, kind="hc50", purpose=purpose)
        lookup = mic.merge(hc, on="sequence", validate="one_to_one")
    else:
        lookup = pd.DataFrame(columns=["sequence", *SCORE_COLUMNS])
    result = rows.merge(lookup, on="sequence", how="left", validate="many_to_one")
    for column in SCORE_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="raise").astype(float)
    result["scoreable"] = valid.to_numpy()
    result["scored"] = result[list(SCORE_COLUMNS)].notna().all(axis=1)
    return result


def _copy_verified_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if _file_digest(destination) != _file_digest(source):
            raise ValueError(f"Refusing to overwrite a different experiment artifact: {destination}")
        return
    shutil.copy2(source, destination)


def _generation_source(context: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    settings = context["config"]["experiment"]
    if "source_dir" in context:
        directory = Path(context["source_dir"])
        source = _resolve_experiment_paths(_read_json(directory / "intermediate/reproducibility/input_configs/iterative_generation.json"), directory)
        checkpoint = _read_json(directory / "generation/best_checkpoint.json")
        return source, checkpoint
    source = _resolve_experiment_paths(_read_json(resolve_path(context["base"], settings["source_config"])), ROOT / "outputs/experiment_05")
    checkpoint = _read_json(resolve_path(context["base"], settings["best_checkpoint"]))
    return source, checkpoint


def _save_queue(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or any(not np.array_equal(saved[name], values) for name, values in arrays.items()):
                raise ValueError(f"Existing fixed queue differs from reconstructed queue: {path}")
        return
    np.savez_compressed(path, **arrays)


def _decode_queue(
    context: Mapping[str, Any], queue_path: Path, *, decoder_path: Path,
    latent_output_path: Path | None = None,
    conditions: np.ndarray | None = None,
) -> pd.DataFrame:
    """Decode frozen latents once with reproducible row seeds; never optimize or score."""
    import tensorflow as tf
    from stch_amp.reproducibility import configure_visible_gpus
    from stch_amp.gen_iter import _load_vae_models
    from stch_amp.vae.decoder_utils import infer_decoder_lengths, sample_decoder

    configure_visible_gpus(tf)
    source, _ = _generation_source(context)
    _, decoder = _load_vae_models(None, decoder_path,
        latent_dim=int(source["vae"]["latent_dim"]), max_length=40)
    with np.load(queue_path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    latents = arrays["latents"]
    inputs = [latents, conditions] if conditions is not None else latents
    lengths = infer_decoder_lengths(np.asarray(decoder.predict(inputs, batch_size=128, verbose=0)))
    sequences = sample_decoder(decoder, latents, lengths,
        temperature=float(source["vae"]["temperature"]), row_seeds=arrays["row_seeds"],
        sampling_mode="stateless_gumbel", conditions=conditions)
    extra = {"initial_scored_sequence": np.asarray(sequences, dtype=str),
             "scored_sequence": np.asarray(sequences, dtype=str),
             "best_step": np.zeros(len(latents), dtype=np.int32), "scored_length": lengths,
             "sampling_mode": np.asarray(["stateless_gumbel_retained"] * len(latents), dtype=str)}
    if latent_output_path is not None:
        _save_queue(latent_output_path, {**arrays, "optimized_latents": latents,
                                       "decoded_lengths": lengths, **extra})
    return pd.DataFrame({"sample_id": arrays["sample_id"], "seed": arrays["seed"],
        "sequence": sequences, "latent_origin_id": arrays["latent_origin_id"],
        "row_seed": arrays["row_seeds"], "preference_index": arrays["preference_index"],
        "decoded_length": lengths, **extra})


def _paired_gate(
    context: Mapping[str, Any], control: pd.DataFrame, treatment: pd.DataFrame, *, count: int, gradient: bool = False,
    all_species_improvement: bool = False,
    hc50_median_min_um: float | None = None,
) -> dict[str, Any]:
    expected = count * 3
    if any(len(table) != expected or table["sample_id"].duplicated().any() or not table["scored"].all() for table in (control, treatment)):
        return {"passed": False, "reason": "Incomplete or unscoreable full paired cohort.", "expected": expected,
                "control_rows": len(control), "treatment_rows": len(treatment),
                "control_unscored": int((~control["scored"]).sum()), "treatment_unscored": int((~treatment["scored"]).sum())}
    if set(control["sample_id"]) != set(treatment["sample_id"]):
        return {"passed": False, "reason": "Full sample_id sets differ; no intersection-only gate is allowed."}
    aligned = control[["sample_id", "seed", *SCORE_COLUMNS]].merge(
        treatment[["sample_id", *SCORE_COLUMNS]], on="sample_id", suffixes=("_control", "_treatment"), validate="one_to_one")
    ratios, confidence = {}, {}
    settings = context["config"]["acceptance"]
    for column in SCORE_COLUMNS:
        ratios[column] = float(treatment[column].median() / control[column].median())
    rng = np.random.default_rng(91373)
    iterations = int(context["config"]["experiment"]["bootstrap_iterations"])
    mic_columns = ("mic_sa_um", "mic_ec_um", "mic_pa_um") if all_species_improvement else ("mic_sa_um", "mic_pa_um")
    for column in mic_columns:
        differences = np.log10(aligned[f"{column}_treatment"]) - np.log10(aligned[f"{column}_control"])
        by_seed = [differences.loc[aligned["seed"] == seed].to_numpy() for seed in sorted(aligned["seed"].unique())]
        if len(by_seed) != 3 or any(len(group) != count for group in by_seed):
            return {"passed": False, "reason": "A seed does not contain the complete preregistered paired count."}
        draws = np.empty(iterations)
        for i in range(iterations):
            groups = [by_seed[int(j)] for j in rng.integers(0, 3, 3)]
            draws[i] = np.mean(np.concatenate([group[rng.integers(0, len(group), len(group))] for group in groups]))
        interval = np.quantile(draws, [0.025, 0.975])
        confidence[column] = {"mean_log10_difference": float(differences.mean()), "ci95": interval.tolist(), "upper_below_zero": bool(interval[1] < 0)}
    unique = {"control": float(control["sequence"].nunique() / len(control)), "treatment": float(treatment["sequence"].nunique() / len(treatment))}
    joint = {"control": float(_joint_pass(control).mean()), "treatment": float(_joint_pass(treatment).mean())}
    passed = all(confidence[column]["upper_below_zero"] for column in confidence)
    passed &= ratios["mic_ec_um"] <= settings["ec_median_ratio_max"]
    if hc50_median_min_um is None:
        passed &= ratios["hc50_um"] >= settings["hc50_median_ratio_min"]
    else:
        if not math.isfinite(hc50_median_min_um) or hc50_median_min_um <= 0.:
            raise ValueError("HC50 median target must be positive and finite.")
        passed &= float(treatment.hc50_um.median()) >= hc50_median_min_um
    if not gradient:
        passed &= all(ratios[column] <= settings["sa_pa_median_ratio_max"] for column in mic_columns)
        passed &= unique["treatment"] >= unique["control"] and joint["treatment"] >= joint["control"]
    return {"passed": bool(passed), "complete_paired_rows": len(aligned), "median_ratios": ratios,
            "paired_mean_log10_bootstrap": confidence, "unique_fraction": unique, "joint_pass_fraction": joint,
            "hc50_acceptance": {"mode": "absolute_target" if hc50_median_min_um is not None else "relative_protection",
                                 "minimum_median_um": hc50_median_min_um},
            "interpretation": "外部预测下的开发比较"}


def _score_cohorts(context: Mapping[str, Any], rows: pd.DataFrame) -> pd.DataFrame:
    """Use unique query IDs across arms, then restore the unchanged pairing IDs."""
    queries = rows.copy()
    queries["paired_sample_id"] = queries["sample_id"]
    queries["sample_id"] = queries["arm"].astype(str) + ":" + queries["sample_id"].astype(str)
    result = _external_score_rows(context, queries, "iteration_diagnostic")
    result["sample_id"] = result.pop("paired_sample_id")
    return result


def _measured_generator_prepare(context: Mapping[str, Any]) -> dict[str, Any]:
    """Fine-tune the current generator on real AMP sequences, without proxy rewards."""
    from stch_amp.vae.vae_update import sample_empirical_activity_sequences
    root = context["root"]
    source, frozen = _generation_source(context)
    reference = Path(context.get("reference_dir", ROOT / "outputs/stch_activity_center_sampling_three_species"))
    source_dir = Path(context.get("source_dir", ROOT / "outputs/experiment_05"))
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
    for split_seed in range(7747, 7847):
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
    activity_fraction = float(context.get("activity_fraction", .5))
    if not math.isfinite(activity_fraction) or not 0 < activity_fraction <= 1:
        raise ValueError("Measured activity fraction must be finite and in (0, 1].")
    active_count = round(4000 * activity_fraction)
    plans = {
        "ordinary": sample_empirical_activity_sequences(ordinary_pools, count=4000, excluded_sequences=(), seed=7847),
        "activity": sample_empirical_activity_sequences(active_pools, count=active_count, excluded_sequences=(), seed=7847)
                  + sample_empirical_activity_sequences(ordinary_pools, count=4000-active_count, excluded_sequences=(), seed=7848),
    }
    template = _read_json(source_dir / "intermediate/reproducibility/input_configs/pretrain_vae.json")
    configurations, candidates, plan_hashes = {}, {}, {}
    for arm in context.get("training_arms", ("ordinary", "activity")):
        sequences = plans[arm]
        plan = root / f"{arm}_resampling.csv"; pd.DataFrame({"sequence": sequences}).to_csv(plan, index=False)
        plan_hashes[str(plan)] = _file_digest(plan)
        cfg = json.loads(json.dumps(template)); cfg["project_root"] = str(ROOT)
        cfg["data"].update(pretrain_csv=str(data_path), fixed_split_path=str(data_path), training_resampling_path=str(plan), minimum_length=3, maximum_length=40, max_sequences=None)
        cfg["model"].update(beta=float(source["vae_update"]["beta"]), residue_weight=.5)
        cfg["training"].update(seed=7733, epochs=6, minimum_epochs=6, snapshot_epochs=[1, 3, 6], batch_size=512,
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
        "effective_epoch_rows": 4000, "activity_epoch_fraction": active_count/4000,
        "initial_weights": {name: frozen[name] for name in ("encoder", "decoder")},
        "generated_sequences_used_for_training": False, "internal_property_reward_used": False,
        "external_prediction_labels_used_for_training": False, "measured_labels_used_only_to_define_activity_pool": True,
        "sampling_protocol": "original 50% global / 50% feedback-center local, same center IDs/noise/seeds across weights"}
    _write_json(root / "prepare.json", result); return result


def _measured_tradeoff_prepare(context: Mapping[str, Any]) -> dict[str, Any]:
    """Short, low-rate continuation with original versus rule-compliant real pools."""
    from stch_amp.vae.vae_update import sample_empirical_activity_sequences
    from stch_amp.sequence.sequence_constraints import ConstraintConfig, evaluate_sequence
    from stch_amp.gen_iter import _known_kwargs
    root = context["root"]
    previous = ROOT / "outputs/stch_direct_measured_activity"
    original = _read_json(previous / "prepare.json")
    if _file_digest(Path(original["data"])) != original["data_sha256"]:
        raise ValueError("Original measured training data changed.")
    source, _ = _generation_source(context)
    constraints = ConstraintConfig(**_known_kwargs(ConstraintConfig, source["constraints"]))
    data = pd.read_csv(original["data"]).fillna({"eligible_species": ""})
    data["rule_feasible"] = [evaluate_sequence(s, constraints).feasible for s in data.sequence]
    data_path = root / "fixed_data.csv"; data.to_csv(data_path, index=False)
    checkpoint = previous / "models/activity/checkpoints/epoch_003"
    completed = _read_json(previous / "models/activity/completed.json")
    for kind in ("encoder", "decoder"):
        path = checkpoint / f"{kind}.keras"
        if completed["artifacts"].get(str(path)) != _file_digest(path):
            raise ValueError("Starting epoch-3 checkpoint changed.")
    configurations, candidates, plan_hashes, sizes = {}, {}, {}, {}
    species = {"SA": "Staphylococcus aureus", "EC": "Escherichia coli", "PA": "Pseudomonas aeruginosa"}
    for arm, restrict in (("gentle_control", False), ("rule_aware", True)):
        train = data.loc[data.Split.eq("train") & (data.rule_feasible if restrict else True)]
        ordinary = {"ordinary": tuple((row.sequence, int(row.SimilarityGroup)) for row in train.itertuples(index=False) if row.pool == "ordinary_amp")}
        active = {name: tuple((row.sequence, int(row.SimilarityGroup)) for row in train.itertuples(index=False)
                             if short in row.eligible_species.split("|")) for short, name in species.items()}
        if not ordinary["ordinary"] or any(not pool for pool in active.values()):
            raise ValueError("A gentle measured pool is empty.")
        sampled = sample_empirical_activity_sequences(active, count=2000, excluded_sequences=(), seed=7951)
        sampled += sample_empirical_activity_sequences(ordinary, count=2000, excluded_sequences=(), seed=7952)
        plan = root / f"{arm}_resampling.csv"; pd.DataFrame({"sequence": sampled}).to_csv(plan, index=False)
        plan_hashes[str(plan)] = _file_digest(plan)
        cfg = _read_json(previous / "configs/activity.json")
        cfg["data"].update(pretrain_csv=str(data_path), fixed_split_path=str(data_path), training_resampling_path=str(plan))
        cfg["training"].update(seed=7950, learning_rate=1e-5, epochs=2, minimum_epochs=2, snapshot_epochs=[1, 2],
            initial_encoder_path=str(checkpoint / "encoder.keras"), initial_decoder_path=str(checkpoint / "decoder.keras"),
            output_dir=str(root / "models" / arm))
        path = root / "configs" / f"{arm}.json"; _write_json(path, cfg); configurations[arm] = str(path)
        sizes[arm] = {"active_training_unique": int(train.pool.eq("measured_active").sum()),
                      "ordinary_training_unique": int(train.pool.eq("ordinary_amp").sum()),
                      "active_by_species": {short: len(active[name]) for short, name in species.items()}}
        for epoch in (1, 2): candidates[f"{arm}_step{epoch}"] = str(root / "models" / arm / "checkpoints" / f"epoch_{epoch:03d}")
    result = {"status": "complete", "data": str(data_path), "data_sha256": _file_digest(data_path),
        "configs": configurations, "config_hashes": {arm: _file_digest(Path(path)) for arm, path in configurations.items()},
        "resampling_hashes": plan_hashes, "evaluation_candidates": candidates, "training_pools": sizes,
        "initial_checkpoint": str(checkpoint), "optimizer_state_restored": False, "is_exact_original_epoch_resume": False,
        "learning_rate": 1e-5, "additional_epochs": 2, "effective_epoch_rows": 4000,
        "validation_split_unchanged": True, "sequence_rules_unchanged": True,
        "hc50_acceptance": {"mode": "median_target", "minimum_median_um": 100., "per_sequence_joint_target_um": 100.},
        "external_scores_used_for_training": False}
    _write_json(root / "prepare.json", result); return result


def _measured_activity_trial(output: Path, stage: str, *, gentle_activity: bool = False) -> dict[str, Any]:
    """Train measured-activity VAE variants, then evaluate complete paired output batches."""
    config, base = load_config(ACTIVITY_CONFIG)
    root = output.resolve(); root.mkdir(parents=True, exist_ok=True)
    context = {"config": config, "base": base, "root": root}
    source, frozen = _generation_source(context)
    reference = ROOT / "outputs/stch_activity_center_sampling_three_species"
    metadata = _read_json(ROOT / "outputs/experiment_05/training/vae/vae_metadata.json")
    inputs = [Path(__file__), ACTIVITY_CONFIG, ROOT / "stch_amp/train.py", ROOT / "stch_amp/vae/seq_vae.py",
        ROOT / "stch_amp/vae/decoder_utils.py", ROOT / "stch_amp/gen_iter.py", Path(metadata["pretrain_csv"]),
        ROOT / "outputs/experiment_05/intermediate/reproducibility/input_configs/pretrain_vae.json",
        ROOT / "outputs/experiment_05/training/vae/encoder.keras", ROOT / "outputs/experiment_05/training/vae/decoder.keras",
        Path(frozen["encoder"]), Path(frozen["decoder"]), reference / "predictions.csv", reference / "prepare.json",
        reference / "measured_references.csv"]
    inputs += [ROOT / "outputs/experiment_05/training/properties/mic_split_manifest.csv", reference / "activity_centers.csv"]
    inputs += [reference / f"queues/control_{seed}.npz" for seed in SEEDS]
    if gentle_activity:
        previous = ROOT / "outputs/stch_direct_measured_activity"
        inputs += [previous / name for name in ("fixed_data.csv", "prepare.json", "configs/activity.json", "models/activity/completed.json")]
        inputs += [previous / f"models/activity/checkpoints/epoch_003/{name}.keras" for name in ("encoder", "decoder")]
    signature = {"inputs": {str(p): _file_digest(p) for p in inputs},
                 "external_models": _external_assets(context)["fingerprint"],
                 "protocol": "measured_activity_gentle_hc50_target_v2" if gentle_activity else "current_vae_direct_measured_activity_v2"}
    if _read_json(resolve_path(base, config["external_evaluation"]["reference_assets"]))["fingerprint"] != signature["external_models"]:
        raise ValueError("Measured reference predictions use a different external model version.")
    signature_path = root / "input_signature.json"
    if signature_path.exists() and _read_json(signature_path) != signature:
        raise ValueError("VAE measured inputs/code changed; choose a new output directory.")
    if not signature_path.exists(): _write_json(signature_path, signature)
    if stage in {"prepare", "all"} and not (root / "prepare.json").exists():
        prepare = _measured_tradeoff_prepare if gentle_activity else _measured_generator_prepare
        prepare(context)
    prepared = _read_json(root / "prepare.json")
    if _file_digest(Path(prepared["data"])) != prepared["data_sha256"]:
        raise ValueError("Fixed measured data changed.")
    for arm, path in prepared["configs"].items():
        if _file_digest(Path(path)) != prepared["config_hashes"][arm]: raise ValueError("Repair configuration changed.")
    for path, digest in prepared.get("resampling_hashes", {}).items():
        if _file_digest(Path(path)) != digest: raise ValueError("Measured training resampling plan changed.")
    candidates = prepared.get("evaluation_candidates", {arm: str(root / "models" / arm) for arm in prepared["configs"]})
    queue_role = "control"
    if stage == "prepare": return prepared
    if stage in {"train", "all"}:
        records = {}
        for arm, path in prepared["configs"].items():
            directory = root / "models" / arm
            record_path = directory / "completed.json"
            if not record_path.exists():
                _external_command(["-m", "stch_amp.train", "--config", path], environment="iter")
                model_metadata = _read_json(directory / "vae_metadata.json")
                if model_metadata["config_sha256"] != _file_digest(Path(path)): raise ValueError("Trained measured config differs.")
                artifacts = [directory / name for name in ("encoder.keras", "decoder.keras", "vae_metadata.json", "vae_training_log.csv")]
                artifacts += [p for p in (directory / "checkpoints").glob("**/*") if p.is_file()]
                _write_json(record_path, {"artifacts": {str(p): _file_digest(p) for p in artifacts}})
            record = _read_json(record_path)
            for p, digest in record["artifacts"].items():
                if _file_digest(Path(p)) != digest: raise ValueError("Completed measured training artifact changed.")
            records[arm] = record
        _write_json(root / "training.json", {"status": "complete", "arms": records})
    if stage in {"generate", "score", "report", "all"}:
        training = _read_json(root / "training.json")
        if training["status"] != "complete": raise ValueError("Repair training is incomplete.")
        for record in training["arms"].values():
            for p, digest in record["artifacts"].items():
                if _file_digest(Path(p)) != digest: raise ValueError("Repair weights changed after training.")
    if stage in {"generate", "all"}:
        import tensorflow as tf
        from stch_amp.gen_iter import _load_vae_models, _known_kwargs
        from stch_amp.sequence.fasta_utils import encode_sequences
        from stch_amp.sequence.sequence_constraints import ConstraintConfig, evaluate_sequence
        from stch_amp.reproducibility import configure_visible_gpus, set_global_determinism
        configure_visible_gpus(tf)
        constraints = ConstraintConfig(**_known_kwargs(ConstraintConfig, source["constraints"]))
        tables = []
        for arm, candidate_path in candidates.items():
            directory = root / "generation" / arm; directory.mkdir(parents=True, exist_ok=True)
            model_dir = Path(candidate_path)
            encoder, _ = _load_vae_models(model_dir / "encoder.keras", model_dir / "decoder.keras", latent_dim=64, max_length=40)
            for seed in SEEDS:
                csv_path = directory / f"seed_{seed}.csv"; record_path = directory / f"seed_{seed}_record.json"
                queue_path = directory / f"seed_{seed}_queue.npz"; snapshot = directory / f"seed_{seed}_latents.npz"
                if not csv_path.exists():
                    set_global_determinism(seed, tf)
                    with np.load(reference / f"queues/{queue_role}_{seed}.npz", allow_pickle=False) as saved:
                        arrays = {name: saved[name] for name in saved.files}
                    local = arrays["sampling_scope"] == "local"
                    mean, logvar, _ = encoder.predict(encode_sequences(arrays["center_sequence"][local].tolist(), 40), batch_size=128, verbose=0)
                    latents = arrays["latents"].copy()
                    latents[local] = np.asarray(mean) + float(source["vae"]["local_scale"]) * np.exp(.5 * np.asarray(logvar)) * arrays["local_noise"][local]
                    if not np.isfinite(latents).all(): raise ValueError("Measured encoder produced non-finite sampling latents.")
                    _save_queue(queue_path, {**arrays, "latents": latents.astype(np.float32)})
                    data = _decode_queue(context, queue_path, decoder_path=model_dir / "decoder.keras",
                        latent_output_path=snapshot)
                    for name in ("sampling_scope", "center_sequence", "center_species", "center_group"): data[name] = arrays[name]
                    data["basic_feasible"] = [evaluate_sequence(s, constraints).feasible for s in data.sequence]
                    data.assign(arm=arm).to_csv(csv_path, index=False)
                    _write_json(record_path, {"csv": _file_digest(csv_path), "queue": _file_digest(queue_path), "snapshot": _file_digest(snapshot)})
                if _read_json(record_path) != {"csv": _file_digest(csv_path), "queue": _file_digest(queue_path), "snapshot": _file_digest(snapshot)}:
                    raise ValueError("Repair generation cohort changed.")
                data = pd.read_csv(csv_path, keep_default_na=False)
                if len(data) != 512 or data.sample_id.duplicated().any() or not data.sequence.equals(data.scored_sequence):
                    raise ValueError("Incomplete measured output; no replacements allowed.")
                tables.append(data)
            del encoder
        pd.concat(tables, ignore_index=True).to_csv(root / "cohorts.csv", index=False)
    if stage in {"score", "all"}:
        _validate_measured_outputs(root, reference, tuple(candidates), queue_role=queue_role)
        for name in ("external_mic_cache.csv", "external_hc50_cache.csv"):
            if not (root / name).exists(): _copy_verified_file(resolve_path(base, config["external_evaluation"]["reference_caches"][name]), root / name)
        rows = pd.read_csv(root / "cohorts.csv", keep_default_na=False)
        if len(rows) != 1536 * len(candidates) or rows.duplicated(["arm", "sample_id"]).any(): raise ValueError("Incomplete complete-output measured cohorts.")
        scored = _score_cohorts(context, rows)
        old = pd.read_csv(reference / "predictions.csv", keep_default_na=False)
        reference_arms = (("control", "original_sampling"),)
        references = [old.loc[old.arm.eq(name)].assign(arm=label) for name, label in reference_arms]
        pd.concat([*references, scored], ignore_index=True).to_csv(root / "predictions.csv", index=False)
    if stage in {"report", "all"}:
        from stch_amp.generation.candidate_selection import _DiversityIndex
        rows = pd.read_csv(root / "predictions.csv", keep_default_na=False)
        cohorts = _validate_measured_outputs(root, reference, tuple(candidates), queue_role=queue_role)
        pd.testing.assert_frame_equal(rows.loc[rows.arm.isin(candidates), cohorts.columns].reset_index(drop=True), cohorts)
        for column in SCORE_COLUMNS: rows[column] = pd.to_numeric(rows[column].replace("", np.nan), errors="raise")
        known = pd.read_csv(reference / "measured_references.csv")
        measured_data = pd.read_csv(prepared["data"])
        memory_references = {
            "training": set(known.loc[known.is_training, "Sequence"]),
            "heldout": set(known.loc[known.is_heldout, "Sequence"]),
            "measured_training": set(measured_data.loc[measured_data.Split.eq("train"), "sequence"]),
            "measured_validation": set(measured_data.loc[measured_data.Split.eq("validation"), "sequence"]),
        }
        for role, sequences in memory_references.items():
            index = _DiversityIndex(float(source["generation"]["diversity_identity_threshold"]))
            for s in sorted(sequences): index.add(s)
            rows[f"exact_{role}_match"] = rows.sequence.isin(sequences)
            rows[f"near_{role}_match"] = rows.sequence.map(lambda s: not index.accepts(s) if s else False)
        groups = {name: frame for name, frame in rows.groupby("arm", sort=False)}
        baseline_names = ("original_sampling",)
        if set(groups) != {*baseline_names, *candidates} or any(len(frame) != 1536 for frame in groups.values()):
            raise ValueError("Incomplete measured report groups.")
        summary = [{"arm": name, "n": len(frame), "n_scored": int(frame.scored.sum()), "unique_fraction": float(frame.sequence.nunique()/len(frame)),
            "basic_feasible_fraction": float(frame.basic_feasible.mean()), "joint_pass_fraction": float(_joint_pass(frame).mean()),
            **{f"median_{column}": float(frame[column].median()) for column in SCORE_COLUMNS},
            **{f"{kind}_{role}_match_fraction": float(frame[f"{kind}_{role}_match"].mean()) for kind in ("exact", "near") for role in memory_references}}
            for name, frame in groups.items()]
        pd.DataFrame(summary).to_csv(root / "summary.csv", index=False)
        rows.to_csv(root / "memorization_audit.csv", index=False)
        gates = {}
        for arm in candidates:
            gates[arm] = {}
            for baseline in baseline_names:
                gate = _paired_gate(context, groups[baseline], groups[arm], count=512, all_species_improvement=True,
                    hc50_median_min_um=100. if gentle_activity else None)
                protected = groups[arm].basic_feasible.mean() >= groups[baseline].basic_feasible.mean()
                protected &= (_joint_pass(groups[arm]) & groups[arm].basic_feasible.to_numpy(dtype=bool)).mean() >= (_joint_pass(groups[baseline]) & groups[baseline].basic_feasible.to_numpy(dtype=bool)).mean()
                gate["basic_quality_protected"] = bool(protected); gate["passed"] = bool(gate["passed"] and protected)
                gates[arm][baseline] = gate
        result = {"status": "complete", "rows": len(rows), "gates": gates,
            "passing_arms": [arm for arm in gates if all(gate["passed"] for gate in gates[arm].values())],
            "memory_review_required": True, "feedback_training_run": False, "full_10000_run": False,
            "hc50_policy": "median>=100 uM; per-sequence joint targets retained" if gentle_activity else "relative protection",
            "interpretation": "External-prediction development comparison; complete outputs only. Generator improvements require complete external evaluation."}
        _write_json(root / "report.json", result); return result
    return {"status": "complete", "stage": stage, "full_10000_run": False}


def _activity_charge_full_batch(
    output: Path, stage: str, *, seed: int, context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect frozen-generator outputs by basic rules, then score the entire cohort."""
    from stch_amp.gen_iter import _known_kwargs
    from stch_amp.sequence.sequence_constraints import ConstraintConfig, evaluate_sequence

    root = output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if context is None:
        config, base = load_config(ACTIVITY_CONFIG)
        context = {"config": config, "base": base, "root": root}
        previous = ROOT / "outputs/stch_direct_measured_activity"
        model = previous / "models/activity/checkpoints/epoch_006"
        center_path = ROOT / "outputs/stch_activity_center_sampling_three_species/control_centers.csv"
        source_dir = ROOT / "outputs/experiment_05"
    else:
        context = {**context, "root": root}
        config, base = context["config"], context["base"]
        model = Path(context["model_dir"])
        center_path = Path(context["reference_dir"]) / "control_centers.csv"
        source_dir = Path(context["source_dir"])
    source, _ = _generation_source(context)
    # The maximum physically possible charge is L; this disables only the upper veto.
    constraints = ConstraintConfig(**{
        **_known_kwargs(ConstraintConfig, source["constraints"]),
        "max_net_charge": float(source["constraints"]["max_length"]),
    })
    assets = _external_assets(context)
    if _read_json(resolve_path(base, config["external_evaluation"]["reference_assets"]))["fingerprint"] != assets["fingerprint"]:
        raise ValueError("External model version differs from the comparison reference.")
    if seed in SEEDS:
        raise ValueError("Use a fresh generation seed, distinct from the pilot seeds.")
    inputs = [Path(__file__), ACTIVITY_CONFIG, center_path, source_dir / "intermediate/reproducibility/input_configs/iterative_generation.json",
              DEFAULT_BASELINE_SUMMARY, ROOT / "outputs/experiment_05/analysis/figure_04_10000/scoring/experiment_05/predictions.csv",
              ROOT / "stch_amp/vae/decoder_utils.py",
              ROOT / "stch_amp/sequence/sequence_constraints.py",
              model / "encoder.keras", model / "decoder.keras"]
    completed = _read_json(model.parent.parent / "completed.json")["artifacts"]
    for name in ("encoder", "decoder"):
        path = model / f"{name}.keras"
        if completed.get(str(path)) != _file_digest(path):
            raise ValueError("Selected checkpoint differs from the completed training record.")
    signature = {"protocol": "activity_ep6_charge_descriptive_full_batch_v2", "seed": seed,
                 "target": 10000, "max_proposals": 100352, "proposal_batch": 512,
                 "constraints": asdict(constraints), "local_fraction": .5,
                 "local_scale": float(source["vae"]["local_scale"]),
                 "temperature": float(source["vae"]["temperature"]),
                 "external_models": assets["fingerprint"],
                 "inputs": {str(p): _file_digest(p) for p in inputs}}
    path = root / "input_signature.json"
    if path.exists() and _read_json(path) != signature:
        raise ValueError("Frozen full-batch inputs changed; use a new output directory.")
    _write_json(path, signature)
    _write_json(root / "external_assets.json", assets)
    if stage == "prepare":
        return {"status": "ready", "vae_updates": 0, "output": str(root)}
    cohort_path = root / "cohorts.csv"
    if stage in {"generate", "all"} and not cohort_path.exists():
        import tensorflow as tf
        from stch_amp.gen_iter import _load_vae_models
        from stch_amp.reproducibility import configure_visible_gpus, set_global_determinism
        from stch_amp.sequence.fasta_utils import encode_sequences
        configure_visible_gpus(tf)
        set_global_determinism(seed, tf)
        encoder, _ = _load_vae_models(model / "encoder.keras", model / "decoder.keras", latent_dim=64, max_length=40)
        centers = pd.read_csv(center_path).sequence.tolist()
        mean, logvar, _ = encoder.predict(encode_sequences(centers, 40), batch_size=128, verbose=0)
        mean, std = np.asarray(mean), np.exp(.5 * np.asarray(logvar))
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError("Nonfinite local centers.")
        rng = np.random.default_rng(seed)
        parts = []
        accepted = 0
        for start in range(0, signature["max_proposals"], 512):
            ids = rng.integers(len(centers), size=256)
            latents = np.concatenate([rng.normal(size=(256, 64)),
                mean[ids] + signature["local_scale"] * std[ids] * rng.normal(size=(256, 64))]).astype(np.float32)
            queue = {"latents": latents, "row_seeds": rng.integers(0, 2**31, size=512, dtype=np.int64),
                "sample_id": np.asarray([f"full:{seed}:{start+i}" for i in range(512)]),
                "seed": np.full(512, seed), "latent_origin_id": np.asarray(["global"]*256 + [str(i) for i in ids]),
                "preference_index": np.arange(start, start+512)}
            directory = root / "proposals" / f"batch_{start:06d}"
            queue_path = directory / "queue.npz"
            _save_queue(queue_path, queue)
            data = _decode_queue(context, queue_path, decoder_path=model / "decoder.keras",
                )
            evaluations = [evaluate_sequence(s, constraints) for s in data.sequence]
            data["basic_feasible"] = [item.feasible for item in evaluations]
            data["net_charge"] = [item.metrics.get("net_charge", np.nan) for item in evaluations]
            data["charge_above_8"] = data.net_charge > 8
            data["rule_reasons"] = ["|".join(item.reasons) for item in evaluations]
            data["sampling_scope"] = ["global"]*256 + ["local"]*256
            data["accepted"] = False
            eligible = data.index[data.basic_feasible & data.sequence.str.len().between(3, 40)]
            selected = eligible[:10000-accepted]
            data.loc[selected, "accepted"] = True
            data.to_csv(directory / "outputs.csv", index=False)
            parts.append(data.loc[selected].copy())
            accepted += len(selected)
            print(f"Frozen full batch: {accepted}/10000 accepted, {start+512} proposals", flush=True)
            if accepted == 10000:
                break
        if accepted != 10000:
            raise RuntimeError("Proposal budget exhausted; no external-score selection or silent supplementation.")
        rows = pd.concat(parts, ignore_index=True).assign(arm="activity_ep6_charge_descriptive")
        rows.to_csv(cohort_path, index=False)
        _write_json(root / "generation.json", {"cohort_sha256": _file_digest(cohort_path),
            "proposals": start+512, "outputs": 10000, "vae_updates": 0,
            "selection": "first basic-compliant draws; no property-score selection",
            "proposal_artifacts": {str(p): _file_digest(p) for p in (root / "proposals").glob("*/*") if p.is_file()}})
    if not cohort_path.exists():
        raise ValueError("Generate the full cohort before scoring/reporting.")
    record = _read_json(root / "generation.json")
    for artifact, digest in record["proposal_artifacts"].items():
        if _file_digest(Path(artifact)) != digest:
            raise ValueError("Proposal audit artifact changed.")
    if _file_digest(cohort_path) != record["cohort_sha256"]:
        raise ValueError("Full cohort changed after generation.")
    rows = pd.read_csv(cohort_path, keep_default_na=False)
    if len(rows) != 10000 or rows.sample_id.duplicated().any() or not rows.sequence.equals(rows.scored_sequence):
        raise ValueError("Incomplete or mismatched full output cohort.")
    if stage in {"score", "all"}:
        for name in ("external_mic_cache.csv", "external_hc50_cache.csv"):
            if not (root / name).exists():
                _copy_verified_file(resolve_path(base, config["external_evaluation"]["reference_caches"][name]), root / name)
        predictions = _score_cohorts(context, rows)
        predictions.to_csv(root / "predictions.csv", index=False)
        _write_json(root / "scoring.json", {"predictions_sha256": _file_digest(root / "predictions.csv")})
    if stage in {"report", "all"}:
        prediction_path = root / "predictions.csv"
        if _file_digest(prediction_path) != _read_json(root / "scoring.json")["predictions_sha256"]:
            raise ValueError("Prediction artifact changed.")
        scored = pd.read_csv(prediction_path, keep_default_na=False)
        pd.testing.assert_frame_equal(scored[rows.columns], rows)
        scores = scored[list(SCORE_COLUMNS)].to_numpy(dtype=float)
        if not scored.scored.all() or not np.isfinite(scores).all() or (scores <= 0).any():
            raise ValueError("All 10000 outputs must have complete positive external scores.")
        baseline = pd.read_csv(DEFAULT_BASELINE_SUMMARY)
        old = baseline.loc[baseline.method.eq("OurMethod")].iloc[0]
        third = baseline.loc[~baseline.method.isin(["OurMethod", "Random", "HMAMP", "SoftPrompt-MCLAMP"])]
        best = {c: {"method": str(third.loc[third[f"median_{c}"].idxmin(), "method"]),
                    "median_um": float(third[f"median_{c}"].min())} for c in SCORE_COLUMNS[:3]}
        medians = {c: float(scored[c].median()) for c in SCORE_COLUMNS}
        joint = float(_joint_pass(scored).mean())
        original = pd.read_csv(ROOT / "outputs/experiment_05/analysis/figure_04_10000/scoring/experiment_05/predictions.csv")
        original = original.loc[original.method.eq("OurMethod")]
        unique_fraction = float(rows.sequence.nunique()/10000)
        gates = {"unique_fraction_at_least_baseline": unique_fraction >= original.sequence.nunique()/len(original),
                 "all_mic_better_than_best_third_party": all(medians[c] < best[c]["median_um"] for c in best),
                 "hc50_median_at_least_100": medians["hc50_um"] >= 100.,
                 "joint_rate_at_least_baseline": joint >= float(old.joint_pass_percent)/100.}
        result = {"status": "complete", "n_scored": 10000, "vae_updates": 0,
            "median_um": medians, "best_third_party_per_species": best, "gates": gates,
            "passed": all(gates.values()), "unique_fraction": float(rows.sequence.nunique()/10000),
            "joint_pass_fraction": joint, "hc50_pass_fraction": float((scored.hc50_um >= 100).mean()),
            "charge_above_8_fraction": float(rows.charge_above_8.mean()),
            "generation": record, "interpretation": "外部预测下的开发比较；电荷上限仅记录，其他基础规则保留"}
        baseline = pd.concat([baseline, pd.DataFrame([{"method": "STCH-AMP_activity_ep6_charge_descriptive", "n_scored": 10000,
            **{f"median_{c}": medians[c] for c in SCORE_COLUMNS}, "n_joint_pass": int(_joint_pass(scored).sum()),
            "joint_pass_percent": joint*100}])], ignore_index=True)
        baseline.to_csv(root / "comparison_summary.csv", index=False)
        _write_json(root / "report.json", result)
        return result
    return {"status": "complete", "stage": stage, "vae_updates": 0}


def _validate_measured_outputs(root: Path, reference: Path, arms: Sequence[str], *, queue_role: str = "activity") -> pd.DataFrame:
    """Verify frozen, complete paired cohorts before any external query."""
    parts = []
    for arm in arms:
        directory = root / "generation" / arm
        for seed in SEEDS:
            csv_path = directory / f"seed_{seed}.csv"
            queue_path = directory / f"seed_{seed}_queue.npz"
            snapshot = directory / f"seed_{seed}_latents.npz"
            if _read_json(directory / f"seed_{seed}_record.json") != {"csv": _file_digest(csv_path), "queue": _file_digest(queue_path), "snapshot": _file_digest(snapshot)}:
                raise ValueError("Repair generated output changed.")
            frame = pd.read_csv(csv_path, keep_default_na=False)
            if len(frame) != 512 or frame.sample_id.duplicated().any() or not frame.arm.eq(arm).all() or not frame.seed.eq(seed).all() or not frame.best_step.eq(0).all():
                raise ValueError("Incomplete or optimized measured cohort.")
            if not frame.sequence.equals(frame.scored_sequence) or not np.array_equal(frame.sequence.str.len(), frame.decoded_length):
                raise ValueError("Repair output was resampled or lengths changed.")
            with np.load(queue_path, allow_pickle=False) as queue, np.load(snapshot, allow_pickle=False) as saved, np.load(reference / f"queues/{queue_role}_{seed}.npz", allow_pickle=False) as original:
                for name in ("sample_id", "row_seeds", "local_noise", "center_sequence", "center_species", "sampling_scope"):
                    if not np.array_equal(queue[name], original[name]): raise ValueError("Repair paired sampling protocol changed.")
                global_rows = original["sampling_scope"] == "global"
                if not np.array_equal(queue["latents"][global_rows], original["latents"][global_rows]) or not np.array_equal(saved["optimized_latents"], queue["latents"]):
                    raise ValueError("Repair global latents changed or latent optimization occurred.")
                if not np.array_equal(frame.sample_id, queue["sample_id"]) or not np.array_equal(frame.row_seed, queue["row_seeds"]):
                    raise ValueError("Repair CSV pairing differs from its queue.")
            parts.append(frame)
    expected = pd.concat(parts, ignore_index=True)
    actual = pd.read_csv(root / "cohorts.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(actual, expected)
    return actual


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


def _measured_activity_pipeline(source_dir: Path, stage: str, *, seed: int) -> dict[str, Any]:
    """Post-iteration measured fine-tuning, frozen harvest and external acceptance."""
    source_dir = source_dir.resolve()
    config, base = load_config(ACTIVITY_CONFIG)
    root = source_dir / "training/measured_activity"
    reference = root / "reference"
    context = {"config": config, "base": base, "root": root,
               "source_dir": source_dir, "reference_dir": reference, "training_arms": ("activity",),
               "activity_fraction": config.get("experiment", {}).get("activity_fraction", 1.)}
    if seed in SEEDS:
        raise ValueError("Final generation requires a seed distinct from pilot seeds.")
    for path in (DEFAULT_BASELINE_SUMMARY,
                 ROOT / "outputs/experiment_05/analysis/figure_04_10000/scoring/experiment_05/predictions.csv"):
        if not path.is_file():
            raise FileNotFoundError(f"Unified external comparison reference missing: {path}")
    assets = _external_assets(context, persist=False)
    if _read_json(resolve_path(base, config["external_evaluation"]["reference_assets"]))["fingerprint"] != assets["fingerprint"]:
        raise ValueError("External models differ from the saved unified comparison.")
    for value in config["external_evaluation"]["reference_caches"].values():
        if not resolve_path(base, value).is_file():
            raise FileNotFoundError(f"External score cache missing: {value}")
    executable = Path(os.environ.get("CONDA_EXE", "/data/zzt/app/miniconda3/bin/conda")).resolve()
    if not (executable.parent.parent / "envs/mic_hc50/bin/python").is_file():
        raise FileNotFoundError("External scoring requires the existing mic_hc50 conda environment.")
    if stage == "check":
        return {"status": "ready", "stage": stage, "external_model_fingerprint": assets["fingerprint"],
                "protocol": "iteration best -> measured activity fine-tuning -> frozen 10000 -> external acceptance"}
    root.mkdir(parents=True, exist_ok=True)
    source, best = _generation_source(context)
    if int(source["vae"]["latent_dim"]) != 64 or not np.isclose(float(source["vae"]["local_fraction"]), .5):
        raise ValueError("Integrated measured activity uses the validated 64-dimensional, 50% local sampling protocol.")
    if not math.isfinite(float(source["vae"]["local_scale"])) or float(source["vae"]["local_scale"]) <= 0:
        raise ValueError("Integrated local sampling requires a positive finite scale.")
    for kind in ("encoder", "decoder"):
        path = Path(best[kind])
        if best.get(f"{kind}_sha256", _file_digest(path)) != _file_digest(path):
            raise ValueError("Iteration best-checkpoint weights changed.")
    snapshot = source_dir / "intermediate/reproducibility/input_configs"
    feedback = Path(best.get("feedback_candidates_csv", source_dir / "intermediate/cycles" / f"cycle_{int(best['cycle']):03d}/update_candidates.csv"))
    inputs = [Path(__file__), ACTIVITY_CONFIG, ROOT / "stch_amp/train.py", ROOT / "stch_amp/vae/seq_vae.py",
              ROOT / "stch_amp/vae/decoder_utils.py", snapshot / "pretrain_vae.json", snapshot / "iterative_generation.json",
              source_dir / "generation/best_checkpoint.json", Path(best["encoder"]), Path(best["decoder"]), feedback,
              source_dir / "training/properties/mic_split_manifest.csv", source_dir / "training/properties/hc50_split_manifest.csv"]
    signature = {"protocol": "post_iteration_measured_activity_v1", "seed": seed,
                 "external_models": assets["fingerprint"], "inputs": {str(p): _file_digest(p) for p in inputs}}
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
        _external_command(["-m", "stch_amp.train", "--config", prepared["configs"]["activity"]], environment="iter")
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
    if stage == "train":
        return {"status": "complete", "stage": stage, "candidate_checkpoint": selected, "promoted": False}
    output = source_dir / "analysis/measured_activity/full_10000"
    result = _activity_charge_full_batch(output, stage, seed=seed, context={**context, "model_dir": model})
    if stage in {"report", "all"}:
        acceptance = {"status": "complete", "passed": bool(result["passed"]), "promoted": bool(result["passed"]),
                      "report": str(output / "report.json"), "candidate_checkpoint": selected,
                      "interpretation": "外部预测下的开发比较；未通过则不替换原迭代最佳权重"}
        _write_json(source_dir / "analysis/measured_activity/acceptance.json", acceptance)
        if result["passed"]:
            _write_json(source_dir / "generation/measured_activity_checkpoint.json", {**selected, "acceptance": str(output / "report.json")})
        result["promoted"] = bool(result["passed"])
    result["report_path"] = str(output / "report.json")
    return result


def _activity_sampling_factorial(experiment: Path, output: Path, stage: str) -> dict[str, Any]:
    """Compare measured-activity fractions and sampling scopes without changing the main route."""
    source_dir = experiment.resolve()
    root = output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config, base = load_config(ACTIVITY_CONFIG)
    reference = source_dir / "training/measured_activity"
    context = {"config": config, "base": base, "root": root, "source_dir": source_dir}
    source, best = _generation_source(context)
    seeds = (5301, 5302, 5303)
    if int(source["vae"]["latent_dim"]) != 64 or not np.isclose(float(source["vae"]["local_fraction"]), .5):
        raise ValueError("The factorial control requires the existing 64-dimensional 50% local sampler.")
    baseline = reference / "models/activity"
    original_config = reference / "configs/activity.json"
    fixed = pd.read_csv(reference / "fixed_data.csv", keep_default_na=False)
    if len(fixed.sequence.unique()) != len(fixed) or set(fixed.Split) != {"train", "validation"}:
        raise ValueError("The shared measured split is invalid.")
    if set(fixed.loc[fixed.Split.eq("train"), "SimilarityGroup"]) & set(fixed.loc[fixed.Split.eq("validation"), "SimilarityGroup"]):
        raise ValueError("Measured split has family leakage.")
    original = _read_json(original_config)
    original_prepared = _read_json(reference / "prepare.json")
    if _file_digest(reference / "fixed_data.csv") != original_prepared["data_sha256"]:
        raise ValueError("The baseline's measured training dataset changed.")
    if _file_digest(original_config) != original_prepared["config_hashes"]["activity"]:
        raise ValueError("The baseline's original configuration changed.")
    for path, sha in original_prepared["resampling_hashes"].items():
        if _file_digest(Path(path)) != sha:
            raise ValueError("The original exposure plan changed.")
    if original["training"]["epochs"] != 6 or original["training"]["seed"] != 7733:
        raise ValueError("The factorial requires the validated six-epoch baseline.")
    for kind in ("encoder", "decoder"):
        if Path(original["training"][f"initial_{kind}_path"]).resolve() != Path(best[kind]).resolve():
            raise ValueError("Baseline and new training do not share the same initial checkpoint.")
    baseline_record = _read_json(baseline / "completed.json")
    for name, sha in baseline_record["artifacts"].items():
        if _file_digest(Path(name)) != sha:
            raise ValueError("Baseline training artifacts changed.")
    if _read_json(baseline / "vae_metadata.json")["config_sha256"] != _file_digest(original_config):
        raise ValueError("Baseline training configuration does not match its metadata.")
    plan50 = pd.read_csv(reference / "activity_resampling.csv")
    if len(plan50) != 4000 or plan50.sequence.isin(set(fixed.loc[fixed.pool.eq("measured_active"), "sequence"])).sum() != 2000:
        raise ValueError("Baseline is not a 50% measured-activity exposure plan.")
    files = [Path(__file__), ACTIVITY_CONFIG, ROOT / "stch_amp/train.py", ROOT / "stch_amp/vae/seq_vae.py",
        ROOT / "stch_amp/vae/decoder_utils.py", reference / "fixed_data.csv", original_config,
        reference / "activity_resampling.csv", reference / "reference/control_centers.csv",
        reference / "reference/measured_references.csv",
        source_dir / "generation/best_checkpoint.json",
        source_dir / "intermediate/reproducibility/input_configs/iterative_generation.json",
        reference / "models/activity/completed.json", Path(best["encoder"]), Path(best["decoder"])]
    signature = {"protocol": "activity_fraction_sampling_scope_2x2_v1", "seeds": seeds,
                 "inputs": {str(p): _file_digest(p) for p in files},
                 "external_models": _external_assets(context)["fingerprint"]}
    signature["seeds"] = list(seeds)
    signature_path = root / "input_signature.json"
    if signature_path.exists() and _read_json(signature_path) != signature:
        raise ValueError("Factorial inputs changed; use a new output directory.")
    _write_json(signature_path, signature)
    prepared_path = root / "prepare.json"
    if not prepared_path.exists():
        if stage not in {"prepare", "all"}:
            raise ValueError("Run factorial prepare first.")
        from stch_amp.vae.vae_update import sample_empirical_activity_sequences
        train = fixed.loc[fixed.Split.eq("train") & fixed.pool.eq("measured_active")]
        species = {"SA": "Staphylococcus aureus", "EC": "Escherichia coli", "PA": "Pseudomonas aeruginosa"}
        pools = {name: tuple((row.sequence, int(row.SimilarityGroup)) for row in train.itertuples(index=False)
                            if short in row.eligible_species.split("|")) for short, name in species.items()}
        sequences = sample_empirical_activity_sequences(pools, count=4000, excluded_sequences=(), seed=7847)
        if len(sequences) != 4000 or not set(sequences) <= set(train.sequence):
            raise ValueError("100% activity exposure plan includes non-active or held-out sequences.")
        plan = root / "high100_resampling.csv"
        pd.DataFrame({"sequence": sequences}).to_csv(plan, index=False)
        new_config = json.loads(json.dumps(original))
        new_config["data"]["training_resampling_path"] = str(plan)
        new_config["training"]["output_dir"] = str(root / "models/high100")
        config_path = root / "configs/high100.json"
        _write_json(config_path, new_config)
        prepared = {"config": str(config_path), "config_sha256": _file_digest(config_path),
            "plan": str(plan), "plan_sha256": _file_digest(plan), "baseline_model": str(baseline / "checkpoints/epoch_006"),
            "new_model": str(root / "models/high100/checkpoints/epoch_006"),
            "active_training_sequences": len(train), "ordinary_training_sequences": int((fixed.Split.eq("train") & fixed.pool.eq("ordinary_amp")).sum()),
            "baseline_reused": True, "new_training_jobs": 1, "training_exposures_per_epoch": 4000,
            "epochs": 6, "frozen_epoch": 6, "seeds": list(seeds), "rows_per_seed_per_arm": 512,
            "arms": ["high50_mixed", "high50_global", "high100_mixed", "high100_global"],
            "species_draw_quotas": {name: 4000 // 3 + int(i < 4000 % 3) for i, name in enumerate(sorted(pools))},
            "external_scores_used_for_training_or_sequence_selection": False,
            "scope": "2x2 pilot only; no automatic 10000 expansion or main-route replacement"}
        _write_json(prepared_path, prepared)
    prepared = _read_json(prepared_path)
    if _file_digest(Path(prepared["config"])) != prepared["config_sha256"] or _file_digest(Path(prepared["plan"])) != prepared["plan_sha256"]:
        raise ValueError("Prepared factorial training inputs changed.")
    if stage == "prepare":
        return {"status": "ready", **prepared}
    model_root = root / "models/high100"
    completion = model_root / "completed.json"
    if stage in {"train", "all"} and not completion.exists():
        _external_command(["-m", "stch_amp.train", "--config", prepared["config"]], environment="iter")
        if _read_json(model_root / "vae_metadata.json")["config_sha256"] != prepared["config_sha256"]:
            raise ValueError("100% activity training used a different configuration.")
        artifacts = [model_root / name for name in ("encoder.keras", "decoder.keras", "vae_metadata.json", "vae_training_log.csv")]
        artifacts += [p for p in (model_root / "checkpoints").glob("**/*") if p.is_file()]
        _write_json(completion, {"artifacts": {str(p): _file_digest(p) for p in artifacts}})
    if not completion.exists():
        raise ValueError("100% activity training has not completed.")
    for name, sha in _read_json(completion)["artifacts"].items():
        if _file_digest(Path(name)) != sha:
            raise ValueError("Factorial trained assets changed.")
    if stage == "train":
        return {"status": "complete", "stage": stage, "new_training_jobs": 1}
    if stage in {"generate", "all"}:
        import tensorflow as tf
        from stch_amp.reproducibility import configure_visible_gpus, set_global_determinism
        from stch_amp.gen_iter import _load_vae_models, _known_kwargs
        from stch_amp.sequence.fasta_utils import encode_sequences
        from stch_amp.sequence.sequence_constraints import ConstraintConfig, evaluate_sequence
        configure_visible_gpus(tf)
        constraints = ConstraintConfig(**{**_known_kwargs(ConstraintConfig, source["constraints"]),
                                          "max_net_charge": float(source["constraints"]["max_length"])})
        centers = pd.read_csv(reference / "reference/control_centers.csv").sequence.tolist()
        tables = []
        for training, path in (("high50", prepared["baseline_model"]), ("high100", prepared["new_model"])):
            model = Path(path)
            encoder, _ = _load_vae_models(model / "encoder.keras", model / "decoder.keras", latent_dim=64, max_length=40)
            mean, logvar, _ = encoder.predict(encode_sequences(centers, 40), batch_size=128, verbose=0)
            mean, std = np.asarray(mean), np.exp(.5 * np.asarray(logvar))
            for seed in seeds:
                set_global_determinism(seed, tf)
                rng = np.random.default_rng(seed)
                global_latents = rng.normal(size=(512, 64)).astype(np.float32)
                ids = rng.integers(len(centers), size=256)
                local_noise = rng.normal(size=(256, 64)).astype(np.float32)
                row_seeds = rng.integers(0, 2**31, size=512, dtype=np.int64)
                for scope in ("mixed", "global"):
                    arm = f"{training}_{scope}"
                    directory = root / "generation" / arm
                    directory.mkdir(parents=True, exist_ok=True)
                    csv = directory / f"seed_{seed}.csv"
                    queue_path = directory / f"seed_{seed}_queue.npz"
                    record_path = directory / f"seed_{seed}_record.json"
                    if not csv.exists():
                        latents = global_latents.copy()
                        if scope == "mixed":
                            latents[256:] = mean[ids] + float(source["vae"]["local_scale"]) * std[ids] * local_noise
                        if not np.isfinite(latents).all():
                            raise ValueError("Nonfinite factorial sampling latents.")
                        arrays = {"latents": latents, "row_seeds": row_seeds, "seed": np.full(512, seed),
                            "sample_id": np.asarray([f"factorial:{seed}:{i}" for i in range(512)]),
                            "latent_origin_id": np.asarray(["global"] * 512 if scope == "global" else ["global"] * 256 + [str(i) for i in ids]),
                            "preference_index": np.arange(512)}
                        _save_queue(queue_path, arrays)
                        data = _decode_queue(context, queue_path, decoder_path=model / "decoder.keras")
                        evaluations = [evaluate_sequence(s, constraints) for s in data.sequence]
                        data["basic_feasible"] = [value.feasible for value in evaluations]
                        data["rule_reasons"] = ["|".join(value.reasons) for value in evaluations]
                        data["sampling_scope"] = ["global"] * 512 if scope == "global" else ["global"] * 256 + ["local"] * 256
                        data["arm"] = arm
                        data.to_csv(csv, index=False)
                        _write_json(record_path, {"csv": _file_digest(csv), "queue": _file_digest(queue_path)})
                    if _read_json(record_path) != {"csv": _file_digest(csv), "queue": _file_digest(queue_path)}:
                        raise ValueError("Factorial sampling outputs changed.")
                    data = pd.read_csv(csv, keep_default_na=False)
                    if len(data) != 512 or data.sample_id.duplicated().any() or not data.sequence.equals(data.scored_sequence):
                        raise ValueError("Incomplete factorial outputs; no replacements allowed.")
                    tables.append(data)
            del encoder
        pd.concat(tables, ignore_index=True).to_csv(root / "cohorts.csv", index=False)
        _write_json(root / "generation.json", {"cohorts_sha256": _file_digest(root / "cohorts.csv")})
    cohort_path = root / "cohorts.csv"
    if _file_digest(cohort_path) != _read_json(root / "generation.json")["cohorts_sha256"]:
        raise ValueError("Factorial cohorts changed.")
    cohorts = pd.read_csv(cohort_path, keep_default_na=False)
    if len(cohorts) != 6144 or cohorts.duplicated(["arm", "sample_id"]).any():
        raise ValueError("Incomplete 2x2 factorial cohorts.")
    restored = []
    for arm in prepared["arms"]:
        for seed in seeds:
            directory = root / "generation" / arm
            csv = directory / f"seed_{seed}.csv"
            queue = directory / f"seed_{seed}_queue.npz"
            record = _read_json(directory / f"seed_{seed}_record.json")
            if record != {"csv": _file_digest(csv), "queue": _file_digest(queue)}:
                raise ValueError("A factorial row or latent queue changed before evaluation.")
            restored.append(pd.read_csv(csv, keep_default_na=False))
    keys = ["arm", "seed", "sample_id"]
    pd.testing.assert_frame_equal(cohorts.sort_values(keys).reset_index(drop=True),
        pd.concat(restored, ignore_index=True).sort_values(keys).reset_index(drop=True))
    for seed in seeds:
        queues = {}
        for arm in prepared["arms"]:
            with np.load(root / "generation" / arm / f"seed_{seed}_queue.npz", allow_pickle=False) as values:
                queues[arm] = {name: values[name] for name in values.files}
        if not np.array_equal(queues["high50_global"]["latents"], queues["high100_global"]["latents"]):
            raise ValueError("Global starting latents differ between training groups.")
        if not np.array_equal(queues["high50_mixed"]["latent_origin_id"], queues["high100_mixed"]["latent_origin_id"]):
            raise ValueError("Local center IDs differ between training groups.")
        for training in ("high50", "high100"):
            if not np.array_equal(queues[f"{training}_mixed"]["latents"][:256], queues[f"{training}_global"]["latents"][:256]):
                raise ValueError("Shared global rows have different starting latents.")
    for seed in seeds:
        parts = {arm: frame.sort_values("sample_id").reset_index(drop=True)
                 for arm, frame in cohorts.loc[cohorts.seed.eq(seed)].groupby("arm")}
        control = parts["high50_mixed"]
        for frame in parts.values():
            if len(frame) != 512 or frame.sample_id.tolist() != control.sample_id.tolist() or frame.row_seed.tolist() != control.row_seed.tolist():
                raise ValueError("Factorial paired row IDs or decoder seeds differ.")
        for training in ("high50", "high100"):
            mixed, global_rows = parts[f"{training}_mixed"], parts[f"{training}_global"]
            selected = mixed.sampling_scope.eq("global")
            if mixed.loc[selected, "sequence"].tolist() != global_rows.loc[selected, "sequence"].tolist():
                raise ValueError("Shared global sampling rows decoded differently.")
    if stage in {"score", "all"}:
        _score_cohorts(context, cohorts).to_csv(root / "predictions.csv", index=False)
        _write_json(root / "scoring.json", {"predictions_sha256": _file_digest(root / "predictions.csv")})
    if stage in {"report", "all"}:
        path = root / "predictions.csv"
        if _file_digest(path) != _read_json(root / "scoring.json")["predictions_sha256"]:
            raise ValueError("Factorial external predictions changed.")
        scored = pd.read_csv(path, keep_default_na=False)
        pd.testing.assert_frame_equal(scored[cohorts.columns], cohorts)
        for column in SCORE_COLUMNS:
            scored[column] = pd.to_numeric(scored[column], errors="coerce")
        valid_scores = np.isfinite(scored[list(SCORE_COLUMNS)]).all(axis=1) & scored[list(SCORE_COLUMNS)].gt(0).all(axis=1)
        if not np.array_equal(valid_scores, scored.scored.to_numpy(dtype=bool)):
            raise ValueError("Factorial scored flags disagree with finite positive external predictions.")
        summary = []
        groups = {arm: frame for arm, frame in scored.groupby("arm")}
        reference_rows = pd.read_csv(reference / "reference/measured_references.csv")
        heldout_sequences = set(reference_rows.loc[reference_rows.is_heldout, "Sequence"])
        for arm, frame in groups.items():
            complete = bool(frame.scored.all())
            summary.append({"arm": arm, "n": len(frame), "n_scored": int(frame.scored.sum()),
                "unique_fraction": frame.sequence.nunique()/len(frame), "basic_feasible_fraction": float(frame.basic_feasible.mean()),
                "joint_pass_fraction": float(_joint_pass(frame).mean()) if complete else None,
                "exact_training_match_fraction": float(frame.sequence.isin(set(fixed.loc[fixed.Split.eq('train'), 'sequence'])).mean()),
                "exact_validation_match_fraction": float(frame.sequence.isin(set(fixed.loc[fixed.Split.eq('validation'), 'sequence'])).mean()),
                "exact_heldout_match_fraction": float(frame.sequence.isin(heldout_sequences).mean()),
                **{f"median_{c}": float(pd.to_numeric(frame[c], errors='coerce').median()) for c in SCORE_COLUMNS}})
        pd.DataFrame(summary).to_csv(root / "summary.csv", index=False)
        contrasts = {"training_effect_mixed": ("high50_mixed", "high100_mixed"),
            "training_effect_global": ("high50_global", "high100_global"),
            "sampling_effect_high50": ("high50_mixed", "high50_global"),
            "sampling_effect_high100": ("high100_mixed", "high100_global"),
            "combined_vs_current": ("high50_mixed", "high100_global")}
        gates = {}
        for name, (before, after) in contrasts.items():
            if not groups[before].scored.all() or not groups[after].scored.all():
                gates[name] = {"passed": False, "reason": "Incomplete external scoring; no subset-only gate allowed."}
                continue
            for c in SCORE_COLUMNS:
                for frame in (groups[before], groups[after]):
                    frame[c] = pd.to_numeric(frame[c], errors='raise')
            gate = _paired_gate(context, groups[before], groups[after], count=512, hc50_median_min_um=100.)
            gate["basic_quality_protected"] = bool(groups[after].basic_feasible.mean() >= groups[before].basic_feasible.mean())
            gate["passed"] = bool(gate["passed"] and gate["basic_quality_protected"])
            gates[name] = gate
        result = {"status": "complete", "rows": len(scored), "contrasts": gates,
            "source_experiment": str(source_dir), "baseline_reused": True,
            "automatic_main_route_change": False, "full_10000_run": False,
            "pilot_gate": "SA/PA median improvement>=10% with negative paired log CI upper bound; EC<=5% deterioration; HC50 median>=100; unique/joint/basic rates protected",
            "interpretation": "外部预测下的开发对照；完整输出保留，未达门槛不等于没有局部收益"}
        _write_json(root / "report.json", result)
        return result
    return {"status": "complete", "stage": stage, "full_10000_run": False}


def _checkpoint_audit_cohorts(root: Path, arms: Sequence[str], seeds: Sequence[int]) -> pd.DataFrame:
    """Restore all saved audit rows and validate paired randomness before scoring."""
    parts = []
    for arm in arms:
        for seed in seeds:
            directory = root / "generation" / arm
            csv = directory / f"seed_{seed}.csv"
            queue = directory / f"seed_{seed}_queue.npz"
            if _read_json(directory / f"seed_{seed}_record.json") != {"csv": _file_digest(csv), "queue": _file_digest(queue)}:
                raise ValueError("Checkpoint audit CSV or queue changed.")
            frame = pd.read_csv(csv, keep_default_na=False)
            if len(frame) != 512 or frame.sample_id.duplicated().any() or not frame.sequence.equals(frame.scored_sequence):
                raise ValueError("Incomplete checkpoint audit outputs; no replacement sampling allowed.")
            parts.append(frame)
    for seed in seeds:
        reference = None
        for arm in arms:
            with np.load(root / "generation" / arm / f"seed_{seed}_queue.npz", allow_pickle=False) as saved:
                q = {name: saved[name] for name in saved.files}
            if reference is None:
                reference = q
            elif any(not np.array_equal(q[name], reference[name]) for name in
                     ("sample_id", "row_seeds", "center_ids", "local_noise")):
                raise ValueError("Checkpoint audit pairing differs between models.")
            if not np.array_equal(q["latents"][:256], reference["latents"][:256]):
                raise ValueError("Checkpoint audit global starting latents differ.")
    return pd.concat(parts, ignore_index=True)


def _checkpoint_acceptance_audit(experiment: Path, output: Path, stage: str) -> dict[str, Any]:
    """Externally assess retained and rejected iteration weights without training."""
    source_dir = experiment.resolve()
    root = output.resolve()
    if root == source_dir or root in (source_dir / "generation", source_dir / "training"):
        raise ValueError("Use a separate checkpoint-audit output directory.")
    root.mkdir(parents=True, exist_ok=True)
    config, base = load_config(ACTIVITY_CONFIG)
    context = {"config": config, "base": base, "root": root, "source_dir": source_dir}
    source, best = _generation_source(context)
    if best.get("weights_training_cycle") != 32:
        raise ValueError("This preregistered audit requires the experiment's retained cycle-32 weights.")
    summary = _read_json(source_dir / "generation/run_summary.json")
    seeds = (6401, 6402, 6403)
    models = {"cycle32_current": Path(best["decoder"]).parent,
              "cycle28_rejected": source_dir / "intermediate/cycles/cycle_028/vae_update",
              "cycle35_rejected": source_dir / "intermediate/cycles/cycle_035/vae_update"}
    for cycle in (28, 35):
        record = next(item for item in summary["cycles"] if item["cycle"] == cycle)["vae_update_result"]
        if not record.get("trainer_accepted") or record.get("adopted_for_next_cycle"):
            raise ValueError("An audit candidate was not a trained, monitor-rejected update.")
    if int(source["vae"]["latent_dim"]) != 64 or not np.isclose(float(source["vae"]["local_fraction"]), .5):
        raise ValueError("Audit uses the existing 64-dimensional mixed sampling protocol.")
    centers_path = source_dir / "training/measured_activity/reference/control_centers.csv"
    files = [Path(__file__), ACTIVITY_CONFIG, ROOT / "stch_amp/vae/decoder_utils.py",
             source_dir / "generation/run_summary.json", source_dir / "generation/best_checkpoint.json",
             source_dir / "intermediate/reproducibility/input_configs/iterative_generation.json", centers_path]
    for folder in models.values():
        files.extend(folder / name for name in ("encoder.keras", "decoder.keras", "update_metadata.json"))
    assets = _external_assets(context)
    signature = {"protocol": "retained_vs_rejected_checkpoint_mixed_audit_v1", "seeds": list(seeds),
        "models": {name: str(path) for name, path in models.items()},
        "inputs": {str(path): _file_digest(path) for path in files}, "external_models": assets["fingerprint"]}
    signature_path = root / "input_signature.json"
    if signature_path.exists() and _read_json(signature_path) != signature:
        raise ValueError("Checkpoint audit inputs changed; retain old outputs and use a new directory.")
    _write_json(signature_path, signature)
    if stage == "prepare":
        _write_json(root / "prepare.json", {"status": "ready", "models": signature["models"],
            "seeds": list(seeds), "count_per_seed": 512, "total_rows": 4608,
            "phase": "iteration weights before measured fine-tuning", "training_run": False,
            "sampling": "50% global, 50% shared feedback-center local; model-specific encoder means/std",
            "external_predictions_used_for_sequence_selection": False})
        return {"status": "ready", "models": signature["models"], "rows": 4608, "training_run": False}
    if stage in {"generate", "all"}:
        import tensorflow as tf
        from stch_amp.reproducibility import configure_visible_gpus, set_global_determinism
        from stch_amp.gen_iter import _load_vae_models, _known_kwargs
        from stch_amp.sequence.fasta_utils import encode_sequences
        from stch_amp.sequence.sequence_constraints import ConstraintConfig, evaluate_sequence
        configure_visible_gpus(tf)
        constraints = ConstraintConfig(**{**_known_kwargs(ConstraintConfig, source["constraints"]),
                                          "max_net_charge": float(source["constraints"]["max_length"])})
        centers = pd.read_csv(centers_path).sequence.tolist()
        for arm, folder in models.items():
            encoder, _ = _load_vae_models(folder / "encoder.keras", folder / "decoder.keras", latent_dim=64, max_length=40)
            mean, logvar, _ = encoder.predict(encode_sequences(centers, 40), batch_size=128, verbose=0)
            mean, std = np.asarray(mean), np.exp(.5 * np.asarray(logvar))
            for seed in seeds:
                directory = root / "generation" / arm
                directory.mkdir(parents=True, exist_ok=True)
                csv = directory / f"seed_{seed}.csv"
                if csv.exists():
                    continue
                set_global_determinism(seed, tf)
                rng = np.random.default_rng(seed)
                global_latents = rng.normal(size=(256, 64)).astype(np.float32)
                center_ids = rng.integers(len(centers), size=256)
                noise = rng.normal(size=(256, 64)).astype(np.float32)
                latents = np.concatenate([global_latents,
                    mean[center_ids] + float(source["vae"]["local_scale"]) * std[center_ids] * noise]).astype(np.float32)
                if not np.isfinite(latents).all():
                    raise ValueError("Audit encoder produced nonfinite local latents.")
                arrays = {"latents": latents, "row_seeds": rng.integers(0, 2**31, 512, dtype=np.int64),
                    "sample_id": np.asarray([f"checkpoint:{seed}:{i}" for i in range(512)]),
                    "seed": np.full(512, seed), "preference_index": np.arange(512),
                    "latent_origin_id": np.asarray(["global"]*256 + [str(i) for i in center_ids]),
                    "center_ids": center_ids, "local_noise": noise}
                queue = directory / f"seed_{seed}_queue.npz"
                _save_queue(queue, arrays)
                data = _decode_queue(context, queue, decoder_path=folder / "decoder.keras")
                evaluations = [evaluate_sequence(s, constraints) for s in data.sequence]
                data["basic_feasible"] = [value.feasible for value in evaluations]
                data["rule_reasons"] = ["|".join(value.reasons) for value in evaluations]
                data["sampling_scope"] = ["global"]*256 + ["local"]*256
                data["arm"] = arm
                data.to_csv(csv, index=False)
                _write_json(directory / f"seed_{seed}_record.json", {"csv": _file_digest(csv), "queue": _file_digest(queue)})
            del encoder
        _checkpoint_audit_cohorts(root, tuple(models), seeds).to_csv(root / "cohorts.csv", index=False)
        _write_json(root / "generation.json", {"cohorts_sha256": _file_digest(root / "cohorts.csv")})
    if not (root / "cohorts.csv").exists():
        raise ValueError("Generate the complete checkpoint audit before scoring/reporting.")
    if _file_digest(root / "cohorts.csv") != _read_json(root / "generation.json")["cohorts_sha256"]:
        raise ValueError("Checkpoint audit cohorts changed.")
    rows = pd.read_csv(root / "cohorts.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(rows, _checkpoint_audit_cohorts(root, tuple(models), seeds))
    if stage in {"score", "all"}:
        _score_cohorts(context, rows).to_csv(root / "predictions.csv", index=False)
        _write_json(root / "scoring.json", {"predictions_sha256": _file_digest(root / "predictions.csv")})
    if stage in {"report", "all"}:
        path = root / "predictions.csv"
        if _file_digest(path) != _read_json(root / "scoring.json")["predictions_sha256"]:
            raise ValueError("Checkpoint audit predictions changed.")
        scored = pd.read_csv(path, keep_default_na=False)
        pd.testing.assert_frame_equal(scored[rows.columns], rows)
        for c in SCORE_COLUMNS:
            scored[c] = pd.to_numeric(scored[c], errors="coerce")
        complete = bool(scored.scored.all() and np.isfinite(scored[list(SCORE_COLUMNS)]).all().all()
                        and scored[list(SCORE_COLUMNS)].gt(0).all().all())
        groups = {arm: frame for arm, frame in scored.groupby("arm", sort=False)}
        output_rows = [{"arm": arm, "n": len(frame), "n_scored": int(frame.scored.sum()),
            "unique_fraction": frame.sequence.nunique()/len(frame), "basic_feasible_fraction": float(frame.basic_feasible.mean()),
            "joint_pass_fraction": float(_joint_pass(frame).mean()) if complete else None,
            **{f"median_{c}": float(frame[c].median()) for c in SCORE_COLUMNS}} for arm, frame in groups.items()]
        pd.DataFrame(output_rows).to_csv(root / "summary.csv", index=False)
        scored.groupby(["arm", "seed"])[list(SCORE_COLUMNS)].median().to_csv(root / "per_seed_medians.csv")
        comparisons = {}
        if complete:
            for arm in ("cycle28_rejected", "cycle35_rejected"):
                gate = _paired_gate(context, groups["cycle32_current"], groups[arm], count=512,
                                   all_species_improvement=True, hc50_median_min_um=100.)
                # A diagnostic signal can be useful even below the preregistered 10% pilot gate.
                changes = gate["median_ratios"]
                signal = (gate["paired_mean_log10_bootstrap"]["mic_sa_um"]["upper_below_zero"]
                          and changes["mic_ec_um"] <= 1.05 and changes["mic_pa_um"] <= 1.05
                          and float(groups[arm].hc50_um.median()) >= 100
                          and gate["unique_fraction"]["treatment"] >= gate["unique_fraction"]["control"]
                          and gate["joint_pass_fraction"]["treatment"] >= gate["joint_pass_fraction"]["control"])
                gate["diagnostic_sa_improvement_signal"] = bool(signal)
                comparisons[arm] = gate
        result = {"status": "complete", "rows": len(scored), "complete_external_scoring": complete,
            "comparisons": comparisons, "training_run": False, "automatic_checkpoint_replacement": False,
            "interpretation": "外部预测下的开发诊断；迭代权重尚未实测微调，不能直接替代微调后的万条模型"}
        _write_json(root / "report.json", result)
        return result
    return {"status": "complete", "stage": stage, "training_run": False}


def _feedback_length_penalty_pilot(
    experiment: Path, output: Path, stage: str, *, property_ablation: bool = False,
) -> dict[str, Any]:
    """One-update offline ablation: identical candidate pool, only short penalty differs."""
    from dataclasses import replace
    from stch_amp.gen_iter import _known_kwargs
    from stch_amp.generation.candidate_selection import (CandidateArchive, CandidateSelection,
        CandidateGenerationConfig, select_feedback_candidates)
    from stch_amp.generation.candidate_quality import CandidateQualityConfig
    from stch_amp.sequence.sequence_constraints import ConstraintConfig, evaluate_sequence
    from stch_amp.vae.tchebycheff import TchebycheffConfig
    from stch_amp.vae.vae_update import VAEUpdateConfig

    source_dir = experiment.resolve()
    root = output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config, base = load_config(ACTIVITY_CONFIG)
    context = {"config": config, "base": base, "root": root, "source_dir": source_dir}
    source, best = _generation_source(context)
    cycle = int(best["evaluation_cycle"])
    if best["weights_training_cycle"] != 32 or cycle != 33:
        raise ValueError("This fixed-pool ablation uses the audited cycle-33 proposals and cycle-32 initial weights.")
    directory = source_dir / "intermediate/cycles/cycle_033"
    centroid_path = source_dir / "intermediate/composition_cluster_reference.json"
    calibration_path = source_dir / "intermediate/objective_calibration.json"
    centers_path = source_dir / "training/measured_activity/reference/control_centers.csv"
    prior = ROOT / "outputs/stch_feedback_length_penalty_20261008"
    inputs = [Path(__file__), ACTIVITY_CONFIG, ROOT / "stch_amp/generation/candidate_selection.py",
        ROOT / "stch_amp/vae/vae_update.py", ROOT / "stch_amp/vae/decoder_utils.py",
        directory / "generated_candidates_scored.csv", directory / "historical_update_candidates.csv",
        centroid_path, calibration_path, centers_path, Path(best["encoder"]), Path(best["decoder"]),
        source_dir / "intermediate/reproducibility/input_configs/iterative_generation.json"]
    if property_ablation:
        inputs += [prior / "prepare.json", prior / "feedback/short_priority.csv", prior / "shared_validation.csv", prior / "updates/short_priority/completed.json"]
    signature = {"protocol": "feedback_soft_property_weight_ablation_v1" if property_ablation else "fixed_pool_one_feedback_update_short_penalty_ablation_v1",
        "inputs": {str(p): _file_digest(p) for p in inputs}, "external_models": _external_assets(context)["fingerprint"]}
    signature_path = root / "input_signature.json"
    if signature_path.exists() and _read_json(signature_path) != signature:
        raise ValueError("Length-penalty pilot inputs changed; use a new output directory.")
    _write_json(signature_path, signature)
    prepared_path = root / "prepare.json"
    if not prepared_path.exists():
        if stage not in {"prepare", "all"}:
            raise ValueError("Prepare the fixed-pool ablation first.")
        if property_ablation:
            previous = _read_json(prior / "prepare.json")
            if previous["initial_checkpoint"]["encoder"] != best["encoder"] or previous["initial_checkpoint"]["decoder"] != best["decoder"]:
                raise ValueError("Property ablation baseline used a different initial checkpoint.")
            if previous["property_loss_weight"] != .1:
                raise ValueError("Property ablation requires the original 0.1-weight baseline.")
            feedback = previous["feedback"]["short_priority"]
            if _file_digest(Path(feedback["path"])) != feedback["sha256"] or _file_digest(Path(previous["validation"])) != previous["validation_sha256"]:
                raise ValueError("Baseline feedback or validation changed.")
            _write_json(prepared_path, {**previous, "feedback": {"property_on": feedback, "property_off": feedback},
                "baseline_reused": True, "baseline_folder": str(prior / "updates/short_priority"),
                "scope": "same fixed feedback/validation; change only property_loss_weight 0.1 to 0; no length-policy change"})
        else:
            pool = CandidateArchive()
            for origin, filename in (("historical", "historical_update_candidates.csv"), ("current", "generated_candidates_scored.csv")):
                data = pd.read_csv(directory / filename)
                records = data.to_dict("records")
                for record in records:
                    record["feedback_source"] = origin
                    record["source_cycle"] = int(record.get("source_cycle", cycle))
                pool.add_selection(CandidateSelection(tuple(data.sequence), data[["F1", "F2"]].to_numpy(), tuple(records),
                    data.tchebycheff_preference_index.to_numpy(dtype=np.int32), data.tchebycheff_score.to_numpy(), {}))
            constraints = ConstraintConfig(**_known_kwargs(ConstraintConfig, source["constraints"]))
            constraints = replace(constraints, max_length=source["vae_update"]["feedback_max_length"],
                                  max_run_length=source["vae_update"]["feedback_max_run_length"])
            generation = CandidateGenerationConfig(**_known_kwargs(CandidateGenerationConfig, source["generation"]))
            quality = CandidateQualityConfig(**_known_kwargs(CandidateQualityConfig, source["candidate_selection"]))
            centroids = np.asarray(_read_json(centroid_path)["centroids"])
            outputs = {}
            excluded = set()
            for arm, prefer in (("short_priority", True), ("no_short_penalty", False)):
                selected = select_feedback_candidates(pool, quality_config=quality,
                    generation_config=replace(generation, prefer_short_sequences=prefer), preference_count=5,
                    length_bands=source["vae_update"].get("feedback_length_bands", ()), constraint_config=constraints,
                    composition_cluster_centroids=centroids, cluster_cap_fraction=source["vae_update"]["feedback_cluster_cap_fraction"],
                    rank_by_stch=source["vae_update"]["feedback_rank_by_stch"], proposal_budget_exhausted=False)
                if len(selected.sequences) != 2000:
                    raise ValueError(f"{arm} cannot collect 2000 under unchanged quality/quotas: {selected.metrics}")
                records = [{**record, "sequence": s, "tchebycheff_preference_index": int(pref)}
                           for s, record, pref in zip(selected.sequences, selected.records, selected.preference_indices)]
                path = root / "feedback" / f"{arm}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(records).to_csv(path, index=False)
                excluded.update(selected.sequences)
                outputs[arm] = {"path": str(path), "sha256": _file_digest(path),
                    "long_sequences": sum(len(s)>30 for s in selected.sequences), "count": len(selected.sequences),
                    "selection_metrics": selected.metrics}
            sequences, _, records, _, _ = pool.arrays()
            eligible = sorted(s for s,r in zip(sequences,records) if s not in excluded and r.get("basic_feasible",False))
            if len(eligible) < 200:
                raise ValueError("Too few shared independent generated-validation sequences.")
            validation = np.random.default_rng(7601).choice(eligible, 200, replace=False).tolist()
            validation_path = root / "shared_validation.csv"
            pd.DataFrame({"sequence":validation}).to_csv(validation_path,index=False)
            _write_json(prepared_path, {"feedback":outputs, "validation":str(validation_path),
                "validation_sha256":_file_digest(validation_path), "initial_checkpoint":best,
                "training_seed":int(source["vae_update"]["seed"])+cycle,
                "epochs":source["vae_update"]["epochs"], "property_loss_weight":source["vae_update"]["property_loss_weight"],
                "validation_count":200,"history_scope":"same fixed 1000 archived historical feedback, not full historical bank",
                "scope":"offline fixed-pool one-update test; not a full multi-cycle replay"})
    prepared = _read_json(prepared_path)
    for value in prepared["feedback"].values():
        if _file_digest(Path(value["path"])) != value["sha256"]:
            raise ValueError("Selected feedback changed.")
    if _file_digest(Path(prepared["validation"])) != prepared["validation_sha256"]:
        raise ValueError("Shared validation changed.")
    if stage == "prepare":
        return {"status":"ready","groups":{arm:{"count":v["count"],"long_sequences":v["long_sequences"]} for arm,v in prepared["feedback"].items()},
                "training_jobs":1 if property_ablation else 2,"feedback_updates_per_arm":1,"external_rows":3072}
    arms = tuple(prepared["feedback"])
    models={arm:root/"updates"/arm for arm in arms}
    if property_ablation:
        models["property_on"] = Path(prepared["baseline_folder"])
        for name,sha in _read_json(models["property_on"]/"completed.json")["artifacts"].items():
            if _file_digest(Path(name)) != sha:
                raise ValueError("Reused property-regularizer baseline weights changed.")
    if stage in {"train","all"}:
        import tensorflow as tf
        from stch_amp.reproducibility import configure_visible_gpus, training_strategy, set_global_determinism
        from stch_amp.generation.pipeline import _build_property_predictors, _jsonable
        from stch_amp.predictors.property_model import RobustObjectiveConfig
        from stch_amp.vae.vae_update import update_vae, VAEUpdateTrainer
        devices = configure_visible_gpus(tf) or ("/CPU:0",)
        strategy = training_strategy(tf)
        objective = RobustObjectiveConfig(**_read_json(calibration_path)["objectives"])
        predictors=[]
        for device in devices:
            with tf.device(device):
                predictor,_ = _build_property_predictors(ROOT, source["predictor"], objective, include_audit=False)
                predictors.append(predictor)
        settings=replace(VAEUpdateConfig(**_known_kwargs(VAEUpdateConfig,source["vae_update"])),seed=prepared["training_seed"])
        guidance=TchebycheffConfig(**_known_kwargs(TchebycheffConfig,source["tchebycheff"]))
        trainer=VAEUpdateTrainer()
        validation=pd.read_csv(prepared["validation"]).sequence.tolist()
        for arm in arms:
            folder=models[arm]
            record=folder/"completed.json"
            if record.exists():continue
            if folder.exists() and any(folder.iterdir()):
                raise ValueError("Partial update retained; use a new output directory instead of overwriting.")
            data=pd.read_csv(prepared["feedback"][arm]["path"])
            current=data.loc[data.feedback_source.eq("current")]
            historical=data.loc[data.feedback_source.eq("historical")]
            if len(current)!=1000 or len(historical)!=1000:
                raise ValueError("Current/history quotas differ from the baseline.")
            set_global_determinism(settings.seed,tf)
            result=update_vae(best["encoder"],best["decoder"],current.sequence.tolist(),(),predictors[0],folder,
                current_preference_indices=current.tchebycheff_preference_index.to_numpy(dtype=np.int32),
                historical_sequences=historical.sequence.tolist(),historical_preference_indices=historical.tchebycheff_preference_index.to_numpy(dtype=np.int32),
                generated_validation_sequences=validation,config=replace(settings,property_loss_weight=0.) if property_ablation else settings,guidance_config=guidance,strategy=strategy,
                property_predictors=predictors,trainer=trainer)
            files=[folder/name for name in ("encoder.keras","decoder.keras","update_metadata.json")]
            _write_json(record,{"result":_jsonable(result),"artifacts":{str(p):_file_digest(p) for p in files}})
    for folder in models.values():
        if not (folder/"completed.json").exists():raise ValueError("Feedback training incomplete.")
        for name,sha in _read_json(folder/"completed.json")["artifacts"].items():
            if _file_digest(Path(name))!=sha:raise ValueError("Feedback weights changed after training.")
    if stage=="train":return {"status":"complete","stage":stage,"training_jobs":1 if property_ablation else 2}
    seeds=(8401,8402,8403) if property_ablation else (7401,7402,7403)
    if stage in {"generate","all"}:
        import tensorflow as tf
        from stch_amp.reproducibility import configure_visible_gpus
        from stch_amp.gen_iter import _load_vae_models
        from stch_amp.sequence.fasta_utils import encode_sequences
        configure_visible_gpus(tf)
        constraints=ConstraintConfig(**{**_known_kwargs(ConstraintConfig,source["constraints"]),"max_net_charge":40.})
        centers=pd.read_csv(centers_path).sequence.tolist()
        for arm,folder in models.items():
            encoder,_=_load_vae_models(folder/"encoder.keras",folder/"decoder.keras",latent_dim=64,max_length=40)
            mean,var,_=encoder.predict(encode_sequences(centers,40),batch_size=128,verbose=0)
            mean,std=np.asarray(mean),np.exp(.5*np.asarray(var))
            for seed in seeds:
                directory=root/"generation"/arm;directory.mkdir(parents=True,exist_ok=True)
                csv=directory/f"seed_{seed}.csv"
                if csv.exists():continue
                rng=np.random.default_rng(seed);ids=rng.integers(len(centers),size=256);noise=rng.normal(size=(256,64)).astype(np.float32)
                latents=np.concatenate([rng.normal(size=(256,64)),mean[ids]+float(source["vae"]["local_scale"])*std[ids]*noise]).astype(np.float32)
                if not np.isfinite(latents).all():raise ValueError("Nonfinite pilot latents.")
                queue=directory/f"seed_{seed}_queue.npz"
                _save_queue(queue,{"latents":latents,"row_seeds":rng.integers(0,2**31,512,dtype=np.int64),
                    "sample_id":np.asarray([f"checkpoint:{seed}:{i}" for i in range(512)]),"seed":np.full(512,seed),
                    "latent_origin_id":np.asarray(["global"]*256+[str(i) for i in ids]),"preference_index":np.arange(512),
                    "center_ids":ids,"local_noise":noise})
                data=_decode_queue(context,queue,decoder_path=folder/"decoder.keras")
                evaluations=[evaluate_sequence(s,constraints) for s in data.sequence]
                data["basic_feasible"]=[v.feasible for v in evaluations];data["rule_reasons"]=["|".join(v.reasons) for v in evaluations]
                data["arm"]=arm;data["sampling_scope"]=["global"]*256+["local"]*256;data.to_csv(csv,index=False)
                _write_json(directory/f"seed_{seed}_record.json",{"csv":_file_digest(csv),"queue":_file_digest(queue)})
        _checkpoint_audit_cohorts(root,arms,seeds).to_csv(root/"cohorts.csv",index=False)
        _write_json(root/"generation.json",{"cohorts_sha256":_file_digest(root/"cohorts.csv")})
    rows=pd.read_csv(root/"cohorts.csv",keep_default_na=False)
    if _file_digest(root/"cohorts.csv")!=_read_json(root/"generation.json")["cohorts_sha256"]:raise ValueError("Pilot cohort changed.")
    pd.testing.assert_frame_equal(rows,_checkpoint_audit_cohorts(root,arms,seeds))
    if stage in {"score","all"}:
        _score_cohorts(context,rows).to_csv(root/"predictions.csv",index=False)
        _write_json(root/"scoring.json",{"predictions_sha256":_file_digest(root/"predictions.csv")})
    if stage in {"report","all"}:
        path=root/"predictions.csv"
        if _file_digest(path)!=_read_json(root/"scoring.json")["predictions_sha256"]:raise ValueError("Pilot scoring changed.")
        data=pd.read_csv(path,keep_default_na=False);pd.testing.assert_frame_equal(data[rows.columns],rows)
        for c in SCORE_COLUMNS:data[c]=pd.to_numeric(data[c],errors="coerce")
        complete=bool(data.scored.all() and np.isfinite(data[list(SCORE_COLUMNS)]).all().all() and data[list(SCORE_COLUMNS)].gt(0).all().all())
        groups={arm:g for arm,g in data.groupby("arm")}
        summary=[{"arm":arm,"n":len(g),"n_scored":int(g.scored.sum()),"basic_feasible_fraction":float(g.basic_feasible.mean()),
            "unique_fraction":g.sequence.nunique()/len(g),"joint_pass_fraction":float(_joint_pass(g).mean()) if complete else None,
            **{f"median_{c}":float(g[c].median()) for c in SCORE_COLUMNS}} for arm,g in groups.items()]
        pd.DataFrame(summary).to_csv(root/"summary.csv",index=False)
        before,after=("property_on","property_off") if property_ablation else ("short_priority","no_short_penalty")
        gate=_paired_gate(context,groups[before],groups[after],count=512,hc50_median_min_um=100.) if complete else {"passed":False,"reason":"Incomplete full-output scoring"}
        trainer_ok=all(_read_json(folder/"completed.json")["result"]["accepted"] for folder in models.values())
        gate["both_trainers_accepted"]=bool(trainer_ok);gate["passed"]=bool(gate["passed"] and trainer_ok)
        quality_ok=groups[after].basic_feasible.mean() >= groups[before].basic_feasible.mean()
        gate["basic_quality_protected"]=bool(quality_ok);gate["passed"]=bool(gate["passed"] and quality_ok)
        result={"status":"complete","rows":len(data),"gate":gate,"complete_external_scoring":complete,
            "automatic_main_route_change":False,"full_10000_run":False,
            "interpretation":"外部预测下的固定候选池单次反馈消融；不代表完整多轮迭代效果"}
        _write_json(root/"report.json",result);return result
    return {"status":"complete","stage":stage}


def _activity_condition_pilot(experiment: Path, output: Path, stage: str) -> dict[str, Any]:
    """Three-arm measured-label conditional decoder pilot; never updates the main route."""
    root, source_dir = output.resolve(), experiment.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config, base = load_config(ACTIVITY_CONFIG)
    context = {"config": config, "base": base, "root": root, "source_dir": source_dir}
    source, best = _generation_source(context)
    reference = source_dir / "training/measured_activity"
    fixed_path = reference / "fixed_data.csv"
    manifest_path = source_dir / "training/properties/mic_split_manifest.csv"
    fixed = pd.read_csv(fixed_path, keep_default_na=False)
    original_path = reference / "configs/activity.json"
    original = _read_json(original_path)
    if set(fixed.Split) != {"train", "validation"} or fixed.sequence.duplicated().any():
        raise ValueError("Conditional pilot requires the existing unique measured split.")
    if set(fixed.loc[fixed.Split.eq("train"), "SimilarityGroup"]) & set(fixed.loc[fixed.Split.eq("validation"), "SimilarityGroup"]):
        raise ValueError("Conditional pilot split has family leakage.")
    if int(source["vae"]["latent_dim"]) != 64 or not np.isclose(source["vae"]["local_fraction"], .5):
        raise ValueError("Conditional pilot requires the existing 64-dimensional mixed sampler.")
    files = [Path(__file__), ACTIVITY_CONFIG, fixed_path, manifest_path, original_path,
             ROOT / "stch_amp/train.py", ROOT / "stch_amp/vae/seq_vae.py",
             ROOT / "stch_amp/vae/decoder_utils.py", ROOT / "stch_amp/gen_iter.py",
             reference / "reference/control_centers.csv", reference / "reference/measured_references.csv",
             source_dir / "generation/best_checkpoint.json",
             source_dir / "intermediate/reproducibility/input_configs/iterative_generation.json",
             Path(best["encoder"]), Path(best["decoder"])]
    signature = {"protocol": "measured_condition_decoder_v1", "inputs": {str(p): _file_digest(p) for p in files},
                 "external_models": _external_assets(context)["fingerprint"], "seeds": [9401, 9402, 9403]}
    signature_path = root / "input_signature.json"
    if signature_path.exists() and _read_json(signature_path) != signature:
        raise ValueError("Conditional pilot inputs changed; use a new output directory.")
    _write_json(signature_path, signature)
    arms = ("A_high_activity", "B_measured_unconditional", "C_measured_conditional")
    prepared_path = root / "prepare.json"
    if not prepared_path.exists():
        if stage not in {"prepare", "all", "check"}:
            raise ValueError("Run conditional pilot prepare first.")
        from stch_amp.vae.vae_update import sample_empirical_activity_sequences
        mic = pd.read_csv(manifest_path)
        if not np.isfinite(mic.MIC_uM).all() or not mic.MIC_uM.gt(0).all():
            raise ValueError("Measured MIC labels must be positive and finite.")
        if "TargetKind" in mic and not mic.TargetKind.eq("measured_label").all():
            raise ValueError("Conditional training accepts measured labels only.")
        refs = pd.read_csv(reference / "reference/measured_references.csv")
        forbidden = set(refs.loc[refs.is_heldout, "SimilarityGroup"])
        if set(fixed.SimilarityGroup) & forbidden:
            raise ValueError("Existing measured pool intersects held-out families.")
        eligible = mic.loc[mic.Split.eq("train") & mic.Sequence.isin(fixed.sequence)]
        duplicate = eligible.duplicated(["Sequence", "Species"])
        if duplicate.any():
            raise ValueError("Duplicate measured sequence/species labels require explicit aggregation.")
        species = {"sa": "Staphylococcus aureus", "ec": "Escherichia coli", "pa": "Pseudomonas aeruginosa"}
        lookup = eligible.set_index(["Sequence", "Species"]).MIC_uM.to_dict()
        conditions = fixed.copy()
        for short, name in species.items():
            labels = [lookup.get((s, name)) for s in fixed.sequence]
            conditions[f"observed_{short}"] = [int(v is not None) for v in labels]
            conditions[f"low_{short}"] = [int(v is not None and v <= 10.) for v in labels]
        if not conditions[[f"observed_{s}" for s in species]].sum(axis=1).gt(0).all():
            raise ValueError("Every measured training sequence needs an observed MIC.")
        condition_path = root / "conditions.csv"
        conditions.to_csv(condition_path, index=False)
        train = conditions.loc[conditions.Split.eq("train")]
        pools = {}
        for short in species:
            for low in (0, 1):
                selected = train.loc[train[f"observed_{short}"].eq(1) & train[f"low_{short}"].eq(low)]
                if selected.empty:
                    raise ValueError(f"Empty measured exposure class: {short}/{low}")
                pools[f"{short}_{low}"] = tuple((r.sequence, int(r.SimilarityGroup)) for r in selected.itertuples())
        active_pools = {short: pools[f"{short}_1"] for short in species}
        plans = {}
        for name, selected_pools in (("high", active_pools), ("measured", pools)):
            path = root / f"{name}_resampling.csv"
            samples = sample_empirical_activity_sequences(selected_pools, count=4000, excluded_sequences=(), seed=7847)
            pd.DataFrame({"sequence": samples}).to_csv(path, index=False)
            plans[name] = path
        configs = {}
        for arm in arms:
            cfg = json.loads(json.dumps(original))
            cfg["data"]["pretrain_csv"] = str(condition_path)
            cfg["data"]["fixed_split_path"] = str(condition_path)
            cfg["data"]["training_resampling_path"] = str(plans["high" if arm == arms[0] else "measured"])
            cfg["model"]["condition_dim"] = 6 if arm == arms[2] else 0
            if arm == arms[2]:
                cfg["data"]["condition_csv"] = str(condition_path)
            cfg["training"].update({"output_dir": str(root / "models" / arm), "epochs": 6, "minimum_epochs": 6,
                "snapshot_epochs": [6], "seed": 7733, "overwrite": False,
                "initial_encoder_path": best["encoder"], "initial_decoder_path": best["decoder"]})
            path = root / "configs" / f"{arm}.json"
            _write_json(path, cfg)
            configs[arm] = str(path)
        input_files = [condition_path, *plans.values(), *(Path(p) for p in configs.values())]
        prepared = {"configs": configs, "prepared_hashes": {str(p): _file_digest(p) for p in input_files},
            "condition_schema": ["low_sa", "low_ec", "low_pa", "observed_sa", "observed_ec", "observed_pa"],
            "train_sequences": len(train), "validation_sequences": int(conditions.Split.eq("validation").sum()),
            "all_three_low_train": int(train[[f"low_{s}" for s in species]].eq(1).all(axis=1).sum()),
            "exposure_pool_counts": {name: len(pool) for name, pool in pools.items()},
            "epochs": 6, "exposures_per_epoch": 4000, "training_seed": 7733,
            "paired_rows_per_seed": 512, "condition_audit_rows_per_seed": 256,
            "external_predictions_used_in_training": False,
            "scope": "Terminal measured fine-tuning only; no feedback update or automatic 10000 expansion"}
        _write_json(prepared_path, prepared)
    prepared = _read_json(prepared_path)
    for path, digest in prepared["prepared_hashes"].items():
        if _file_digest(Path(path)) != digest:
            raise ValueError("Prepared conditional inputs changed.")
    if stage in {"prepare", "check"}:
        return {"status": "ready", "report_path": str(prepared_path), **prepared}
    models = {arm: root / "models" / arm / "checkpoints/epoch_006" for arm in arms}
    if stage in {"train", "all"}:
        for arm in arms:
            parent = root / "models" / arm
            completion = parent / "completed.json"
            if completion.exists():
                continue
            config_path = Path(prepared["configs"][arm])
            _external_command(["-m", "stch_amp.train", "--config", str(config_path)], environment="iter")
            metadata = _read_json(parent / "vae_metadata.json")
            if metadata["config_sha256"] != _file_digest(config_path):
                raise ValueError("Conditional training metadata/config mismatch.")
            paths = [parent / "vae_metadata.json", parent / "vae_training_log.csv",
                     models[arm] / "encoder.keras", models[arm] / "decoder.keras"]
            _write_json(completion, {"config_sha256": _file_digest(config_path),
                                    "artifacts": {str(p): _file_digest(p) for p in paths}})
    for arm in arms:
        completion = root / "models" / arm / "completed.json"
        if not completion.exists():
            raise ValueError(f"Training incomplete: {arm}")
        for path, digest in _read_json(completion)["artifacts"].items():
            if _file_digest(Path(path)) != digest:
                raise ValueError("Frozen conditional training assets changed.")
    if stage == "train":
        return {"status": "complete", "stage": stage}
    if stage in {"generate", "all"}:
        import tensorflow as tf
        from stch_amp.reproducibility import configure_visible_gpus
        from stch_amp.vae.seq_vae import load_encoder
        from stch_amp.sequence.fasta_utils import encode_sequences
        from stch_amp.sequence.sequence_constraints import ConstraintConfig, evaluate_sequence
        from stch_amp.gen_iter import _known_kwargs
        configure_visible_gpus(tf)
        # Common pre-fine-tuning encoder and centers define the same queue for all arms.
        encoder = load_encoder(best["encoder"])
        centers = pd.read_csv(reference / "reference/control_centers.csv").sequence.tolist()
        mean, logvar, _ = encoder.predict(encode_sequences(centers, 40), batch_size=128, verbose=0)
        std = np.exp(.5 * np.asarray(logvar))
        constraints = ConstraintConfig(**{**_known_kwargs(ConstraintConfig, source["constraints"]),
                                           "max_net_charge": float(source["constraints"]["max_length"])})
        tables = []
        conditions = {"C_unknown": [0, 0, 0, 0, 0, 0], "C_sa_only": [1, 0, 0, 1, 0, 0],
                      "C_ec_only": [0, 1, 0, 0, 1, 0], "C_pa_only": [0, 0, 1, 0, 0, 1]}
        for seed in signature["seeds"]:
            rng = np.random.default_rng(seed)
            latents = rng.normal(size=(512, 64)).astype(np.float32)
            ids = rng.integers(len(centers), size=256)
            latents[256:] = np.asarray(mean)[ids] + float(source["vae"]["local_scale"]) * std[ids] * rng.normal(size=(256, 64))
            arrays = {"latents": latents, "row_seeds": rng.integers(0, 2**31, size=512, dtype=np.int64),
                "sample_id": np.asarray([f"condition:{seed}:{i}" for i in range(512)]),
                "seed": np.full(512, seed), "latent_origin_id": np.asarray(["global"] * 256 + [str(i) for i in ids]),
                "preference_index": np.arange(512)}
            queue = root / "queues" / f"seed_{seed}.npz"
            _save_queue(queue, arrays)
            # Audit uses 128 global + 128 local rows rather than a global-only subset.
            selected = np.r_[np.arange(128), np.arange(256, 384)]
            audit_queue = root / "queues" / f"seed_{seed}_audit.npz"
            _save_queue(audit_queue, {k: v[selected] for k, v in arrays.items()})
            for arm in (*arms, *conditions):
                count = 512 if arm in arms else 256
                model = models[arm] if arm in arms else models[arms[2]]
                condition = np.ones((count, 6), np.float32) if arm == arms[2] else np.tile(conditions[arm], (count, 1)).astype(np.float32) if arm in conditions else None
                path = root / "generation" / arm / f"seed_{seed}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                data = _decode_queue(context, queue if arm in arms else audit_queue,
                                     decoder_path=model / "decoder.keras", conditions=condition)
                data["arm"] = arm
                data["requested_condition"] = "unconditional" if condition is None else json.dumps(condition[0].tolist())
                quality = [evaluate_sequence(s, constraints) for s in data.sequence]
                data["basic_feasible"] = [v.feasible for v in quality]
                data["rule_reasons"] = ["|".join(v.reasons) for v in quality]
                data["sampling_scope"] = ["global"] * (count // 2) + ["local"] * (count // 2)
                data.to_csv(path, index=False)
                tables.append(data)
        outputs = pd.concat(tables, ignore_index=True)
        outputs.to_csv(root / "outputs.csv", index=False)
        _write_json(root / "generation.json", {"outputs_sha256": _file_digest(root / "outputs.csv"), "rows": len(outputs)})
    outputs_path = root / "outputs.csv"
    if _file_digest(outputs_path) != _read_json(root / "generation.json")["outputs_sha256"]:
        raise ValueError("Conditional outputs changed.")
    rows = pd.read_csv(outputs_path, keep_default_na=False)
    if stage in {"score", "all"}:
        _score_cohorts(context, rows).to_csv(root / "predictions.csv", index=False)
        _write_json(root / "scoring.json", {"predictions_sha256": _file_digest(root / "predictions.csv")})
    if stage in {"report", "all"}:
        path = root / "predictions.csv"
        if _file_digest(path) != _read_json(root / "scoring.json")["predictions_sha256"]:
            raise ValueError("Conditional predictions changed.")
        data = pd.read_csv(path, keep_default_na=False)
        pd.testing.assert_frame_equal(data[rows.columns], rows)
        for column in SCORE_COLUMNS:
            data[column] = pd.to_numeric(data[column], errors="coerce")
        groups = {arm: frame for arm, frame in data.groupby("arm")}
        complete = bool(data.scored.all() and np.isfinite(data[list(SCORE_COLUMNS)]).all().all() and data[list(SCORE_COLUMNS)].gt(0).all().all())
        summary = []
        for arm, frame in groups.items():
            summary.append({"arm": arm, "n": len(frame), "n_scored": int(frame.scored.sum()),
                "unique_fraction": frame.sequence.nunique() / len(frame), "basic_feasible_fraction": float(frame.basic_feasible.mean()),
                "joint_pass_fraction": float(_joint_pass(frame).mean()) if complete else None,
                **{f"median_{c}": float(frame[c].median()) if complete else None for c in SCORE_COLUMNS},
                **{f"pass_{c}": float((frame[c] <= 10.).mean()) if complete else None for c in SCORE_COLUMNS[:3]},
                "pass_hc50": float(frame.hc50_um.ge(100.).mean()) if complete else None})
        pd.DataFrame(summary).to_csv(root / "summary.csv", index=False)
        comparisons = {}
        for before, after in ((arms[0], arms[1]), (arms[0], arms[2]), (arms[1], arms[2])):
            gate = _paired_gate(context, groups[before], groups[after], count=512, hc50_median_min_um=100.)
            pass_protected = all((groups[after][c] <= 10.).mean() >= (groups[before][c] <= 10.).mean()
                                 for c in ("mic_sa_um", "mic_pa_um"))
            gate["sa_pa_pass_rates_protected"] = bool(pass_protected)
            gate["passed"] = bool(gate["passed"] and complete and pass_protected)
            comparisons[f"{before}_vs_{after}"] = gate
        audits = {}
        for short, column in (("sa", "mic_sa_um"), ("ec", "mic_ec_um"), ("pa", "mic_pa_um")):
            unknown, targeted = groups["C_unknown"], groups[f"C_{short}_only"]
            aligned = unknown[["sample_id", "sequence", column]].merge(targeted[["sample_id", "sequence", column]],
                on="sample_id", suffixes=("_unknown", "_target"), validate="one_to_one")
            delta = np.log10(aligned[f"{column}_target"]) - np.log10(aligned[f"{column}_unknown"])
            audits[short] = {"paired_rows": len(aligned), "different_sequence_fraction": float((aligned.sequence_unknown != aligned.sequence_target).mean()),
                "mean_log10_difference": float(delta.mean()) if complete else None,
                "target_median_lower": bool(complete and targeted[column].median() < unknown[column].median()),
                "passed": bool(complete and len(aligned) == 768 and delta.mean() < 0 and targeted[column].median() < unknown[column].median())}
        result = {"status": "complete", "complete_external_scoring": complete, "rows": len(data),
            "comparisons": comparisons, "condition_audit": audits,
            "passed": bool(complete and comparisons[f"{arms[0]}_vs_{arms[2]}"]["passed"] and comparisons[f"{arms[1]}_vs_{arms[2]}"]["passed"] and all(v["passed"] for v in audits.values())),
            "automatic_main_route_change": False, "full_10000_run": False,
            "interpretation": "实测标签条件解码小试；外部模型仅用于开发验收，无外周期反馈修改"}
        _write_json(root / "report.json", result)
        return result
    return {"status": "complete", "stage": stage, "report_path": str(root / "report.json")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", choices=("measured_activity_generator", "measured_activity_tradeoff", "activity_charge_full_batch", "measured_activity_pipeline", "activity_sampling_factorial", "checkpoint_acceptance_audit", "feedback_length_penalty", "feedback_property_ablation", "activity_condition_generator"), required=True)
    parser.add_argument("--stage", choices=("check", "prepare", "train", "generate", "score", "report", "all"), default="all")
    parser.add_argument("--experiment-dir", type=Path, help="Completed main experiment for integrated measured-activity stage.")
    parser.add_argument("--checkpoint-dir", type=Path, help="Frozen encoder/decoder directory for activity_charge_full_batch; never retrains.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--final-seed", type=int, default=194297)
    args = parser.parse_args()
    if args.checkpoint_dir is not None and args.trial != "activity_charge_full_batch":
        parser.error("--checkpoint-dir applies only to frozen full-batch evaluation.")
    if args.trial == "activity_condition_generator":
        result = _activity_condition_pilot(args.experiment_dir or ROOT / "outputs/experiment_06",
            args.output_dir or ROOT / "outputs/stch_activity_condition_pilot_20261008", args.stage)
    elif args.trial == "feedback_property_ablation":
        if args.stage == "check":
            parser.error("Property ablation uses prepare/train/generate/score/report/all.")
        result = _feedback_length_penalty_pilot(args.experiment_dir or ROOT / "outputs/experiment_06",
            args.output_dir or ROOT / "outputs/stch_feedback_property_ablation_20261008", args.stage, property_ablation=True)
    elif args.trial == "feedback_length_penalty":
        if args.stage == "check":
            parser.error("Length-penalty pilot uses prepare/train/generate/score/report/all.")
        result = _feedback_length_penalty_pilot(args.experiment_dir or ROOT / "outputs/experiment_06",
            args.output_dir or ROOT / "outputs/stch_feedback_length_penalty_20261008", args.stage)
    elif args.trial == "checkpoint_acceptance_audit":
        if args.stage not in {"prepare", "generate", "score", "report", "all"}:
            parser.error("Checkpoint audit supports prepare/generate/score/report/all; no training.")
        result = _checkpoint_acceptance_audit(args.experiment_dir or ROOT / "outputs/experiment_06",
            args.output_dir or ROOT / "outputs/experiment_06/analysis/checkpoint_acceptance_audit", args.stage)
    elif args.trial == "activity_sampling_factorial":
        if args.stage == "check":
            parser.error("Factorial uses prepare/train/generate/score/report/all.")
        result = _activity_sampling_factorial(args.experiment_dir or ROOT / "outputs/experiment_06",
            args.output_dir or ROOT / "outputs/stch_activity_sampling_factorial_20261008", args.stage)
    elif args.trial == "measured_activity_pipeline":
        if args.experiment_dir is None:
            parser.error("--experiment-dir is required for the integrated stage.")
        if args.output_dir is not None:
            parser.error("The integrated stage writes inside --experiment-dir; --output-dir is not applicable.")
        result = _measured_activity_pipeline(args.experiment_dir, args.stage, seed=args.final_seed)
    elif args.stage == "check":
        parser.error("check is available only for the integrated stage.")
    elif args.trial == "activity_charge_full_batch":
        if args.stage == "train":
            parser.error("Frozen full-batch evaluation does not train the VAE.")
        if args.checkpoint_dir is not None:
            if args.experiment_dir is None or args.output_dir is None:
                parser.error("A custom checkpoint requires explicit --experiment-dir and --output-dir.")
            config, base = load_config(ACTIVITY_CONFIG)
            source = args.experiment_dir.resolve()
            context = {"config": config, "base": base, "source_dir": source,
                       "model_dir": args.checkpoint_dir.resolve(),
                       "reference_dir": source / "training/measured_activity/reference"}
            result = _activity_charge_full_batch(args.output_dir, args.stage, seed=args.final_seed, context=context)
        else:
            if args.experiment_dir is not None:
                parser.error("Specify --checkpoint-dir when selecting a source experiment for frozen sampling.")
            result = _activity_charge_full_batch(args.output_dir or ROOT / "outputs/stch_activity_charge_full_10000_clean", args.stage, seed=args.final_seed)
    else:
        gentle = args.trial == "measured_activity_tradeoff"
        default_root = "outputs/stch_measured_activity_tradeoff_clean" if gentle else "outputs/stch_direct_measured_activity_clean"
        result = _measured_activity_trial(args.output_dir or ROOT / default_root, args.stage, gentle_activity=gentle)
    # Keep the terminal summary small; full hashes and records remain in JSON files.
    summary = {key: value for key, value in result.items() if key not in {"generation", "signature", "inputs", "config_hashes", "resampling_hashes", "data_sha256"}}
    if args.trial == "activity_charge_full_batch":
        summary["report_path"] = str((args.output_dir or ROOT / "outputs/stch_activity_charge_full_10000_clean") / "report.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
