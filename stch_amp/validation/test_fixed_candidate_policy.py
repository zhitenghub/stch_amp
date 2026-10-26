"""Synthetic-data regression tests for fixed cohorts and compact artifacts."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stch_amp.config_io import file_digest, validate_feedback_config
from stch_amp.generation import pipeline
from stch_amp.generation.candidate_evaluator import EvaluationBatch
from stch_amp.generation.candidate_io import (
    CANDIDATE_COLUMNS, FEEDBACK_COLUMNS, FINAL_COLUMNS, compact_frame,
    load_run_summary, mean_stch_scores, read_candidate_frame,
)
from stch_amp.generation.candidate_quality import CandidateQualityConfig
from stch_amp.generation.candidate_selection import (
    CandidateGenerationConfig, CandidatePool, select_feedback_candidates,
)
from stch_amp.generation.prediction_cache import PredictionCache
from stch_amp.generation.resume import inspect_resume, restore_history
from stch_amp.sequence.sequence_constraints import ConstraintConfig
from stch_amp.vae.tchebycheff import TchebycheffConfig
from stch_amp.vae.vae_update import VAEUpdateConfig, VAEUpdateResult


ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def prediction(sequence: str, loss: float = .2) -> dict:
    """Deliberately fail all property targets while satisfying basic sequence rules."""
    species = ("Escherichia coli", "Pseudomonas aeruginosa", "Staphylococcus aureus")
    return {
        "sequence": sequence, "F1": loss, "F2": loss, "basic_feasible": True,
        "constraint_violation": 0., "hc50_um": 10., "log10_hc50": 1.,
        "robust_log10_hc50": .9, "log10_hc50_uncertainty": .1,
        "mic_um_by_species": dict.fromkeys(species, 100.),
        "log10_mic_by_species": dict.fromkeys(species, 2.),
        "robust_log10_mic_by_species": dict.fromkeys(species, 2.1),
        "log10_mic_uncertainty_by_species": dict.fromkeys(species, .1),
        "broad_log10_mic_score": 2., "robust_broad_log10_mic": 2.1,
        "broad_log10_mic_uncertainty": .1, "mic_ood_penalty": 0., "hc50_ood_penalty": 0.,
    }


def sequence_pool(count: int, seed: int = 123) -> list[str]:
    rng = np.random.default_rng(seed)
    return ["".join(rng.permutation(list(ALPHABET))) for _ in range(count)]


def test_grouped_stch_keeps_exact_groups_and_backfills_history_without_property_quota():
    sequences = sequence_pool(30)
    records, objectives, groups = [], [], []
    for group in range(5):
        for tier in range(6):
            historical = tier < 2 and group < 3
            loss = .1 + tier * .1
            row = prediction(sequences[len(records)], loss)
            records.append({**row, "source_cycle": 0 if historical else 1,
                            "feedback_source": "historical" if historical else "current"})
            objectives.append([loss, loss])
            groups.append(group)
    pool = CandidatePool()
    pool.add(sequences, np.asarray(objectives), records, groups, TchebycheffConfig())
    result = select_feedback_candidates(pool, quality_config=CandidateQualityConfig(), preference_count=5,
        generation_config=CandidateGenerationConfig(fixed_candidate_count=30, target_selected=10,
            historical_feedback_count=5, high_performance_feedback_count=0, max_proposals=1,
            diversity_identity_threshold=1.))
    assert result.metrics["target_reached"]
    assert result.metrics["selected_by_preference"] == [2] * 5
    assert result.metrics["historical_by_preference"] == [1, 1, 1, 0, 0]
    assert result.metrics["current_by_preference"] == [1, 1, 1, 2, 2]
    assert result.metrics["historical_shortfall_reassigned_to_current"] == 2
    assert len(set(result.sequences)) == 10
    # Each group uses its own STCH: it must choose the best available source tiers.
    for group in range(5):
        chosen = result.objectives[result.preference_indices == group, 0]
        assert sorted(chosen) == pytest.approx([.1, .3] if group < 3 else [.1, .2])


def test_fixed_config_ignores_proposal_budget_but_rejects_invalid_fixed_count():
    generation = {"fixed_candidate_count": 30, "target_selected": 10,
                  "historical_feedback_count": 5, "max_proposals": 1,
                  "high_performance_feedback_count": 0}
    update = {"fixed_feedback_count": 10, "historical_candidate_fraction": .5}
    validate_feedback_config(generation, update)
    for count in (True, 0, 9):
        with pytest.raises(ValueError, match="fixed_candidate_count"):
            validate_feedback_config({**generation, "fixed_candidate_count": count}, update)
    config = CandidateGenerationConfig(**generation)
    assert pipeline._should_generate_more(100000, 29, config)
    assert not pipeline._should_generate_more(100000, 30, config)
    assert pipeline._next_proposal_batch_size(100000, config) == config.proposal_batch_size
    assert not pipeline._feedback_selection_due(29, 100, 0, 100000, config)
    assert pipeline._feedback_selection_due(30, 1, 0, 11, config)


def test_mean_score_and_compact_schemas_preserve_rows_and_concentrations():
    guidance = TchebycheffConfig()
    sequences = [ALPHABET, ALPHABET]
    values = np.asarray([[.1, .8], [.2, .5]])
    expected = []
    for f1, f2 in values:
        expected.append(np.mean([.1 * np.logaddexp(w[0]*f1/.1, w[1]*f2/.1)
                                 for w in guidance.preference_vectors]))
    np.testing.assert_allclose(mean_stch_scores(values, guidance), expected)
    rows = [prediction(s) for s in sequences]
    final = compact_frame(sequences, values, rows, guidance)
    assert tuple(final.columns) == FINAL_COLUMNS
    assert len(final) == 2  # Frozen final sampling retains duplicate rows.
    assert final.sequence.tolist() == sequences
    candidate = compact_frame(sequences, values, rows, guidance,
                              preferences=np.array([0, 1]), scores=np.array([.4, .2]))
    assert tuple(candidate.columns) == CANDIDATE_COLUMNS
    assert candidate.length.tolist() == [20, 20]
    assert candidate.mic_ec_um.tolist() == [100., 100.]


def test_final_scoring_uses_frozen_predictors_and_preserves_duplicate_rows(tmp_path, monkeypatch):
    directory = tmp_path / "intermediate"
    directory.mkdir()
    objective = asdict(pipeline.RobustObjectiveConfig())
    signature = {"robust_objectives": objective, "objective_calibration": {}}
    calibration = {"objectives": objective, "calibration": {}, "predictor_signature": signature}
    path = directory / "objective_calibration.json"
    path.write_text(json.dumps(calibration))
    predictor = SimpleNamespace(cache_signature=signature)
    monkeypatch.setattr(pipeline, "_build_property_predictor", lambda *a: predictor)
    closed = []

    class Evaluator:
        def __init__(self, **kwargs):
            assert kwargs["property_predictor"] is predictor
            assert kwargs["cache_path"] == tmp_path / "predictions.sqlite"

        def evaluate(self, sequences):
            return EvaluationBatch(tuple(sequences), np.full((len(sequences), 2), .2),
                np.zeros(len(sequences)), np.ones(len(sequences), dtype=bool),
                tuple(prediction(s) for s in sequences))

        def close(self):
            closed.append(True)

    monkeypatch.setattr(pipeline, "CandidateEvaluator", Evaluator)
    source = {"predictor": {}, "tchebycheff": asdict(TchebycheffConfig())}
    result = pipeline._score_final_activity_cohort(tmp_path, tmp_path, source, [ALPHABET]*2, ConstraintConfig())
    assert tuple(result.columns) == FINAL_COLUMNS
    assert result.sequence.tolist() == [ALPHABET]*2
    assert closed == [True]
    calibration["predictor_signature"] = {"wrong": True}
    path.write_text(json.dumps(calibration))
    with pytest.raises(ValueError, match="frozen iteration predictors"):
        pipeline._score_final_activity_cohort(tmp_path, tmp_path, source, [ALPHABET], ConstraintConfig())


def test_stch_plot_reads_new_mean_column_and_legacy_scores(tmp_path):
    from analysis.plot_stch_score import read_mean_score
    source = tmp_path / "new.csv"
    pd.DataFrame({"stch_score": [.9]*10000, "mean_stch_score": [.1]*10000}).to_csv(source, index=False)
    assert read_mean_score(source) == pytest.approx(.1)
    source = tmp_path / "old.csv"
    pd.DataFrame({"tchebycheff_score": [.4]*10000}).to_csv(source, index=False)
    assert read_mean_score(source) == pytest.approx(.4)


@pytest.mark.parametrize("status", ["collecting", "complete"])
def test_resume_inspection_accepts_first_uncommitted_fixed_cycle(tmp_path, status):
    intermediate = tmp_path / "intermediate"
    cycle = intermediate / "cycles/cycle_000"
    cycle.mkdir(parents=True)
    cache_path = intermediate / "predictions.sqlite"
    config = {"project_root": str(tmp_path),
        "pipeline": {"intermediate_dir": str(intermediate), "output_dir": str(tmp_path / "generation"),
                     "prediction_cache": str(cache_path)},
        "generation": {"fixed_candidate_count": 10000},
        "predictor": {"robust_objectives": {}}}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    (intermediate / "resolved_config.json").write_text(json.dumps(config))
    (intermediate / "objective_calibration.json").write_text(json.dumps({"predictor_signature": {}}))
    (cycle / "summary.json").write_text(json.dumps({"cycle": 0, "status": status}))
    with PredictionCache(cache_path) as cache:
        cache.set_many("synthetic", {ALPHABET: prediction(ALPHABET)})
    report = inspect_resume(config_path)
    assert report["cycles_completed"] == report["next_cycle"] == report["archive_count"] == 0
    assert report["incomplete_cycles"] == [0]
    if status == "collecting":
        (intermediate / "resume").mkdir()
        (intermediate / "resume/cycle_000.json").write_text("{}")
        with pytest.raises(ValueError, match="incomplete summary"):
            inspect_resume(config_path)


@pytest.fixture
def synthetic_iteration(tmp_path, monkeypatch, request):
    """Run the orchestration with fake predictors/trainers and real temporary cache/IO."""
    initial = tmp_path / "initial.keras"
    initial.write_bytes(b"initial")
    objective = pipeline.RobustObjectiveConfig(mic_reference_log10=-2.5, mic_scale=1.5, hc50_scale=.5)
    frozen_signature = {"robust_objectives": asdict(objective), "objective_calibration": {}}
    config = {
        "project_root": str(tmp_path),
        "pipeline": {"output_dir": str(tmp_path / "generation"), "intermediate_dir": str(tmp_path / "intermediate"),
                     "prediction_cache": str(tmp_path / "predictions.sqlite"), "show_progress": False},
        "predictor": {"robust_objectives": asdict(pipeline.RobustObjectiveConfig()),
                      "objective_calibration": {"mic_manifest_path": "mic.csv", "hc50_manifest_path": "hc50.csv"}},
        "vae": {"encoder_path": str(initial), "decoder_path": str(initial), "latent_dim": 2},
        "generation": {"fixed_candidate_count": 30, "target_selected": 10, "historical_feedback_count": 5,
            "high_performance_feedback_count": 0, "max_proposals": 1, "proposal_batch_size": 11,
            "min_feasible_before_selection": 1, "min_proposals_before_stop": 0,
            "diversity_identity_threshold": 1.},
        "vae_update": {"fixed_feedback_count": 10, "historical_candidate_fraction": .5, "show_progress": False},
        "stopping": {"min_cycles": 3, "max_cycles": 3, "monitor_sample_count": 4},
        "tchebycheff": {"show_progress": False},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(pipeline, "configure_visible_gpus", lambda tf: ())
    monkeypatch.setattr(pipeline, "_validate_decoder_length_mode", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "_load_vae_models", lambda *a, **k: (
        object(), SimpleNamespace(get_weights=lambda: [], set_weights=lambda values: None)))
    predictor = SimpleNamespace(objective_config=objective, cache_signature=frozen_signature,
        mic_model_paths=[initial], hc50_model_paths=[initial], support_path=initial,
        calibrate_objective_scales=lambda **kwargs: {"objectives": asdict(objective),
            "predictor_signature": frozen_signature, "calibration": {}})
    monkeypatch.setattr(pipeline, "_build_property_predictor", lambda *a, **k: predictor)
    if getattr(request, "param", False) == "timeout":
        import stch_amp.generation.candidate_selection as selection_module
        monkeypatch.setattr(selection_module, "milp", lambda *a, **k:
                            SimpleNamespace(status=1, message="Time limit", x=None))
    fixed_sequences = sequence_pool(4, seed=30)
    monkeypatch.setattr(pipeline, "generate_fixed_vae_samples", lambda *a, **k: fixed_sequences)

    class Evaluator:
        evaluator_key = "synthetic"
        cache_key_payload = {}
        last_cache_stats = {}

        def __init__(self, **kwargs):
            self.cache = PredictionCache(kwargs["cache_path"])

        def evaluate(self, sequences):
            records = tuple(prediction(s) for s in sequences)
            self.cache.set_many(self.evaluator_key, dict(zip(sequences, records)))
            self.last_cache_stats = {"cache_hits": 0, "cache_misses": len(sequences), "unique_count": len(set(sequences))}
            return EvaluationBatch(tuple(sequences), np.full((len(sequences), 2), .2),
                np.zeros(len(sequences)), np.ones(len(sequences), dtype=bool), records)

        def close(self):
            self.cache.close()

    monkeypatch.setattr(pipeline, "CandidateEvaluator", Evaluator)
    generated = sequence_pool(99)
    calls = []

    def generate(*args, **kwargs):
        start = len(calls) * 11
        sequences = tuple(generated[start:start+11])
        calls.append(sequences)
        return SimpleNamespace(sequences=sequences, raw_sequences=sequences,
            preference_indices=(np.zeros(11, dtype=int) if getattr(request, "param", False) is True else
                                (np.arange(11) + kwargs["preference_offset"]) % 5),
            latent_guidance={"decoded_count": 11, "decoded_length_distribution": {20: 11}}, latent_history=())

    monkeypatch.setattr(pipeline, "_generate_vae_population_result", generate)
    trained = []

    def train(*args, **kwargs):
        folder = args[4]
        folder.mkdir()
        assert kwargs["save_metadata"] is False
        sequences = tuple(args[2]) + tuple(kwargs["historical_sequences"])
        assert not set(sequences).intersection(s for batch in trained for s in batch)
        trained.append(sequences)
        for name in ("encoder.keras", "decoder.keras"):
            (folder / name).write_bytes(b"trained but rejected by monitor")
        return VAEUpdateResult(True, str(folder / "encoder.keras"), str(folder / "decoder.keras"), str(folder),
                               {"training_sequences": list(sequences)})

    monkeypatch.setattr(pipeline, "update_vae", train)
    if getattr(request, "param", False) in (True, "timeout"):
        with pytest.raises(ValueError, match="No qualified best checkpoint"):
            pipeline.run_pipeline(path)
        result = None
    else:
        result = pipeline.run_pipeline(path)
    return SimpleNamespace(root=tmp_path, config=config, config_path=path, result=result,
                           calls=calls, trained=trained, initial=initial, predictor=predictor)


def test_fixed_pipeline_caps_by_admission_order_and_keeps_rejected_models(synthetic_iteration):
    run = synthetic_iteration
    assert len(run.calls) == 9  # Three batches per cycle, despite max_proposals=1.
    for cycle in range(3):
        folder = run.root / f"intermediate/cycles/cycle_{cycle:03d}"
        candidates = pd.read_csv(folder / "candidates_10000.csv")
        current = pd.read_csv(folder / "feedback_1000.csv")
        feedback = pd.read_csv(folder / "feedback_2000.csv")
        expected = [s for batch in run.calls[cycle*3:cycle*3+3] for s in batch][:30]
        assert candidates.sequence.tolist() == expected
        assert tuple(candidates.columns) == CANDIDATE_COLUMNS
        assert tuple(current.columns) == tuple(feedback.columns) == FEEDBACK_COLUMNS
        assert set(current.sequence) == set(feedback.loc[feedback.feedback_source.eq("current"), "sequence"])
        assert feedback.pref_group.value_counts().to_dict() == dict.fromkeys(range(5), 2)
        assert not (folder / "candidate_collection.json").exists()
        assert not (folder / "latent_guidance_history.csv").exists()
        assert not (folder / "update_2000.cvs").exists()
        summary = json.loads((folder / "summary.json").read_text())
        assert summary["status"] == "complete"
        if cycle < 2:
            assert (folder / "vae_update/encoder.keras").is_file()
            assert (folder / "vae_update/decoder.keras").is_file()
            assert summary["vae_update_result"]["adopted_for_next_cycle"] is False
            assert "training_sequences" not in summary["vae_update_result"]["metrics"]
        else:
            assert not (folder / "vae_update").exists()
        manifest = run.root / f"intermediate/resume/cycle_{cycle:03d}.json"
        assert json.loads(manifest.read_text())["schema_version"] == 2
        assert not manifest.with_suffix(".jsonl.gz").exists()
    assert len(pd.read_csv(run.root / "intermediate/cycles/cycle_000/feedback_1000.csv")) == 10
    assert not (run.root / "generation/all_candidates.csv").exists()
    hydrated = read_candidate_frame(run.root / "intermediate/cycles/cycle_000/feedback_2000.csv")
    assert "robust_log10_MIC_Escherichia coli" in hydrated
    assert load_run_summary(run.root)["cycles"][0]["basic_candidate_count"] == 30


@pytest.mark.parametrize(("synthetic_iteration", "expected_reason"), [
    (True, "constrained_feedback_shortfall_in_fixed_cohort"),
    ("timeout", "feedback_solver_unresolved"),
], indirect=["synthetic_iteration"])
def test_fixed_cohort_shortfall_stops_without_more_generation_or_training(synthetic_iteration, expected_reason):
    run = synthetic_iteration
    assert run.result is None
    assert not (run.root / "generation/final_candidates.csv").exists()
    assert len(list((run.root / "intermediate/cycles").glob("cycle_*"))) == 1
    summary = json.loads((run.root / "intermediate/cycles/cycle_000/summary.json").read_text())
    assert summary["candidate_collection"]["feedback_update_candidates"]["solver_status"] == (
        2 if expected_reason == "constrained_feedback_shortfall_in_fixed_cohort" else 1)
    assert len(run.calls) == 3
    assert not run.trained
    folder = run.root / "intermediate/cycles/cycle_000"
    assert len(pd.read_csv(folder / "candidates_10000.csv")) == 30
    empty = read_candidate_frame(folder / "feedback_2000.csv")
    assert empty.empty
    assert {"tchebycheff_preference_index", "tchebycheff_score", "feedback_source"} <= set(empty.columns)
    assert not (folder / "vae_update").exists()


def test_compact_restore_rebuilds_archive_usage_and_rejects_tampering(synthetic_iteration):
    run = synthetic_iteration
    report = {"intermediate_dir": str(run.root / "intermediate"), "cycles_completed": 3,
              "cache_key": "synthetic", "incomplete_cycles": []}
    kwargs = dict(config_path=run.config_path, config=run.config, report=report,
        guidance=TchebycheffConfig(), generation=CandidateGenerationConfig(**run.config["generation"]),
        quality=CandidateQualityConfig(), update=VAEUpdateConfig(**run.config["vae_update"]),
        fixed_samples=lambda *a: pytest.fail("New-format recovery must not replay generation"),
        replay=lambda *a: pytest.fail("New-format recovery must not replay generation"))
    restored = restore_history(**kwargs)
    assert len(restored["archive"]) == 90
    assert set(restored["feedback_use_counts"]) == set(s for batch in run.trained for s in batch)
    assert len(restored["validation_archive"]) == 3
    # Preserve an interrupted training attempt, including one archived after a prior retry.
    pending = run.root / "intermediate/cycles/cycle_003"
    failed = run.root / "intermediate/resume/failed_cycle_003_attempt"
    for folder, sequence in ((pending, ALPHABET), (failed, ALPHABET[::-1])):
        folder.mkdir(parents=True)
        feedback_path = folder / "feedback_2000.csv"
        pd.DataFrame({"sequence": [sequence]}).to_csv(feedback_path, index=False)
        (folder / "summary.json").write_text(json.dumps({"training_started": True,
            "feedback_sha256": file_digest(feedback_path), "validation_sequences": []}))
    report["incomplete_cycles"] = [3]
    recovered = restore_history(**kwargs)
    assert {ALPHABET, ALPHABET[::-1]} <= set(recovered["feedback_use_counts"])
    weights = run.root / "intermediate/cycles/cycle_000/vae_update/decoder.keras"
    weights.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="inputs changed"):
        restore_history(**kwargs)


def test_resume_final_export_does_not_generate_or_train_again(synthetic_iteration, monkeypatch):
    run = synthetic_iteration
    generation = run.root / "generation"
    original_hash = file_digest(generation / "final_candidates.csv")
    generated_count, trained_count = len(run.calls), len(run.trained)
    # Simulate interruption between the committed export and final run summary.
    (generation / "run_summary.json").rename(generation / "interrupted_run_summary.json")
    monkeypatch.setattr(run.predictor, "calibrate_objective_scales", lambda **kwargs:
                        pytest.fail("Resume must load the frozen calibration"))
    recovered = pipeline.run_pipeline(run.config_path, resume=True)
    assert len(run.calls) == generated_count
    assert len(run.trained) == trained_count
    assert file_digest(generation / "final_candidates.csv") == original_hash
    assert recovered["best_checkpoint"]["evaluation_cycle"] == run.result["best_checkpoint"]["evaluation_cycle"]
    assert recovered["final_candidate_count"] == 30
    assert recovered["robust_objective_config"] == run.result["robust_objective_config"]
    assert recovered["robust_objective_config"]["mic_reference_log10"] == -2.5
    assert recovered["robust_objective_config"]["mic_scale"] == 1.5


@pytest.mark.parametrize("field", ["mic_reference_log10", "mic_scale", "hc50_scale"])
@pytest.mark.parametrize("target", ["resolved_config.json", "objective_calibration.json"])
def test_resume_rejects_inconsistent_frozen_calibration(synthetic_iteration, field, target):
    run = synthetic_iteration
    generation = run.root / "generation"
    (generation / "run_summary.json").rename(generation / "interrupted_run_summary.json")
    path = run.root / "intermediate" / target
    saved = json.loads(path.read_text())
    objectives = saved["objectives"] if target == "objective_calibration.json" else saved["predictor"]["robust_objectives"]
    objectives[field] += 1.
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="reference/scales disagree"):
        inspect_resume(run.config_path)


def test_signed_objectives_have_consistent_stch_scores():
    import tensorflow as tf
    from stch_amp.vae.tchebycheff import preference_tensor, smooth_tchebycheff_loss

    values = np.asarray([[2., 1.], [1., .2], [0., .1], [-1., .01]], dtype=np.float32)
    sequences = sequence_pool(4)
    records = [prediction(sequence) for sequence in sequences]
    guidance = TchebycheffConfig()
    pool = CandidatePool()
    pool.add(sequences, values, records, np.arange(4) % 5, guidance)
    selected_scores = pool.arrays()[-1]
    training_loss = smooth_tchebycheff_loss(values, preference_tensor(4, guidance),
        ideal_point=guidance.ideal_point, temperature=guidance.smooth_temperature)
    assert float(training_loss) == pytest.approx(selected_scores.mean(), abs=1e-6)
    all_preference_losses = [float(smooth_tchebycheff_loss(values,
        tf.repeat([weights], len(values), axis=0), ideal_point=guidance.ideal_point,
        temperature=guidance.smooth_temperature)) for weights in guidance.preference_vectors]
    frame = compact_frame(sequences, values, records, guidance)
    monitor = pipeline._monitor_tchebycheff_metrics(values, np.ones(4, dtype=bool), guidance)
    assert frame.mean_stch_score.mean() == pytest.approx(np.mean(all_preference_losses), abs=1e-6)
    assert monitor["monitor_tchebycheff_loss"] == pytest.approx(frame.mean_stch_score.mean(), abs=1e-6)


def test_compact_final_preserves_frozen_duplicates_and_scores_after_sealing(tmp_path, monkeypatch):
    generation = tmp_path / "generation"
    generation.mkdir()
    run_path = generation / "run_summary.json"
    run_path.write_text(json.dumps({"cycles": [], "best_checkpoint": {"encoder": "keep-best"}}))
    output = tmp_path / "final"
    output.mkdir()
    (output / "input_signature.json").write_text("{}")
    model = tmp_path / "epoch_006"
    model.mkdir()
    for name in ("encoder", "decoder"):
        (model / f"{name}.keras").write_bytes(b"epoch6")
    references = tmp_path / "reference"
    references.mkdir()
    pd.DataFrame({"sequence": [ALPHABET]}).to_csv(references / "control_centers.csv", index=False)
    encoder = SimpleNamespace(predict=lambda *a, **k: (np.zeros((1,64)), np.zeros((1,64)), None))
    monkeypatch.setattr(pipeline, "_load_vae_models", lambda *a, **k: (encoder, None))
    calls = []

    def decode(*args, **kwargs):
        assert kwargs["queue_arrays"]["latents"].shape == (512, 64)
        calls.append(1)
        return pd.DataFrame({"sequence": [ALPHABET]*512, "scored_sequence": [ALPHABET]*512})

    monkeypatch.setattr(pipeline, "_decode_activity_queue", decode)

    def score(source, directory, config, sequences, constraints):
        assert len(sequences) == 10000
        assert len(calls) == 20
        return compact_frame(sequences, np.full((10000,2), .2),
                             [prediction(s) for s in sequences], TchebycheffConfig())

    monkeypatch.setattr(pipeline, "_score_final_activity_cohort", score)
    context = {"root": output, "source_dir": tmp_path, "model_dir": model, "reference_dir": references}
    signature = {"seed": 123, "max_proposals": 100352, "local_scale": .35}
    def interrupted_score(*args):
        raise RuntimeError("interrupted scoring")

    monkeypatch.setattr(pipeline, "_score_final_activity_cohort", interrupted_score)
    with pytest.raises(RuntimeError, match="interrupted scoring"):
        pipeline._generate_compact_activity_batch(context, {}, signature, ConstraintConfig(), stage="all")
    assert len(json.loads((output / "generation_state.json").read_text())["sequences"]) == 10000
    monkeypatch.setattr(pipeline, "_score_final_activity_cohort", score)
    monkeypatch.setattr(pipeline, "_decode_activity_queue", lambda *a, **k: pytest.fail("Must reuse sealed sequences"))
    result = pipeline._generate_compact_activity_batch(context, {}, signature, ConstraintConfig(), stage="all")
    assert result["n_generated"] == 10000
    assert tuple(pd.read_csv(output / "cohorts.csv").columns) == FINAL_COLUMNS
    assert len(set(pd.read_csv(output / "cohorts.csv").sequence)) == 1
    assert (output / "cohorts.fasta").read_text().count(">final_") == 10000
    assert not (output / "proposals").exists()
    record = json.loads((output / "generation.json").read_text())
    assert record["terminal_epoch"] == 6
    assert record["model_sha256"]["decoder"] == file_digest(model / "decoder.keras")
    run = json.loads(run_path.read_text())
    assert run["best_checkpoint"] == {"encoder": "keep-best"}
    run.pop("final_result")
    run_path.write_text(json.dumps(run))
    monkeypatch.setattr(pipeline, "_score_final_activity_cohort", lambda *a: pytest.fail("Must reuse sealed result"))
    pipeline._generate_compact_activity_batch(context, {}, signature, ConstraintConfig(), stage="all")
    assert json.loads(run_path.read_text())["final_result"]["csv"] == str(output / "cohorts.csv")
