from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import stch_amp.generation.pipeline as pipeline
from stch_amp.gen_iter import VAEPopulationResult
from stch_amp.generation.candidate_quality import CandidateQualityConfig
from stch_amp.generation.candidate_selection import (
    CandidateGenerationConfig,
    CandidateSelection,
)
from stch_amp.generation.pipeline import (
    FinalHarvestConfig,
    _choose_latent_centres,
    _final_harvest_should_run,
    _load_dbaasp_composition_reference,
    _monitor_tchebycheff_metrics,
    _next_proposal_batch_size,
    _summarize_decoded_lengths,
    _should_generate_more,
    _validate_decoder_length_mode,
    _updated_monitor_decision,
)
from stch_amp.vae.decoder_utils import DECODER_LENGTH_MODE
from stch_amp.vae.tchebycheff import TchebycheffConfig
from stch_amp.vae.vae_update import VAEUpdateConfig
from stch_amp.generation.progress import IterationStopConfig


PROJECT_DIR = Path(__file__).resolve().parents[1]


def test_formal_generation_collects_exact_fixed_cohort_without_proposal_cap():
    path = PROJECT_DIR / "configs/iterative_generation.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    generation = CandidateGenerationConfig(**config["generation"])
    assert generation.target_selected == 2000
    assert generation.historical_feedback_count == 1000
    assert generation.max_proposals == 50000
    assert config["vae_update"]["fixed_feedback_count"] == 2000
    assert generation.high_performance_feedback_count == 0
    assert generation.fixed_candidate_count == 10000
    assert generation.min_feasible_before_selection == 10000
    assert _should_generate_more(12288, 0, generation)
    assert _should_generate_more(12288, 1000, generation)
    assert _should_generate_more(12288, 2000, generation)
    assert _should_generate_more(generation.max_proposals * 2, 9999, generation)
    assert not _should_generate_more(generation.max_proposals * 2, 10000, generation)
    harvest = FinalHarvestConfig(**config["final_harvest"])
    assert not _final_harvest_should_run(
        harvest, stop_reason="constrained_feedback_shortfall_at_proposal_cap"
    )


@pytest.mark.parametrize("improvement,expected", [(0.0, False), (0.0019, False), (0.002, True), (0.01, True)])
def test_updated_monitor_accepts_only_sufficient_stch_improvement(improvement, expected):
    objectives = np.asarray([[0.5, 0.6], [0.4, 0.8]])
    feasible = np.ones(2, dtype=bool)
    guidance = TchebycheffConfig()
    loss = _monitor_tchebycheff_metrics(objectives, feasible, guidance)["monitor_tchebycheff_loss"]
    accepted, metrics = _updated_monitor_decision(
        objectives, feasible, previous_loss=loss + improvement,
        guidance=guidance, stopping=IterationStopConfig(),
    )
    assert accepted is expected
    assert metrics["monitor_loss_decrease"] == pytest.approx(improvement)


def test_updated_monitor_rejects_no_feasible_samples():
    accepted, metrics = _updated_monitor_decision(
        np.zeros((2, 2)), [False, False], previous_loss=1.0,
        guidance=TchebycheffConfig(), stopping=IterationStopConfig(),
    )
    assert not accepted
    assert metrics["monitor_rejection"] == "no_finite_feasible_monitor_samples"


def test_repository_generation_config_matches_candidate_schema():
    config_path = PROJECT_DIR / "configs" / "iterative_generation.json"
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    generation_config = CandidateGenerationConfig(**config["generation"])
    update_config = VAEUpdateConfig(**config["vae_update"])

    assert generation_config.composition_cluster_count == 8
    assert generation_config.composition_reference_path == (
        "data/dbaasp.json"
    )
    assert config["vae"]["local_fraction"] == pytest.approx(0.5)
    assert update_config.feedback_cluster_cap_fraction == pytest.approx(0.3)
    assert config["final_harvest"] == {
        "sampling_mode": "mixed",
        "enabled": False,
        "target_candidates": 10000,
        "max_proposals": 30000,
        "only_on_converged": True,
    }


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [("converged", True), ("max_cycles_reached", False), ("interrupted", False), (None, False)],
)
def test_final_harvest_runs_only_after_normal_convergence(stop_reason, expected):
    assert _final_harvest_should_run(
        FinalHarvestConfig(enabled=True, only_on_converged=True),
        stop_reason=stop_reason,
    ) is expected


def test_final_harvest_can_be_enabled_for_other_stop_reasons():
    assert _final_harvest_should_run(
        FinalHarvestConfig(enabled=True, only_on_converged=False),
        stop_reason="max_cycles_reached",
    )


def test_final_harvest_requires_a_reachable_target():
    with pytest.raises(ValueError, match="at least target_candidates"):
        FinalHarvestConfig(target_candidates=5000, max_proposals=4999)


def _harvest_feedback_row(sequence, mic=(0.6, 0.6, 0.6), hc50=2.4, **extra):
    species = ("Staphylococcus aureus", "Escherichia coli", "Pseudomonas aeruginosa")
    return {
        "sequence": sequence, "basic_feasible": True, "source_cycle": 25,
        "robust_log10_hc50": hc50,
        "broad_log10_mic_uncertainty": 0.1,
        "mic_ood_penalty": 0.0, "hc50_ood_penalty": 0.0,
        **{f"robust_log10_MIC_{name}": value for name, value in zip(species, mic)},
        **extra,
    }


def test_cycle_exports_rank_full_pool_and_preserve_feedback_sources(tmp_path):
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    sequences = tuple(
        "K" + "".join(alphabet[(index // (20**power)) % 20] for power in range(4))
        for index in range(10_002)
    )
    records = tuple(
        _harvest_feedback_row(
            sequence, mic=(1.5 - index * .00005,) * 3,
            basic_feasible=True, source_cycle=2, selected_for_vae_update=False,
        )
        for index, sequence in enumerate(sequences)
    )
    objectives = np.ones((len(sequences), 2))
    pool = CandidateSelection(
        sequences, objectives, records, np.arange(len(sequences)) % 5,
        np.arange(len(sequences), dtype=float), {},
    )
    feedback = CandidateSelection(
        (sequences[0], "WWWWWW"), np.ones((2, 2)),
        ({**records[0], "feedback_source": "current", "selected_for_vae_update": True},
         _harvest_feedback_row("WWWWWW", source_cycle=0, feedback_source="historical",
                               selected_for_vae_update=True)),
        np.asarray([0, 1]), np.ones(2), {},
    )
    metrics = pipeline._write_cycle_candidates(tmp_path, pool, feedback, CandidateQualityConfig())
    top = pd.read_csv(tmp_path / "candidates_10000.csv")
    current = pd.read_csv(tmp_path / "feedback_1000.csv")
    full = pd.read_csv(tmp_path / "update_2000.cvs")
    assert len(top) == 10_000
    assert top.sequence.iloc[0] == sequences[-1]
    assert sequences[0] not in set(top.sequence)
    assert top.feedback_four_target_score.is_monotonic_increasing
    assert top.performance_rank.tolist() == list(range(1, 10_001))
    assert current.sequence.tolist() == [sequences[0]]
    pd.testing.assert_frame_equal(current, full.loc[full.feedback_source.eq("current")].reset_index(drop=True))
    assert full.sequence.tolist() == list(feedback.sequences)
    assert metrics["current_feedback_count"] == metrics["historical_feedback_count"] == 1
    assert len(pool.sequences) == 10_002
    assert {path.name for path in tmp_path.iterdir()} == {
        "candidates_10000.csv", "feedback_1000.csv", "update_2000.cvs",
    }


def test_first_cycle_exports_every_current_training_sequence(tmp_path):
    sequences = ("ACDEFG", "HIKLMN")
    records = tuple(_harvest_feedback_row(
        sequence, feedback_source="current", basic_feasible=True,
        source_cycle=0, selected_for_vae_update=True,
    ) for sequence in sequences)
    feedback = CandidateSelection(
        sequences, np.ones((2, 2)), records, np.asarray([0, 1]), np.ones(2), {},
    )
    pipeline._write_cycle_candidates(tmp_path, feedback, feedback, CandidateQualityConfig())
    current = pd.read_csv(tmp_path / "feedback_1000.csv")
    full = pd.read_csv(tmp_path / "update_2000.cvs")
    pd.testing.assert_frame_equal(current, full)
    assert len(current) == 2
    top = pd.read_csv(tmp_path / "candidates_10000.csv")
    assert top.selected_for_vae_update.all()
    assert top.sequence.tolist() == sorted(sequences)


def test_feedback_path_supports_new_and_existing_experiments(tmp_path):
    legacy = tmp_path / "update_candidates.csv"
    legacy.write_text("sequence\nACDEFG\n")
    assert pipeline._cycle_feedback_path(tmp_path) == legacy
    current = tmp_path / "update_2000.cvs"
    current.write_text("sequence\nHIKLMN\n")
    assert pipeline._cycle_feedback_path(tmp_path) == current


def test_outer_cycles_keep_compact_outputs_and_monitor_results(tmp_path, monkeypatch):
    from stch_amp.generation.candidate_evaluator import EvaluationBatch
    from stch_amp.vae.vae_update import VAEUpdateResult

    weights = tmp_path / "initial.keras"
    weights.write_bytes(b"initial")
    config = {
        "pipeline": {"output_dir": str(tmp_path / "generation"),
                     "intermediate_dir": str(tmp_path / "intermediate"),
                     "prediction_cache": str(tmp_path / "cache.sqlite"), "show_progress": False},
        "predictor": {"objective_calibration": {"mic_manifest_path": "mic.csv",
                                                 "hc50_manifest_path": "hc50.csv"}},
        "vae": {"encoder_path": str(weights), "decoder_path": str(weights), "latent_dim": 2},
        "generation": {"target_selected": 5, "high_performance_feedback_count": 1,
                       "historical_feedback_count": 0, "min_feasible_before_selection": 1,
                       "min_proposals_before_stop": 0, "max_proposals": 10,
                       "proposal_batch_size": 10, "diversity_identity_threshold": 1.0},
        "vae_update": {"fixed_feedback_count": 5, "historical_candidate_fraction": 0.,
                       "show_progress": False},
        "stopping": {"min_cycles": 2, "max_cycles": 2, "monitor_sample_count": 4},
        "tchebycheff": {"show_progress": False},
    }
    monkeypatch.setattr(pipeline, "load_config", lambda path: (config, tmp_path))
    monkeypatch.setattr(pipeline, "configure_visible_gpus", lambda tf: ())
    predictor = SimpleNamespace(
        objective_config=pipeline.RobustObjectiveConfig(),
        calibrate_objective_scales=lambda **kwargs: {},
        mic_model_paths=[weights], hc50_model_paths=[weights], support_path=weights,
    )
    monkeypatch.setattr(pipeline, "_build_property_predictor", lambda *args: predictor)
    monkeypatch.setattr(pipeline, "_validate_decoder_length_mode", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "_load_vae_models", lambda *args, **kwargs: (
        object(), SimpleNamespace(get_weights=lambda: [], set_weights=lambda values: None),
    ))
    state = {"fixed": 0, "generation": 0}

    def fixed(*args, **kwargs):
        state["fixed"] += 1
        return ("ACDEFG", "HIKLMN", "PQRSTV", "WYACDE")

    class Evaluator:
        last_cache_stats = {}
        evaluator_key = "test"
        cache_key_payload = {}

        def __init__(self, **kwargs):
            pass

        def evaluate(self, sequences):
            post = len(sequences) == 4 and state["fixed"] == 2
            return EvaluationBatch(
                tuple(sequences), np.full((len(sequences), 2), .8 if post else .2),
                np.zeros(len(sequences)), np.ones(len(sequences), dtype=bool),
                tuple(_harvest_feedback_row(
                    sequence, basic_feasible=True, robust_broad_log10_mic=.6,
                    broad_log10_mic_score=.6,
                    hc50=1.5 if post else 2.4,
                    source_cycle=max(state["generation"] - 1, 0),
                ) for sequence in sequences),
            )

        def close(self):
            pass

    def generate(*args, **kwargs):
        prefix = "AC"[state["generation"]]
        state["generation"] += 1
        sequences = tuple(prefix + "ACDEFGHIKLMNPQRSTVWY"[i] + "KLME" for i in range(10))
        return SimpleNamespace(
            sequences=sequences, raw_sequences=sequences, preference_indices=np.arange(10) % 5,
            latent_guidance={"decoded_count": 10, "decoded_length_distribution": {6: 10}},
            latent_history=(),
        )

    def select(pool, **kwargs):
        sequences, objectives, records, preferences, scores = pool.arrays()
        indices = [i for i, row in enumerate(records) if row["feedback_source"] == "current"][:5]
        return CandidateSelection(
            tuple(sequences[i] for i in indices), objectives[indices],
            tuple(records[i] for i in indices), preferences[indices], scores[indices],
            {"target_reached": len(indices) == 5},
        )

    def update(*args, **kwargs):
        folder = args[4]
        folder.mkdir()
        for name in ("encoder.keras", "decoder.keras"):
            (folder / name).write_bytes(b"candidate")
        (folder / "update_metadata.json").write_text("{}")
        return VAEUpdateResult(True, str(folder / "encoder.keras"),
                               str(folder / "decoder.keras"), str(folder), {})

    monkeypatch.setattr(pipeline, "generate_fixed_vae_samples", fixed)
    monkeypatch.setattr(pipeline, "CandidateEvaluator", Evaluator)
    monkeypatch.setattr(pipeline, "_generate_vae_population_result", generate)
    monkeypatch.setattr(pipeline, "select_feedback_candidates", select)
    monkeypatch.setattr(pipeline, "update_vae", update)
    (tmp_path / 'config.json').write_text(json.dumps(config), encoding='utf-8')
    result = pipeline.run_pipeline(tmp_path / "config.json")
    assert result["cycles_completed"] == 2
    folder = tmp_path / "intermediate/cycles/cycle_000"
    assert {item.name for item in folder.iterdir()} == {
        "candidates_10000.csv", "feedback_1000.csv", "update_2000.cvs", "summary.json",
        "candidate_collection.json", "latent_guidance_history.csv", "vae_update",
    }
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["fixed_sample_metrics"]["strict_four_target_joint_count"] == 4
    post = summary["vae_update_result"]["post_update_fixed_metrics"]
    assert post["proposal_count"] == post["feasible_count"] == 4
    assert post["strict_four_target_joint_count"] == 0
    assert summary["vae_update_result"]["adopted_for_next_cycle"] is False
    assert "batches" not in json.loads((folder / "candidate_collection.json").read_text())
    assert result["best_checkpoint"]["feedback_candidates_csv"].endswith("update_2000.cvs")
    assert len(pd.read_csv(tmp_path / "generation/all_candidates.csv")) == 20


def _resume_fixture(tmp_path, *, cache_hit=False):
    from dataclasses import asdict
    from stch_amp.config_io import write_json
    from stch_amp.generation.prediction_cache import PredictionCache
    from stch_amp.generation.candidate_selection import CandidatePool

    intermediate = tmp_path / 'intermediate'
    folder = intermediate / 'cycles/cycle_000'
    folder.mkdir(parents=True)
    (tmp_path / 'generation').mkdir()
    weights = tmp_path / 'weights.keras'
    weights.write_bytes(b'weights')
    config = {'project_root': str(tmp_path),
        'pipeline': {'intermediate_dir': str(intermediate), 'output_dir': str(tmp_path / 'generation'),
                     'prediction_cache': str(tmp_path / 'predictions.sqlite')},
        'predictor': {'robust_objectives': asdict(pipeline.RobustObjectiveConfig()),
                      'objective_calibration': {'mic_manifest_path': 'mic.csv', 'hc50_manifest_path': 'hc50.csv'}},
        'vae': {'encoder_path': str(weights), 'decoder_path': str(weights), 'latent_center_count': 3, 'latent_dim': 2},
        'generation': {'target_selected': 5, 'high_performance_feedback_count': 1, 'historical_feedback_count': 0,
                       'min_feasible_before_selection': 1, 'min_proposals_before_stop': 0, 'max_proposals': 10,
                       'proposal_batch_size': 10, 'composition_cluster_count': 0, 'diversity_identity_threshold': 1.},
        'vae_update': {'fixed_feedback_count': 5, 'historical_candidate_fraction': 0., 'show_progress': False},
        'stopping': {'min_cycles': 2, 'max_cycles': 2, 'monitor_sample_count': 4},
        'tchebycheff': {'show_progress': False}}
    config_path = tmp_path / 'config.json'
    write_json(config_path, config)
    write_json(intermediate / 'resolved_config.json', config)
    objectives_config = asdict(pipeline.RobustObjectiveConfig())
    write_json(intermediate / 'objective_calibration.json', {
        'objectives': objectives_config, 'calibration': {},
        'predictor_signature': {'robust_objectives': objectives_config, 'objective_calibration': {}}})
    sequences = tuple('A' + 'CDEFGH'[i] + 'KLMNPQ' for i in range(6))
    records = tuple(_harvest_feedback_row(
        s, source_cycle=0, F1=.2, F2=.3,
        broad_log10_mic_score=.6, robust_broad_log10_mic=.6,
    ) for s in sequences)
    guidance = TchebycheffConfig(show_progress=False)
    pool = CandidatePool()
    pool.add(sequences, np.full((6, 2), [.2, .3]), records, np.arange(6) % 5, guidance)
    s, objectives, records, preferences, scores = pool.arrays()
    selection = pipeline._annotate_selection(CandidateSelection(s, objectives, records, preferences, scores, {}),
        cycle=0, preferences=guidance.preference_vectors, selected_for_vae_update=False)
    feedback = CandidateSelection(s[:5], objectives[:5],
        tuple({**row, 'feedback_source': 'current'} for row in records[:5]), preferences[:5], scores[:5], {})
    exports = pipeline._write_cycle_candidates(folder, selection, feedback, CandidateQualityConfig())
    summary = {'cycle': 0, 'basic_candidate_count': 6, 'cross_cycle_candidate_count': 6,
        'candidate_exports': exports, 'vae_updated': False,
        'active_encoder_after_cycle': str(weights), 'active_decoder_after_cycle': str(weights),
        'validation_sequences': [sequences[-1]],
        'vae_update_result': {'trainer_accepted': False, 'effective_update_count': 0},
        'stopping': {'should_stop': False, 'reason': None, 'stagnant_count': 0,
                     'metrics': {'current_tchebycheff_loss': .3}},
        'candidate_collection': {'batches': [{'batch': 0, 'decoded_count': 6, 'pool_admitted_count': 6,
            'raw_prediction_cache': {'unique_count': 6, 'cache_hits': int(cache_hit), 'cache_misses': 6-int(cache_hit)},
            'optimized_prediction_cache': {'cache_misses': 0}}]}}
    write_json(folder / 'summary.json', summary)
    monitor = sequences[0] if cache_hit else 'MONITOR'
    cache = PredictionCache(tmp_path / 'predictions.sqlite')
    cache.set_many('test', {monitor: dict(records[0])})
    cache.set_many('test', {s: dict(row) for s, row in zip(sequences, records) if s != monitor})
    cache.close()
    return config_path, config, selection, monitor, guidance


@pytest.mark.parametrize('cache_hit', [False, True])
def test_resume_recovers_full_ordered_history_and_reuses_verified_checkpoint(tmp_path, cache_hit):
    from stch_amp.generation.resume import inspect_resume, restore_history
    path, config, selection, monitor, guidance = _resume_fixture(tmp_path, cache_hit=cache_hit)
    calls = []

    def replay(*args):
        calls.append(args)
        return SimpleNamespace(sequences=selection.sequences)

    def restore(report, fixed):
        return restore_history(path, config, report, guidance,
            CandidateGenerationConfig(target_selected=5, composition_cluster_count=0, diversity_identity_threshold=1.),
            CandidateQualityConfig(), VAEUpdateConfig(), fixed, replay)

    report = inspect_resume(path)
    state = restore(report, lambda path: [monitor])
    assert state['archive'].arrays()[0] == selection.sequences
    np.testing.assert_array_equal(state['archive'].arrays()[3], selection.preference_indices)
    assert state['validation_archive'] == {selection.sequences[-1]}
    assert len(state['feedback_use_counts']) == 5
    assert len(calls) == int(cache_hit)
    report = inspect_resume(path)
    assert report['checkpoint_cycles'] == 1 and report['legacy_cycles'] == 0
    assert report['legacy_batches_requiring_replay'] == 0
    state = restore(report, lambda path: pytest.fail('Committed checkpoints must not replay monitors'))
    assert state['archive'].arrays()[0] == selection.sequences
    assert len(calls) == int(cache_hit)


def test_resume_rejects_cache_order_or_checkpoint_tampering(tmp_path):
    from stch_amp.generation.resume import inspect_resume, restore_history
    path, config, selection, monitor, guidance = _resume_fixture(tmp_path)
    generation = CandidateGenerationConfig(target_selected=5, composition_cluster_count=0, diversity_identity_threshold=1.)
    report = inspect_resume(path)
    with pytest.raises(ValueError, match='cache order mismatch'):
        restore_history(path, config, report, guidance, generation, CandidateQualityConfig(),
                        VAEUpdateConfig(), lambda path: ['WRONG'], lambda *args: None)
    restore_history(path, config, report, guidance, generation, CandidateQualityConfig(),
                    VAEUpdateConfig(), lambda path: [monitor], lambda *args: None)
    data = tmp_path / 'intermediate/resume/cycle_000.jsonl.gz'
    with data.open('ab') as handle:
        handle.write(b'changed')
    with pytest.raises(ValueError, match='checkpoint inputs changed'):
        restore_history(path, config, inspect_resume(path), guidance, generation, CandidateQualityConfig(),
                        VAEUpdateConfig(), lambda path: pytest.fail('Must reject before replay'), lambda *args: None)


def test_resume_check_refuses_changed_configuration_and_nonconsecutive_cycles(tmp_path):
    from stch_amp.generation.resume import inspect_resume
    path, config, *_ = _resume_fixture(tmp_path)
    config['vae']['latent_center_count'] = 4
    path.write_text(json.dumps(config), encoding='utf-8')
    with pytest.raises(ValueError, match='original generation configuration'):
        inspect_resume(path)
    config['vae']['latent_center_count'] = 3
    path.write_text(json.dumps(config), encoding='utf-8')
    (tmp_path / 'intermediate/cycles/cycle_002').mkdir()
    with pytest.raises(ValueError, match='at most one incomplete cycle'):
        inspect_resume(path)


def test_historical_replay_kernel_is_bound_to_original_inputs(tmp_path):
    import importlib.util
    import marshal
    import sys
    from stch_amp.config_io import file_digest, write_json
    from stch_amp.generation.resume import inspect_resume, load_historical_kernel

    path, *_ = _resume_fixture(tmp_path)
    report = inspect_resume(path)
    assert load_historical_kernel(path, report) is None
    directory = tmp_path / 'intermediate/resume'
    directory.mkdir()
    data = directory / 'historical.pyc'
    code = compile('class LatentGuidanceKernel:\n    original = True\n', '<historical>', 'exec')
    data.write_bytes(importlib.util.MAGIC_NUMBER + bytes(12) + marshal.dumps(code))
    write_json(directory / 'historical_kernel.json', {
        'filename': data.name, 'python_cache_tag': sys.implementation.cache_tag,
        'sha256': file_digest(data), 'config_sha256': file_digest(path),
        'evaluator_key': report['cache_key'],
    })
    assert load_historical_kernel(path, report).original
    data.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Historical replay kernel'):
        load_historical_kernel(path, report)


def test_legacy_resume_replays_post_update_monitor_with_distributed_inference(tmp_path):
    from stch_amp.config_io import write_json
    from stch_amp.generation.prediction_cache import PredictionCache
    from stch_amp.generation.resume import inspect_resume, restore_history
    path, config, selection, monitor, guidance = _resume_fixture(tmp_path)
    summary_path = tmp_path / 'intermediate/cycles/cycle_000/summary.json'
    summary = json.loads(summary_path.read_text())
    summary['vae_update_result'].update(post_update_fixed_metrics={}, decoder_path=config['vae']['decoder_path'])
    write_json(summary_path, summary)
    cache = PredictionCache(tmp_path / 'predictions.sqlite')
    cache.set_many('test', {'POST': {'sequence': 'POST'}})
    cache.close()
    phases = []

    def fixed(path, distributed=False):
        phases.append(distributed)
        return ['POST'] if distributed else [monitor]

    restore_history(path, config, inspect_resume(path), guidance,
        CandidateGenerationConfig(target_selected=5, composition_cluster_count=0, diversity_identity_threshold=1.),
        CandidateQualityConfig(), VAEUpdateConfig(), fixed, lambda *args: None)
    assert phases == [False, True]


def test_resume_continues_next_cycle_with_full_archive_and_no_past_training(tmp_path, monkeypatch):
    from stch_amp.config_io import file_digest
    from stch_amp.generation.candidate_evaluator import EvaluationBatch
    from stch_amp.generation.resume import inspect_resume, restore_history
    path, config, selection, monitor, guidance = _resume_fixture(tmp_path)
    restore_history(path, config, inspect_resume(path), guidance,
        CandidateGenerationConfig(**config['generation']), CandidateQualityConfig(), VAEUpdateConfig(),
        lambda path: [monitor], lambda *args: pytest.fail('No replay required'))
    original_summary = tmp_path / 'intermediate/cycles/cycle_000/summary.json'
    original_digest = file_digest(original_summary)
    weights = tmp_path / 'weights.keras'
    objective_config = pipeline.RobustObjectiveConfig()
    predictor = SimpleNamespace(objective_config=objective_config,
        cache_signature={'robust_objectives': config['predictor']['robust_objectives']},
        mic_model_paths=[weights], hc50_model_paths=[weights], support_path=weights,
        calibrate_objective_scales=lambda **kwargs: pytest.fail('Must reuse saved calibration'))
    monkeypatch.setattr(pipeline, 'configure_visible_gpus', lambda tf: ())
    monkeypatch.setattr(pipeline, '_build_property_predictor', lambda *args: predictor)
    monkeypatch.setattr(pipeline, '_validate_decoder_length_mode', lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, '_load_vae_models', lambda *args, **kwargs:
        (object(), SimpleNamespace(get_weights=lambda: [], set_weights=lambda values: None)))
    monkeypatch.setattr(pipeline, 'generate_fixed_vae_samples', lambda *args, **kwargs:
        ('ACDEFG', 'HIKLMN', 'PQRSTV', 'WYACDE'))
    monkeypatch.setattr(pipeline, 'update_vae', lambda *args, **kwargs: pytest.fail('Must not repeat completed training'))

    class Evaluator:
        evaluator_key = 'test'
        cache_key_payload = {}
        last_cache_stats = {}

        def __init__(self, **kwargs):
            pass

        def evaluate(self, sequences):
            return EvaluationBatch(tuple(sequences), np.full((len(sequences), 2), .2),
                np.zeros(len(sequences)), np.ones(len(sequences), bool),
                tuple(_harvest_feedback_row(s, source_cycle=1, F1=.2, F2=.2,
                    robust_broad_log10_mic=.6, broad_log10_mic_score=.6,
                    hc50_um=10**2.4, log10_hc50=2.4) for s in sequences))

        def close(self):
            pass

    monkeypatch.setattr(pipeline, 'CandidateEvaluator', Evaluator)
    calls = []

    def generate(*args, **kwargs):
        calls.append(kwargs['seed'])
        sequences = tuple('K' + 'ACDEFGHIKL'[i] + 'MNPQRS' for i in range(10))
        return SimpleNamespace(sequences=sequences, raw_sequences=sequences,
            preference_indices=np.arange(10) % 5, latent_history=(),
            latent_guidance={'decoded_count': 10, 'decoded_length_distribution': {8: 10}})

    def select(pool, **kwargs):
        sequences, objectives, records, preferences, scores = pool.arrays()
        indices = [i for i, row in enumerate(records) if row['feedback_source'] == 'current'][:5]
        return CandidateSelection(tuple(sequences[i] for i in indices), objectives[indices],
            tuple(records[i] for i in indices), preferences[indices], scores[indices],
            {'target_reached': len(indices) == 5})

    monkeypatch.setattr(pipeline, '_generate_vae_population_result', generate)
    monkeypatch.setattr(pipeline, 'select_feedback_candidates', select)
    (tmp_path / 'intermediate/cycles/cycle_001').mkdir()
    (tmp_path / 'intermediate/cycles/cycle_001/partial.txt').write_text('retained')
    result = pipeline.run_pipeline(path, resume=True)
    assert calls == [2025 + 10000]
    assert result['cycles_completed'] == 2
    assert result['all_candidate_count'] == 16
    assert file_digest(original_summary) == original_digest
    assert weights.read_bytes() == b'weights'
    assert list((tmp_path / 'intermediate/resume').glob('failed_cycle_001_*/partial.txt'))


def test_harvest_centres_use_internal_worst_species_hc50_and_diversity(tmp_path):
    path = tmp_path / "feedback.csv"
    pd.DataFrame([
        _harvest_feedback_row("ACDEFGHIKL", mic=(0.0, 0.0, 1.5), esAMPMIC=0.0),
        _harvest_feedback_row("MNPQRSTVWY", esAMPMIC=100.0),
        _harvest_feedback_row("MNPQRSTVWA", mic=(0.7, 0.7, 0.7)),
        _harvest_feedback_row("LKIGHFEDCA", hc50=1.0),
        _harvest_feedback_row("VRYTWPQNMS", mic=(0.0, 0.0, 0.0), mic_ood_penalty=0.9),
    ]).to_csv(path, index=False)
    centres = pipeline._select_final_harvest_centres(
        path, cycle=25, count=4, quality_config=CandidateQualityConfig(),
        similarity_threshold=0.65,
    )
    assert centres["sequence"].tolist() == ["MNPQRSTVWY", "ACDEFGHIKL", "LKIGHFEDCA"]
    assert centres["latent_origin_id"].tolist() == [
        "cycle=25:candidate=1", "cycle=25:candidate=0", "cycle=25:candidate=3",
    ]
    assert centres["harvest_center_score"].is_monotonic_increasing
    with pytest.raises(ValueError, match="source_cycle"):
        pipeline._select_final_harvest_centres(
            path, cycle=24, count=4, quality_config=CandidateQualityConfig(),
            similarity_threshold=0.65,
        )


def test_mixed_feedback_preserves_origin_and_harvest_cycle(tmp_path):
    selection = CandidateSelection(
        ("ACDEFGHIKL", "MNPQRSTVWY"), np.zeros((2, 2)),
        (_harvest_feedback_row("ACDEFGHIKL", source_cycle=3, feedback_source="historical"),
         _harvest_feedback_row("MNPQRSTVWY", source_cycle=25, feedback_source="current")),
        np.asarray([0, 1]), np.zeros(2), {},
    )
    annotated = pipeline._annotate_selection(
        selection, cycle=25, preferences=TchebycheffConfig().preference_vectors,
        selected_for_vae_update=True,
    )
    assert [r["source_cycle"] for r in annotated.records] == [3, 25]
    assert [r["feedback_cycle"] for r in annotated.records] == [25, 25]
    current, history = pipeline._split_feedback_sources(annotated)
    assert current.sequences == ("MNPQRSTVWY",)
    assert history.sequences == ("ACDEFGHIKL",)
    path = tmp_path / "feedback.csv"
    pd.DataFrame(annotated.records).to_csv(path, index=False)
    centres = pipeline._select_final_harvest_centres(
        path, cycle=25, count=2, quality_config=CandidateQualityConfig(), similarity_threshold=0.65,
    )
    assert len(centres) == 2


def test_monitor_reads_nested_species_scores_and_separates_uncertainty():
    species = ("Staphylococcus aureus", "Escherichia coli", "Pseudomonas aeruginosa")
    records = []
    for uncertainty in (.1, .4):
        records.append({
            "log10_mic_by_species": {name: .7 for name in species},
            "log10_mic_uncertainty_by_species": {name: uncertainty for name in species},
            "robust_log10_mic_by_species": {name: .7 + uncertainty for name in species},
            "broad_log10_mic_uncertainty": .1,
            "robust_log10_hc50": 2.1,
            "mic_ood_penalty": 0., "hc50_ood_penalty": 0.,
        })
    records.append({})
    batch = SimpleNamespace(records=records, feasible=[True, True, False],
                            sequences=["AAA", "CCC", "GGG"])
    metrics = pipeline._strict_monitor_metrics(batch, CandidateQualityConfig())
    assert metrics["strict_four_target_joint_fraction"] == pytest.approx(1/3)
    for name in species:
        assert metrics["strict_species_mic_pass_fraction"][name] == pytest.approx(1/3)
        values = metrics["mic_prediction_components_by_species"][name]
        assert values["basic_scored_count"] == 2
        assert values["mean_log10_mic"] == pytest.approx(.7)
        assert values["mean_uncertainty_log10_mic"] == pytest.approx(.25)
        assert values["mean_robust_log10_mic"] == pytest.approx(.95)


def test_monitor_does_not_report_missing_mic_scores_as_zero():
    batch = SimpleNamespace(records=[{}], feasible=[False], sequences=["AAA"])
    metrics = pipeline._strict_monitor_metrics(batch, CandidateQualityConfig())
    for values in metrics["mic_prediction_components_by_species"].values():
        assert values["basic_scored_count"] == 0
        assert values["mean_log10_mic"] is None
        assert values["mean_uncertainty_log10_mic"] is None


def test_harvest_rejects_missing_or_unreliable_centres(tmp_path):
    with pytest.raises(ValueError, match="global or mixed"):
        FinalHarvestConfig(sampling_mode="unknown")
    path = tmp_path / "feedback.csv"
    pd.DataFrame([_harvest_feedback_row("ACDEFGHIKL", hc50=float("nan"))]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="No reliable"):
        pipeline._select_final_harvest_centres(
            path, cycle=25, count=256, quality_config=CandidateQualityConfig(),
            similarity_threshold=0.65,
        )


@pytest.mark.parametrize("mode", ["global", "mixed"])
@pytest.mark.parametrize("target,budget,expected", [(1, 4, 1), (3, 6, 2)])
def test_final_harvest_preserves_budget_constraints_and_origin(
    tmp_path, monkeypatch, mode, target, budget, expected,
):
    path = tmp_path / "feedback.csv"
    centre = "ACDEFGHIKL"
    pd.DataFrame([_harvest_feedback_row(centre)]).to_csv(path, index=False)
    calls = []

    def generate(decoder_path, **kwargs):
        calls.append(kwargs)
        sequences = (
            (centre, "KKKKKKKKKK", "MNPQRSTVWA", "VRYTWPQNMS")
            if len(calls) == 1 else ("GHLQSVATMK", "VRYTWPQNMS")
        )
        count = len(sequences)
        local = count // 2 if mode == "mixed" else 0
        origins = tuple(
            f"local:cycle=25:candidate=0" if index < local else f"global:row={index}"
            for index in range(count)
        )
        return VAEPopulationResult(
            sequences=sequences,
            latent_guidance={
                "decoded_count": count, "decoded_length_distribution": {"10": count},
                "local_proposal_count": local, "global_proposal_count": count - local,
            },
            latent_history=(), sampled_latents=np.zeros((count, 4)),
            latent_origin_ids=origins, preference_indices=np.zeros(count, dtype=np.int32),
        )

    def evaluate(sequences):
        return SimpleNamespace(
            sequences=sequences, objectives=np.zeros((len(sequences), 2)),
            records=tuple({"basic_feasible": sequence != "KKKKKKKKKK"} for sequence in sequences),
        )

    monkeypatch.setattr(pipeline, "_generate_vae_population_result", generate)
    summary = pipeline._collect_final_harvest(
        output_dir=tmp_path / mode,
        config=FinalHarvestConfig(target_candidates=target, max_proposals=budget, sampling_mode=mode),
        generation_config=CandidateGenerationConfig(proposal_batch_size=4, diversity_identity_threshold=0.65),
        guidance_config=TchebycheffConfig(), update_config=VAEUpdateConfig(),
        vae_config={"latent_dim": 4, "local_fraction": 0.5},
        encoder_path=Path("encoder.keras"), decoder_path=Path("decoder.keras"),
        encoder=object(), decoder=object(), property_predictor=object(),
        evaluator=SimpleNamespace(evaluate=evaluate), guidance_workers=(),
        history_sequences={centre}, recent_feedback_sequences=("MNPQRSTVWY",),
        quality_config=CandidateQualityConfig(), feedback_candidates_path=path, feedback_cycle=25,
    )
    assert summary["accepted_candidate_count"] == expected
    assert summary["target_reached"] is (expected == target)
    assert summary["raw_decoded_count"] == budget
    assert [call["population_size"] for call in calls] == ([4] if budget == 4 else [4, 2])
    assert summary["sampling"]["local_proposal_count"] == (budget // 2 if mode == "mixed" else 0)
    assert summary["rejection_counts"]["historical_exact_duplicate"] == 1
    assert summary["rejection_counts"]["basic_constraints"] == 1
    assert summary["rejection_counts"]["similarity"] >= 1
    for index, call in enumerate(calls):
        assert call["latent_center_sequences"] == ((centre,) if mode == "mixed" else ())
        assert call["local_fraction"] == 0.5
        assert call["seed"] == CandidateGenerationConfig().seed + 10_000_000 + index
    candidates = pd.read_csv(summary["candidate_csv"])
    assert len(candidates) == expected
    assert centre not in set(candidates["sequence"])
    assert candidates["sequence"].is_unique
    assert candidates["latent_origin_id"].notna().all()
    assert (tmp_path / mode / "final_harvest" / "sampling_centres.csv").is_file()


@pytest.fixture(params=["update_candidates.csv", "update_2000.cvs"])
def frozen_harvest_source(tmp_path, request):
    source = tmp_path / "source"
    intermediate = source / "intermediate"
    generation = source / "generation"
    intermediate.mkdir(parents=True)
    generation.mkdir()
    artifact = source / "weights.keras"
    artifact.write_bytes(b"frozen-test-artifact")
    objectives = {"mic_scale": 0.7, "hc50_scale": 0.3}
    predictor = {
        "robust_objectives": objectives,
        "mic_model_paths": ["${AMP_OUTPUT_ROOT}/weights.keras"],
        "hc50_model_paths": ["${AMP_OUTPUT_ROOT}/weights.keras"],
        **{f"{kind}_path": "${AMP_OUTPUT_ROOT}/weights.keras"
           for kind in ("mic_metadata", "hc50_metadata", "support")},
    }
    config = {
        "predictor": predictor, "rank_correction": {"enabled": False},
        "final_harvest": {"enabled": True, "target_candidates": 10000, "max_proposals": 30000},
        "vae": {"latent_dim": 4, "local_fraction": 0.5, "latent_center_count": 2},
        "generation": {"recent_feedback_cycles": 2}, "vae_update": {},
        "tchebycheff": {}, "candidate_selection": {}, "constraints": {},
    }
    (intermediate / "resolved_config.json").write_text(json.dumps(config), encoding="utf-8")
    best = {"cycle": 25, "encoder": str(artifact), "decoder": str(artifact)}
    summary = {"best_checkpoint": best, "stop_reason": "converged", "cycles": [{"cycle": 28}, {"cycle": 29}]}
    (generation / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    digest = pipeline._file_sha256(artifact)
    predictor_source = PROJECT_DIR / "predictors" / "property_model.py"
    signature = {
        "mic_model_sha256": [digest], "hc50_model_sha256": [digest],
        "adapter_source_sha256": pipeline._file_sha256(predictor_source),
        **{f"{kind}_sha256": digest for kind in ("mic_metadata", "hc50_metadata", "support")},
    }
    (intermediate / "objective_calibration.json").write_text(
        json.dumps({"objectives": objectives, "predictor_signature": signature}), encoding="utf-8",
    )
    for cycle, sequence in ((25, "ACDEFGHIKL"), (28, "MNPQRSTVWY"), (29, "VRYTWPQNMS")):
        path = intermediate / "cycles" / f"cycle_{cycle:03d}"
        path.mkdir(parents=True)
        pd.DataFrame([_harvest_feedback_row(sequence, source_cycle=cycle)]).to_csv(path / request.param, index=False)
    pd.DataFrame({"sequence": ["ACDEFGHIKL", "MNPQRSTVWY", "VRYTWPQNMS"]}).to_csv(
        generation / "all_candidates.csv", index=False,
    )
    return source


def test_harvest_source_freezes_paths_and_rejects_changed_predictors(frozen_harvest_source, monkeypatch):
    monkeypatch.setenv("AMP_OUTPUT_ROOT", "/wrong-experiment")
    config, summary, manifest = pipeline._load_final_harvest_source(frozen_harvest_source)
    assert config["predictor"]["mic_model_paths"] == [str(frozen_harvest_source / "weights.keras")]
    assert summary["best_checkpoint"]["cycle"] == 25
    assert "/cycle_025/" in manifest["feedback_candidates_csv"]
    assert config["predictor"]["robust_objectives"]["mic_scale"] == 0.7
    (frozen_harvest_source / "weights.keras").write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights differ"):
        pipeline._load_final_harvest_source(frozen_harvest_source)


@pytest.mark.parametrize("mode", ["global", "mixed"])
@pytest.mark.parametrize("overrides", [{}, {"target_count": 5000, "seed": 8419, "max_proposals": 40000}])
def test_harvest_only_reuses_best_cycle_and_recent_history_without_training(
    frozen_harvest_source, tmp_path, monkeypatch, mode, overrides,
):
    output = tmp_path / mode
    calls = []

    def build_predictor(base_dir, config, objectives):
        assert objectives.mic_scale == 0.7
        assert objectives.hc50_scale == 0.3
        return object()

    def collect(**kwargs):
        calls.append(kwargs)
        return {"accepted_candidate_count": kwargs["config"].target_candidates, "raw_decoded_count": 20000}

    def unexpected_training(*args, **kwargs):
        pytest.fail("Harvest-only mode must never train or enter the outer loop.")

    closed = []
    monkeypatch.setattr(pipeline, "configure_visible_gpus", lambda tf: ())
    monkeypatch.setattr(pipeline, "_build_property_predictor", build_predictor)
    monkeypatch.setattr(pipeline, "_load_vae_models", lambda *args, **kwargs: (object(), object()))
    monkeypatch.setattr(pipeline, "CandidateEvaluator", lambda **kwargs: SimpleNamespace(close=lambda: closed.append(True)))
    monkeypatch.setattr(pipeline, "_collect_final_harvest", collect)
    monkeypatch.setattr(pipeline, "run_pipeline", unexpected_training)
    monkeypatch.setattr(pipeline, "update_vae", unexpected_training)
    monkeypatch.setattr(pipeline, "VAEUpdateTrainer", unexpected_training)
    result = pipeline.run_final_harvest(frozen_harvest_source, output, sampling_mode=mode, **overrides)
    assert result["vae_updated"] is False
    assert closed == [True]
    assert len(calls) == 1
    assert calls[0]["feedback_cycle"] == 25
    assert calls[0]["config"].sampling_mode == mode
    assert calls[0]["config"].target_candidates == overrides.get("target_count", 10000)
    if overrides:
        assert calls[0]["config"].max_proposals == overrides["max_proposals"]
        assert calls[0]["generation_config"].seed == overrides["seed"]
    assert calls[0]["recent_feedback_sequences"] == ["MNPQRSTVWY", "VRYTWPQNMS"]
    assert calls[0]["history_sequences"] == {"ACDEFGHIKL", "MNPQRSTVWY", "VRYTWPQNMS"}
    assert json.loads((output / "run_summary.json").read_text())["accepted_candidate_count"] == overrides.get("target_count", 10000)
    saved_config = json.loads((output / "resolved_config.json").read_text())
    assert saved_config["run_mode"] == "final_harvest_only"
    assert saved_config["pipeline"]["update_vae"] is False
    assert saved_config["pipeline"]["output_dir"] == str(output)
    assert saved_config["pipeline"]["prediction_cache"] == str(output / "predictions.sqlite")
    assert saved_config["vae"]["encoder_path"] == str(frozen_harvest_source / "weights.keras")
    assert saved_config["vae"]["decoder_path"] == str(frozen_harvest_source / "weights.keras")
    with pytest.raises(FileExistsError, match="new harvest output"):
        pipeline.run_final_harvest(frozen_harvest_source, output, sampling_mode=mode)


def test_proposal_budget_ends_with_exact_partial_batch():
    config = CandidateGenerationConfig(
        proposal_batch_size=2048,
        target_selected=1000,
        max_proposals=20_000,
    )
    generated = 0
    sizes: list[int] = []
    while generated < config.max_proposals:
        size = _next_proposal_batch_size(generated, config)
        sizes.append(size)
        generated += size

    assert sizes == [2048] * 9 + [1568]
    assert generated == 20_000
    assert _next_proposal_batch_size(generated, config) == 0


def test_generation_requires_a_learned_length_checkpoint(tmp_path):
    decoder_path = tmp_path / "decoder.keras"
    metadata_path = tmp_path / "vae_metadata.json"

    with pytest.raises(FileNotFoundError, match="pretraining"):
        _validate_decoder_length_mode(decoder_path)

    metadata_path.write_text(
        json.dumps({"decoder_length_mode": "legacy_external_length"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="terminal lengths"):
        _validate_decoder_length_mode(decoder_path)

    metadata_path.write_text(
        json.dumps(
            {
                "decoder_length_mode": DECODER_LENGTH_MODE,
                "training_sequence_max_length_limit": 20,
            }
        ),
        encoding="utf-8",
    )
    _validate_decoder_length_mode(decoder_path)
    _validate_decoder_length_mode(
        decoder_path,
        expected_training_max_length_limit=20,
    )
    with pytest.raises(ValueError, match="feedback domain"):
        _validate_decoder_length_mode(
            decoder_path,
            expected_training_max_length_limit=19,
        )
    updated_decoder = tmp_path / "cycle_032" / "decoder.keras"
    _validate_decoder_length_mode(
        updated_decoder,
        metadata_path=metadata_path,
        expected_training_max_length_limit=20,
    )


def test_raw_length_summary_exposes_long_output_drift():
    metrics = _summarize_decoded_lengths(
        [0, 10, 20, 21, 40, 40],
        feedback_max_length=20,
        decoder_max_length=40,
    )

    assert metrics["decoded_length_median"] == 20.5
    assert metrics["above_feedback_max_count"] == 3
    assert metrics["above_feedback_max_fraction"] == 0.5
    assert metrics["at_decoder_limit_count"] == 2
    assert metrics["decoded_length_distribution"]["40"] == 2


def test_dbaasp_reference_keeps_only_unmodified_target_annotated_peptides(
    tmp_path,
):
    path = tmp_path / "dbaasp.json"
    records = [
        {
            "sequence": "ACDEFGHIKLM",
            "nterminal": None,
            "cterminal": None,
            "bonds": [],
            "targets": {"Escherichia coli": [1.0, 2.0, 1.5]},
        },
        {
            "sequence": "ACDEFGHIKLM",
            "nterminal": None,
            "cterminal": None,
            "bonds": [],
            "targets": {"Staphylococcus aureus": [2.0, 4.0, 3.0]},
        },
        {
            "sequence": "CDEFGHIKLMN",
            "nterminal": None,
            "cterminal": "AMD",
            "bonds": [],
            "targets": {"Escherichia coli": [1.0, 2.0, 1.5]},
        },
        {
            "sequence": "DEFGHIKLMNP",
            "nterminal": None,
            "cterminal": None,
            "bonds": [],
            "targets": {},
        },
    ]
    path.write_text(json.dumps(records), encoding="utf-8")

    sequences, report = _load_dbaasp_composition_reference(
        path,
        minimum_length=1,
        maximum_length=40,
    )

    assert sequences == ("ACDEFGHIKLM",)
    assert report["accepted_records"] == 2
    assert report["unique_sequences"] == 1
    assert report["duplicate_sequences"] == 1
    assert report["rejection_reasons"] == {
        "cterminal_modification": 1,
        "missing_target_activity": 1,
    }


def test_cycle_collects_at_least_the_configured_minimum_proposals():
    config = CandidateGenerationConfig(
        min_proposals_before_stop=4096,
        target_selected=1000,
    )

    assert _should_generate_more(2048, 1000, config) is True
    assert _should_generate_more(4096, 1000, config) is False
    assert _should_generate_more(4096, 999, config) is True
    assert _should_generate_more(config.max_proposals, 999, config) is False


def test_latent_centres_use_diverse_prefixes_from_all_preferences():
    sequences = tuple(f"SEQ{index}" for index in range(10))
    preferences = np.asarray([0, 0, 0, 1, 1, 2, 2, 3, 3, 4])
    selection = CandidateSelection(
        sequences=sequences,
        objectives=np.zeros((10, 2), dtype=np.float64),
        records=tuple({} for _ in sequences),
        preference_indices=preferences,
        scores=np.arange(10, dtype=np.float64),
        metrics={},
    )

    centres, origins = _choose_latent_centres(
        selection,
        cycle=3,
        count=7,
        preference_count=5,
    )

    assert centres == (
        "SEQ0",
        "SEQ1",
        "SEQ3",
        "SEQ4",
        "SEQ5",
        "SEQ7",
        "SEQ9",
    )
    assert origins == tuple(
        f"cycle=3:candidate={index}"
        for index in (0, 1, 3, 4, 5, 7, 9)
    )


def test_latent_centres_redistribute_missing_preference_capacity():
    sequences = ("A", "B", "C", "D")
    selection = CandidateSelection(
        sequences=sequences,
        objectives=np.zeros((4, 2), dtype=np.float64),
        records=tuple({} for _ in sequences),
        preference_indices=np.asarray([0, 0, 2, 2]),
        scores=np.arange(4, dtype=np.float64),
        metrics={},
    )

    centres, _ = _choose_latent_centres(
        selection,
        cycle=0,
        count=4,
        preference_count=5,
    )

    assert set(centres) == set(sequences)


@pytest.mark.parametrize("generated", [-1, 20_001])
def test_proposal_budget_rejects_invalid_generated_count(generated):
    with pytest.raises(ValueError, match="budget"):
        _next_proposal_batch_size(
            generated,
            CandidateGenerationConfig(),
        )


def test_monitor_score_is_lower_for_better_two_property_objectives():
    config = TchebycheffConfig(
        preference_vectors=(
            (0.20, 0.80),
            (0.35, 0.65),
            (0.50, 0.50),
            (0.65, 0.35),
            (0.80, 0.20),
        ),
        show_progress=False,
    )
    baseline = np.full((10, 2), 0.5, dtype=np.float64)
    improved = np.full((10, 2), 0.2, dtype=np.float64)
    feasible = np.ones(10, dtype=bool)

    improved_metrics = _monitor_tchebycheff_metrics(
        improved,
        feasible,
        config,
    )
    baseline_metrics = _monitor_tchebycheff_metrics(
        baseline,
        feasible,
        config,
    )

    assert (
        improved_metrics["monitor_tchebycheff_loss"]
        < baseline_metrics["monitor_tchebycheff_loss"]
    )


def test_monitor_ignores_infeasible_penalty_rows():
    config = TchebycheffConfig(show_progress=False)
    feasible_only = np.asarray([[0.2, 0.3], [0.4, 0.1]])
    with_penalty = np.vstack([feasible_only, [1000.0, 1000.0]])

    expected = _monitor_tchebycheff_metrics(
        feasible_only,
        np.ones(2, dtype=bool),
        config,
    )
    actual = _monitor_tchebycheff_metrics(
        with_penalty,
        np.asarray([True, True, False]),
        config,
    )

    assert actual["monitor_tchebycheff_loss"] == pytest.approx(
        expected["monitor_tchebycheff_loss"]
    )
    assert actual["monitor_mean_mic_objective"] == pytest.approx(0.3)
    assert actual["monitor_mean_hc50_objective"] == pytest.approx(0.2)


def test_monitor_averages_all_preferences_equally():
    config = TchebycheffConfig(show_progress=False)
    objectives = np.asarray([[0.2, 0.4]], dtype=np.float64)
    metrics = _monitor_tchebycheff_metrics(
        objectives,
        np.asarray([True]),
        config,
    )
    temperature = config.smooth_temperature
    expected_by_preference = []
    for preference in config.preference_vectors:
        scaled = np.asarray(preference) * objectives[0]
        expected_by_preference.append(
            temperature
            * np.log(np.sum(np.exp(scaled / temperature)))
        )

    assert metrics["monitor_tchebycheff_loss_by_preference"] == pytest.approx(
        expected_by_preference
    )
    assert metrics["monitor_tchebycheff_loss"] == pytest.approx(
        np.mean(expected_by_preference)
    )


def test_monitor_is_unchanged_by_sample_order():
    config = TchebycheffConfig(show_progress=False)
    objectives = np.asarray([[0.1, 0.4], [0.3, 0.2], [1000.0, 1000.0]])
    feasible = np.asarray([True, True, False])

    forward = _monitor_tchebycheff_metrics(objectives, feasible, config)
    reverse = _monitor_tchebycheff_metrics(
        objectives[::-1],
        feasible[::-1],
        config,
    )

    assert reverse["monitor_tchebycheff_loss"] == pytest.approx(
        forward["monitor_tchebycheff_loss"]
    )


def test_monitor_rejects_misaligned_or_empty_feasible_mask():
    config = TchebycheffConfig(show_progress=False)
    objectives = np.asarray([[0.1, 0.2], [0.2, 0.1]])

    with pytest.raises(ValueError, match="shape"):
        _monitor_tchebycheff_metrics(
            objectives,
            np.asarray([True]),
            config,
        )
    with pytest.raises(ValueError, match="no basic-feasible"):
        _monitor_tchebycheff_metrics(
            objectives,
            np.asarray([False, False]),
            config,
        )


def test_cycle_stops_as_soon_as_feedback_target_is_met():
    config = CandidateGenerationConfig(
        proposal_batch_size=256, min_proposals_before_stop=0, target_selected=1000,
    )
    assert _next_proposal_batch_size(0, config) == 256
    assert _should_generate_more(1024, 999, config)
    assert not _should_generate_more(1024, 1000, config)
    assert not _should_generate_more(config.max_proposals, 999, config)


@pytest.mark.parametrize(
    'feasible,batches,last,generated,expected',
    [
        (1999, 4, 0, 2048, False),
        (2100, 5, 0, 2560, True),
        (2500, 8, 5, 4096, False),
        (2900, 9, 5, 4608, True),
        (3000, 40, 39, 20000, True),
        (1999, 40, 0, 20000, False),
    ],
)
def test_feedback_selection_waits_for_feasible_pool_and_rerank_interval(
    feasible, batches, last, generated, expected,
):
    from stch_amp.generation.pipeline import _feedback_selection_due

    config = CandidateGenerationConfig(
        min_feasible_before_selection=2000,
        feedback_selection_interval_batches=4,
    )
    assert _feedback_selection_due(feasible, batches, last, generated, config) is expected


def test_external_scoring_backfills_duplicate_sequences_and_retains_invalid_rows(monkeypatch):
    from analysis import stch_eval as trial
    def query(context, sequences, *, kind, purpose):
        unique = sorted(set(sequences))
        values = pd.DataFrame({'sequence': unique})
        for column in (trial.SCORE_COLUMNS[:3] if kind == 'mic' else ('hc50_um',)):
            values[column] = 5. if kind == 'mic' else 120.
        return values
    monkeypatch.setattr(trial, '_external_query', query)
    rows = pd.DataFrame({'sample_id': ['a', 'b', 'c', 'd'], 'sequence': ['ACDE', 'ACDE', 'FGHI', 'R']})
    scored = trial._external_score_rows({}, rows, 'synthetic')
    assert scored['sample_id'].tolist() == rows['sample_id'].tolist()
    assert len(scored) == 4
    assert scored['scored'].tolist() == [True, True, True, False]
    assert scored.loc[0, 'mic_sa_um'] == scored.loc[1, 'mic_sa_um']


def test_harvest_source_rejects_changed_vae_independently_of_predictors(frozen_harvest_source):
    import hashlib
    weights = frozen_harvest_source / 'vae_only.keras'
    weights.write_bytes(b'frozen-vae')
    summary_path = frozen_harvest_source / 'generation/run_summary.json'
    summary = json.loads(summary_path.read_text())
    for kind in ('encoder', 'decoder'):
        summary['best_checkpoint'][kind] = str(weights)
        summary['best_checkpoint'][f'{kind}_sha256'] = hashlib.sha256(weights.read_bytes()).hexdigest()
    summary_path.write_text(json.dumps(summary))
    pipeline._load_final_harvest_source(frozen_harvest_source)
    weights.write_bytes(b'changed-vae')
    with pytest.raises(ValueError, match='VAE.*weights differ'):
        pipeline._load_final_harvest_source(frozen_harvest_source)


def test_evaluation_cli_rejects_training_stage(monkeypatch):
    import sys
    from analysis import stch_eval as trial
    monkeypatch.setattr(sys,'argv',['eval','--experiment-dir','.','--stage','train'])
    with pytest.raises(SystemExit) as error:
        trial.main()
    assert error.value.code == 2


def test_iteration_scoring_uses_unique_query_ids_and_keeps_all_pairing_rows(monkeypatch):
    from analysis import stch_eval as trial
    rows=pd.DataFrame({'arm':['raw','guided','raw','guided'],'sample_id':['a','a','b','b'],
        'sequence':['AAK','AAK','LLK','RRK']})
    def score(context,queries,purpose):
        assert queries.sample_id.is_unique
        assert len(queries)==4 and queries.sequence.tolist()==rows.sequence.tolist()
        return queries.assign(scored=True)
    monkeypatch.setattr(trial,'_external_score_rows',score)
    result=trial._score_cohorts({},rows)
    assert result.sample_id.tolist()==rows.sample_id.tolist()
    assert result.arm.tolist()==rows.arm.tolist()
    assert result.scored.all()


@pytest.mark.parametrize("local_only", [False, True])
def test_integrated_activity_excludes_cross_target_heldout_families(tmp_path, monkeypatch, local_only):
    from stch_amp import train as trial
    from stch_amp.generation import pipeline as generation

    properties = tmp_path / "training/properties"
    properties.mkdir(parents=True)
    pd.DataFrame({"Sequence": ["ACDEFG", "KKLLAA", "RRWWVV", "PPGGTT", "AARRLL"],
        "Split": ["train"] * 5, "Species": ["Staphylococcus aureus", "Staphylococcus aureus",
        "Escherichia coli", "Pseudomonas aeruginosa", "Escherichia coli"],
        "MIC_uM": [1., 5., 7., 8., 40.]}).to_csv(properties / "mic_split_manifest.csv", index=False)
    pd.DataFrame({"Sequence": ["ACDEFG", "NQMNQM"], "Split": ["test", "train"]}).to_csv(
        properties / "hc50_split_manifest.csv", index=False)
    feedback = tmp_path / "feedback.csv"
    feedback.write_text("sequence\nQQMMNN\n", encoding="utf-8")
    monkeypatch.setattr(trial, "_generation_source", lambda context: (
        {"candidate_selection": {}, "generation": {"diversity_identity_threshold": .8}},
        {"cycle": 2, "feedback_candidates_csv": str(feedback)}))
    monkeypatch.setattr(generation, "_select_final_harvest_centres", lambda *args, **kwargs:
        pd.DataFrame({"sequence": ["ACDEFG", "QQMMNN"], "latent_origin_id": ["a", "b"]}))
    reference = tmp_path / "reference"
    if local_only:
        rows = pd.read_csv(properties / "mic_split_manifest.csv")
        rows["MIC_uM"] = 40.
        rows.to_csv(properties / "mic_split_manifest.csv", index=False)
    trial._prepare_pipeline_references({"source_dir": tmp_path, "reference_dir": reference}, local_centers_only=local_only)
    centers = pd.read_csv(reference / "control_centers.csv")
    assert centers.sequence.tolist() == ["QQMMNN"]
    if local_only:
        assert not (reference / "activity_centers.csv").exists()
    else:
        active = pd.read_csv(reference / "activity_centers.csv")
        assert set(active.Sequence) == {"KKLLAA", "RRWWVV", "PPGGTT"}
        assert set(active.eligible_species) == {"SA", "EC", "PA"}
        assert "ACDEFG" not in active.Sequence.tolist()


def test_activity_generation_cli_uses_explicit_source_and_never_evaluates(tmp_path, monkeypatch):
    import sys
    from stch_amp import gen_iter
    from analysis import stch_eval

    calls = []
    monkeypatch.setattr(pipeline, "generate_activity_batch", lambda *args, **kwargs:
                        calls.append((args, kwargs)) or {"status": "ready", "vae_updates": 0})
    monkeypatch.setattr(stch_eval, "evaluate_full_batch", lambda *args, **kwargs: pytest.fail("Generation must not evaluate"))
    monkeypatch.setattr(sys, "argv", ["generate", "--activity-from", str(tmp_path / "experiment"),
        "--checkpoint-dir", str(tmp_path / "weights"), "--output-dir", str(tmp_path / "full"),
        "--activity-stage", "prepare", "--final-seed", "204297"])
    gen_iter.main()
    args, kwargs = calls[0]
    assert args == (tmp_path / "experiment", tmp_path / "full")
    assert kwargs["checkpoint_dir"] == tmp_path / "weights"
    assert kwargs["stage"] == "prepare" and kwargs["seed"] == 204297
    monkeypatch.setattr(sys, "argv", ["generate", "--checkpoint-dir", str(tmp_path / "weights")])
    with pytest.raises(SystemExit):
        gen_iter.main()
    monkeypatch.setattr(sys, "argv", ["generate", "--activity-from", str(tmp_path), "--activity-stage", "score"])
    with pytest.raises(SystemExit):
        gen_iter.main()
    assert len(calls) == 1


def test_activity_generation_seals_all_rows_without_deduplication_or_external_selection(tmp_path, monkeypatch):
    from stch_amp import gen_iter, train
    from stch_amp.config_io import file_digest, write_json
    from analysis import stch_eval

    experiment = tmp_path / "experiment"
    model_root = experiment / "training/measured_activity/models/activity"
    model = model_root / "checkpoints/epoch_006"
    model.mkdir(parents=True)
    for kind in ("encoder", "decoder"):
        (model / f"{kind}.keras").write_bytes(kind.encode())
    write_json(model_root / "completed.json", {"artifacts": {str(p): file_digest(p) for p in model.glob("*.keras")}})
    reference = experiment / "training/measured_activity/reference"
    reference.mkdir(parents=True)
    pd.DataFrame({"sequence": ["ACDEFG"]}).to_csv(reference / "control_centers.csv", index=False)
    source = {"constraints": {"max_length": 40},
              "vae": {"latent_dim": 64, "local_fraction": .5, "local_scale": .35, "temperature": .85}}
    write_json(experiment / "intermediate/reproducibility/input_configs/iterative_generation.json", source)
    write_json(experiment / "generation/best_checkpoint.json", {})

    class Encoder:
        def predict(self, values, **kwargs):
            return np.zeros((len(values), 64)), np.zeros((len(values), 64)), None

    monkeypatch.setattr(gen_iter, "_load_vae_models", lambda *args, **kwargs: (Encoder(), None))
    monkeypatch.setattr(train, "train_from_config", lambda *args, **kwargs: pytest.fail("Frozen generation must not train"))
    monkeypatch.setattr(stch_eval, "_external_query", lambda *args, **kwargs: pytest.fail("Generation must not query evaluators"))

    def decode(context, queue_path, *, decoder_path):
        with np.load(queue_path, allow_pickle=False) as queue:
            count = len(queue["sample_id"])
            sequences = ["AAAA"] + ["ACDEFG"] * (count - 1)
            return pd.DataFrame({"sample_id": queue["sample_id"], "seed": queue["seed"],
                "sequence": sequences, "scored_sequence": sequences, "row_seed": queue["row_seeds"],
                "latent_origin_id": queue["latent_origin_id"], "preference_index": queue["preference_index"]})

    monkeypatch.setattr(pipeline, "_decode_activity_queue", decode)
    output = tmp_path / "full"
    result = pipeline.generate_activity_batch(experiment, output, checkpoint_dir=model)
    rows = pd.read_csv(output / "cohorts.csv")
    assert result["n_generated"] == 10000 and result["vae_updates"] == 0
    assert len(rows) == 10000 and rows.sequence.nunique() == 1 and rows.sample_id.is_unique
    assert rows.sample_id.iloc[0] == "full:194297:1"
    assert rows.sample_id.iloc[-1] == "full:194297:10019"
    assert not (output / "predictions.csv").exists()
    signature = json.loads((output / "input_signature.json").read_text())
    assert "external_models" not in signature
    assert pipeline.generate_activity_batch(experiment, output, checkpoint_dir=model)["cohort_sha256"] == result["cohort_sha256"]
    (model / "decoder.keras").write_bytes(b"changed")
    with pytest.raises(ValueError, match="completed training record"):
        pipeline.generate_activity_batch(experiment, output, checkpoint_dir=model)


def test_measured_training_cli_calls_only_training(tmp_path, monkeypatch):
    import sys
    from stch_amp import train

    calls = []
    monkeypatch.setattr(train, "run_measured_activity", lambda *args, **kwargs:
                        calls.append((args, kwargs)) or {"status": "ready"})
    monkeypatch.setattr(pipeline, "generate_activity_batch", lambda *args, **kwargs: pytest.fail("Training must not generate"))
    monkeypatch.setattr(sys, "argv", ["train", "--measured-activity-from", str(tmp_path), "--stage", "prepare"])
    train.main()
    assert calls[0][0] == (tmp_path, "prepare")
    assert calls[0][1]["seed"] == 194297


@pytest.mark.parametrize("passed", [False, True])
@pytest.mark.parametrize("historical_comparison", [True, False])
def test_external_evaluation_preserves_full_cohort_and_promotes_only_after_gate(tmp_path, monkeypatch, passed, historical_comparison):
    from analysis import stch_eval as trial
    from stch_amp import train

    experiment = tmp_path / "experiment"
    output = experiment / "analysis/measured_activity/full_10000"
    output.mkdir(parents=True)
    best = experiment / "generation/best_checkpoint.json"
    trial._write_json(best, {"original": "iteration"})
    original_best = best.read_bytes()
    model = experiment / "training/measured_activity/models/activity/checkpoints/epoch_006"
    model.mkdir(parents=True)
    selected = {"epoch": 6}
    for kind in ("encoder", "decoder"):
        path = model / f"{kind}.keras"
        path.write_bytes(kind.encode())
        selected[kind] = str(path)
        selected[f"{kind}_sha256"] = trial._file_digest(path)
    trial._write_json(experiment / "training/measured_activity/after_fine_tuning.json", selected)
    trial._write_json(output / "input_signature.json", {"inputs": {
        selected[kind]: selected[f"{kind}_sha256"] for kind in ("encoder", "decoder")}})
    rows = pd.DataFrame({"sample_id": [f"row:{i}" for i in range(10000)], "sequence": "ACDEFG",
                         "scored_sequence": "ACDEFG", "arm": "activity", "charge_above_8": False})
    rows.to_csv(output / "cohorts.csv", index=False)
    trial._write_json(output / "generation.json", {"cohort_sha256": trial._file_digest(output / "cohorts.csv"),
                                                   "proposal_artifacts": {}})
    baseline_path = tmp_path / "baseline.csv"
    original_path = tmp_path / "outputs/experiment_05/analysis/figure_04_10000/scoring/experiment_05/predictions.csv"
    if historical_comparison:
        pd.DataFrame([{"method": method, "joint_pass_percent": 0.,
                      **{f"median_{c}": 15. for c in trial.SCORE_COLUMNS}} for method in ("OurMethod", "ThirdParty")]).to_csv(baseline_path, index=False)
        original_path.parent.mkdir(parents=True)
        pd.DataFrame({"method": ["OurMethod"] * 10000, "sequence": ["ACDEFG"] * 10000}).to_csv(original_path, index=False)
    io_code = tmp_path / "stch_amp/config_io.py"
    io_code.parent.mkdir()
    io_code.touch()
    monkeypatch.setattr(trial, "ROOT", tmp_path)
    monkeypatch.setattr(trial, "DEFAULT_BASELINE_SUMMARY", baseline_path)
    monkeypatch.setattr(trial, "load_config", lambda path: ({"external_evaluation": {
        "reference_caches": {}, "historical_comparison": historical_comparison}}, tmp_path))
    monkeypatch.setattr(trial, "_check_external", lambda context: {"fingerprint": "same"})
    monkeypatch.setattr(trial, "_external_assets", lambda *args, **kwargs: {"fingerprint": "same"})
    if historical_comparison:
        for kind in ("mic", "hc50"):
            (output / f"external_{kind}_cache.csv").write_text("sequence\n")
    else:
        monkeypatch.setattr(trial, "_copy_verified_file", lambda *args: pytest.fail("Standalone scoring must not copy historical caches"))
    calls = []

    def score(context, cohort):
        calls.append(cohort.copy())
        assert len(cohort) == 10000 and cohort.sequence.nunique() == 1
        return cohort.assign(mic_sa_um=5., mic_ec_um=5., mic_pa_um=5.,
                             hc50_um=120. if passed else 99., scored=True)

    monkeypatch.setattr(trial, "_score_cohorts", score)
    monkeypatch.setattr(pipeline, "generate_activity_batch", lambda *args, **kwargs: pytest.fail("Analysis must not generate"))
    monkeypatch.setattr(train, "train_from_config", lambda *args, **kwargs: pytest.fail("Analysis must not train"))
    result = trial.evaluate_full_batch(experiment, output)
    expected_passed = passed if historical_comparison else None
    expected_promoted = historical_comparison and passed
    assert result["passed"] is expected_passed and result["promoted"] is expected_promoted
    assert result["n_scored"] == 10000 and len(calls) == 1
    assert best.read_bytes() == original_best
    assert (experiment / "generation/measured_activity_checkpoint.json").exists() is expected_promoted
    assert trial._read_json(experiment / "analysis/measured_activity/acceptance.json")["passed"] is expected_passed
    if not historical_comparison:
        assert len(pd.read_csv(output / "comparison_summary.csv")) == 1
        signature = trial._read_json(output / "evaluation_signature.json")
        assert str(baseline_path) not in signature["inputs"]
        assert str(original_path) not in signature["inputs"]
        assert result["gates"] == {}
    predictions = pd.read_csv(output / "predictions.csv")
    pd.testing.assert_frame_equal(predictions[rows.columns], rows)
    incomplete = rows.iloc[:-1]
    incomplete.to_csv(output / "cohorts.csv", index=False)
    trial._write_json(output / "generation.json", {"cohort_sha256": trial._file_digest(output / "cohorts.csv"),
                                                   "proposal_artifacts": {}})
    with pytest.raises(ValueError, match="Incomplete"):
        trial.evaluate_full_batch(experiment, output)
    assert len(calls) == 1


@pytest.mark.parametrize("missing_model", [False, True])
def test_standalone_external_check_needs_models_but_no_historical_outputs(tmp_path, monkeypatch, missing_model):
    from analysis import stch_eval as trial

    preparation = {
        "historical_comparison": False,
        "esampmic_model_dir": "external/esampmic/model_max_40",
        "prott5_weights_path": "external/esampmic/prott5/pytorch_model.bin",
        "prott5_tokenizer_path": "external/esampmic/prott5/spiece.model",
        "hemopi2_model_path": "external/hemopi2/upstream/Model/HemoPI2_reg.sav",
    }
    files = [preparation[key] for key in ("prott5_tokenizer_path", "hemopi2_model_path")]
    if not missing_model:
        files.append(preparation["prott5_weights_path"])
    files += [f"external/esampmic/model_max_40/{name}" for name in
              ("T5_Three_CNN_40.h5", "T5_Three_Bi_40.h5", "T5_Three_MB_40.h5")]
    files += [f"external/esampmic/data/{strain}_X_test_40.csv" for strain in ("SA", "EC", "PA")]
    files += ["analysis/compare/results/mic_hc50/analysis/esampmic.py",
              "analysis/compare/results/mic_hc50/analysis/hemopi2.py",
              "external/hemopi2/upstream/hemopi2_regression.py",
              "external/hemopi2/upstream/Model/composition_calculate_hemopi2_2.py",
              "conda/bin/conda", "conda/envs/mic_hc50/bin/python"]
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    monkeypatch.setattr(trial, "ROOT", tmp_path)
    monkeypatch.setenv("CONDA_EXE", str(tmp_path / "conda/bin/conda"))
    context = {"config": {"external_evaluation": preparation}, "base": tmp_path,
               "root": tmp_path / "new_evaluation"}
    if missing_model:
        with pytest.raises(FileNotFoundError):
            trial._check_external(context)
    else:
        assets = trial._check_external(context)
        assert len(assets["assets"]) == 13
        assert len(assets["fingerprint"]) == 64
    assert not context["root"].exists()
    assert not (tmp_path / "outputs").exists()


@pytest.fixture
def external_prediction_run(tmp_path, monkeypatch):
    from analysis import stch_eval as trial

    experiment = tmp_path / "outputs/experiment_01"
    config = tmp_path / "activity.json"
    config.write_text(json.dumps({"external_evaluation": {"historical_comparison": False}}), encoding="utf-8")
    io_code = tmp_path / "stch_amp/config_io.py"
    io_code.parent.mkdir()
    io_code.write_text("# fixture\n", encoding="utf-8")
    for number in (2, 10):
        source = experiment / f"intermediate/cycles/cycle_{number:03d}/candidates_10000.csv"
        source.parent.mkdir(parents=True)
        pd.DataFrame({"sequence": ["ACDEFG", "MNPQRST"] * 5000,
                      "hc50_um": 1.0}).to_csv(source, index=False)
    harvest = experiment / "generation/final_harvest"
    harvest.mkdir(parents=True)
    pd.DataFrame({"sample_id": [f"harvest:{i}" for i in range(10000)],
                  "sequence": ["MNPQRST", "ACDEFG"] * 5000,
                  "hc50_um": 1.0}).to_csv(harvest / "final_harvest_candidates.csv", index=False)
    (harvest / "final_harvest_summary.json").write_text(
        json.dumps({"completed": True, "accepted_candidate_count": 10000}), encoding="utf-8")
    monkeypatch.setattr(trial, "ROOT", tmp_path)
    monkeypatch.setattr(trial, "ACTIVITY_CONFIG", config)
    monkeypatch.setattr(trial, "_check_external", lambda context: {"fingerprint": "models"})
    monkeypatch.setattr(trial, "_external_assets", lambda context: {"fingerprint": "models"})
    calls = []

    def query(context, sequences, *, kind, purpose):
        calls.append((kind, purpose, len(sequences)))
        columns = trial.SCORE_COLUMNS[:3] if kind == "mic" else trial.SCORE_COLUMNS[3:]
        return pd.DataFrame({"sequence": sorted(set(sequences))}).assign(**{c: 120.0 for c in columns})

    monkeypatch.setattr(trial, "_external_query", query)
    return trial, experiment, calls


def test_selected_external_cycles_preserve_rows_sort_numerically_and_resume(external_prediction_run):
    trial, experiment, calls = external_prediction_run
    root = experiment / "analysis/mic_hc50"
    checked = trial.evaluate_experiment(experiment, "cycle", "check")
    assert checked["n_rows"] == 20000
    assert not root.exists()
    result = trial.evaluate_experiment(experiment, "cycle")
    assert [Path(p).name for p in result["outputs"]] == ["mic_hc50_cycle_2.csv", "mic_hc50_cycle_10.csv"]
    assert result["n_scored"] == 20000
    predictions = pd.read_csv(result["outputs"][0])
    assert predictions.sequence.tolist() == ["ACDEFG", "MNPQRST"] * 5000
    assert predictions.sample_id.is_unique
    assert predictions.row_number.tolist() == list(range(1, 10001))
    assert predictions.cycle.eq(2).all()
    assert predictions.hc50_um.eq(120.0).all()  # The internal hc50_um=1 must not leak into results.
    assert len(calls) == 4
    calls.clear()
    reused = trial.evaluate_experiment(experiment, "cycle_002")
    assert reused["outputs"] == result["outputs"][:1]
    assert not calls
    trial.evaluate_experiment(experiment, "cycle_2", "report")
    source = experiment / "intermediate/cycles/cycle_002/candidates_10000.csv"
    data = pd.read_csv(source)
    data.loc[0, "sequence"] = "ACDEFA"
    data.to_csv(source, index=False)
    with pytest.raises(ValueError, match="input changed"):
        trial.evaluate_experiment(experiment, "cycle_2")
    assert not calls


@pytest.mark.parametrize("selector", ["cycle2", "cycle_-1", "cycle_", "unknown"])
def test_selected_external_cycles_reject_invalid_selectors(external_prediction_run, selector):
    trial, experiment, calls = external_prediction_run
    with pytest.raises(ValueError, match="--cycle"):
        trial.evaluate_experiment(experiment, selector)
    assert not calls


@pytest.mark.parametrize("failure", ["missing", "short", "invalid", "duplicate_id", "missing_column"])
def test_selected_external_cycles_validate_inputs_before_scoring(external_prediction_run, failure):
    trial, experiment, calls = external_prediction_run
    source = experiment / "intermediate/cycles/cycle_002/candidates_10000.csv"
    if failure == "missing":
        with pytest.raises(FileNotFoundError, match="Cycle 3"):
            trial.evaluate_experiment(experiment, "cycle_3")
    else:
        rows = pd.read_csv(source)
        if failure == "short":
            rows = rows.iloc[:-1]
        elif failure == "invalid":
            rows.loc[0, "sequence"] = "ACXEFG"
        elif failure == "duplicate_id":
            rows["sample_id"] = "duplicate"
        else:
            rows = rows.drop(columns="sequence")
        rows.to_csv(source, index=False)
        with pytest.raises(ValueError):
            trial.evaluate_experiment(experiment, "cycle")
    assert not calls
    assert not (experiment / "analysis/mic_hc50").exists()


def test_selected_external_final_reads_sealed_post_fine_tuning_cohort(external_prediction_run):
    trial, experiment, calls = external_prediction_run
    root = experiment / "analysis/measured_activity/full_10000"
    root.mkdir(parents=True)
    cohort = pd.DataFrame({"sample_id": [f"final:{i}" for i in range(10000)],
                           "sequence": "ACDEFG", "scored_sequence": "ACDEFG"})
    cohort.to_csv(root / "cohorts.csv", index=False)
    checkpoint = experiment / "training/measured_activity/models/activity/checkpoints/epoch_006/decoder.keras"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"frozen checkpoint")
    trial._write_json(root / "generation.json", {"cohort_sha256": trial._file_digest(root / "cohorts.csv"),
                                                "proposal_artifacts": {}})
    trial._write_json(root / "input_signature.json", {"inputs": {str(checkpoint): trial._file_digest(checkpoint)}})
    result = trial.evaluate_experiment(experiment, "final")
    destination = experiment / "analysis/mic_hc50/mic_hc50_final.csv"
    assert result["outputs"] == [str(destination)]
    predictions = pd.read_csv(destination)
    assert predictions.sample_id.tolist() == cohort.sample_id.tolist()
    assert "cycle" not in predictions
    assert "scored_sequence" not in predictions
    assert len(calls) == 2
    checkpoint.write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="checkpoint changed"):
        trial.evaluate_experiment(experiment, "final")


@pytest.mark.parametrize("legacy_compact", [False, True])
def test_external_final_reads_nine_columns_and_preserves_stable_row_ids(external_prediction_run, legacy_compact):
    trial, experiment, calls = external_prediction_run
    root = experiment / ("analysis/measured_activity/full_10000" if legacy_compact else "analysis/final_10000")
    root.mkdir(parents=True)
    csv = root / ("cohorts.csv" if legacy_compact else "final_10000.csv")
    fasta = csv.with_suffix(".fasta")
    pd.DataFrame({"sequence": ["ACDEFG", "MNPQRST"]*5000, "length": [6,7]*5000,
        "mic_ec_um": 2., "mic_pa_um": 2., "mic_sa_um": 2., "hc50_um": 200.,
        "F1": -.5, "F2": 0., "mean_stch_score": -.1}).to_csv(csv, index=False)
    fasta.write_text("".join(f">final_{i+1}\n{s}\n" for i, s in enumerate(["ACDEFG", "MNPQRST"]*5000)))
    model = experiment / "actual_best/decoder.keras"
    model.parent.mkdir()
    model.write_bytes(b"actual best model")
    signature = root / "input_signature.json"
    trial._write_json(signature, {"inputs": {str(model): trial._file_digest(model)}})
    trial._write_json(root / "generation.json", {
        "cohort_sha256": trial._file_digest(csv), "fasta_sha256": trial._file_digest(fasta),
        "input_sha256": trial._file_digest(signature),
        "model_paths": {"decoder": str(model)}, "model_sha256": {"decoder": trial._file_digest(model)},
    })
    result = trial.evaluate_experiment(experiment, "final")
    predicted = pd.read_csv(result["outputs"][0])
    assert predicted.sample_id.tolist() == [f"final:row:{i}" for i in range(1,10001)]
    assert predicted.sequence.tolist() == ["ACDEFG", "MNPQRST"]*5000
    assert "F1" not in predicted
    calls.clear()
    trial.evaluate_experiment(experiment, "final")
    assert not calls
    fasta.write_text("changed")
    with pytest.raises(ValueError, match="FASTA changed"):
        trial.evaluate_experiment(experiment, "final")


def test_selected_external_harvest_preserves_legacy_results_and_resumes(external_prediction_run):
    trial, experiment, calls = external_prediction_run
    root = experiment / "analysis/mic_hc50"
    root.mkdir(parents=True)
    legacy_protocol = root / "prediction_protocol.json"
    legacy_final = root / "mic_hc50_final.csv"
    legacy_protocol.write_text('{"protocol": "older script fingerprint"}', encoding="utf-8")
    legacy_final.write_text("existing final predictions\n", encoding="utf-8")
    prior = {path: path.read_bytes() for path in (legacy_protocol, legacy_final)}
    checked = trial.evaluate_experiment(experiment, "harvest", "check")
    assert checked["n_rows"] == 10000 and not calls
    assert not (root / ".harvest_cache").exists()
    result = trial.evaluate_experiment(experiment, "harvest")
    destination = root / "mic_hc50_harvest.csv"
    assert result["outputs"] == [str(destination)]
    predictions = pd.read_csv(destination)
    assert predictions.sequence.tolist() == ["MNPQRST", "ACDEFG"] * 5000
    assert predictions.sample_id.tolist() == [f"harvest:row:{i}" for i in range(1, 10001)]
    assert predictions.source_sample_id.tolist() == [f"harvest:{i}" for i in range(10000)]
    assert predictions.row_number.tolist() == list(range(1, 10001))
    assert list(predictions.columns) == ["sample_id", "row_number", "source_sample_id", "sequence", *trial.SCORE_COLUMNS]
    assert predictions.hc50_um.eq(120.0).all()
    assert calls == [("mic", "harvest", 10000), ("hc50", "harvest", 10000)]
    assert (root / ".harvest_cache/prediction_protocol.json").is_file()
    record = json.loads(destination.with_suffix(".json").read_text())
    summary = experiment / "generation/final_harvest/final_harvest_summary.json"
    assert record["signature"]["inputs"][str(summary)] == trial._file_digest(summary)
    calls.clear()
    assert trial.evaluate_experiment(experiment, "harvest")["outputs"] == [str(destination)]
    trial.evaluate_experiment(experiment, "harvest", "report")
    assert not calls
    assert all(path.read_bytes() == content for path, content in prior.items())


@pytest.mark.parametrize("failure", ["missing", "short", "invalid"])
def test_selected_external_harvest_validates_input_before_scoring(external_prediction_run, failure):
    trial, experiment, calls = external_prediction_run
    source = experiment / "generation/final_harvest/final_harvest_candidates.csv"
    if failure == "missing":
        source.rename(source.with_suffix(".retained.csv"))
        with pytest.raises(FileNotFoundError, match="Prediction input not found"):
            trial.evaluate_experiment(experiment, "harvest")
    else:
        rows = pd.read_csv(source)
        if failure == "short":
            rows = rows.iloc[:-1]
        elif failure == "invalid":
            rows.loc[0, "sequence"] = "ACXEFG"
        rows.to_csv(source, index=False)
        with pytest.raises(ValueError):
            trial.evaluate_experiment(experiment, "harvest")
    assert not calls
    assert not (experiment / "analysis/mic_hc50").exists()


def test_selected_external_harvest_preserves_reused_source_ids(external_prediction_run):
    trial, experiment, calls = external_prediction_run
    source = experiment / "generation/final_harvest/final_harvest_candidates.csv"
    original = pd.read_csv(source)
    original["sample_id"] = "001"
    original.to_csv(source, index=False)
    result = trial.evaluate_experiment(experiment, "harvest")
    predictions = pd.read_csv(result["outputs"][0], dtype={"source_sample_id": str})
    assert len(predictions) == 10000 and predictions.sample_id.is_unique
    assert predictions.source_sample_id.eq("001").all()
    assert predictions.sequence.tolist() == original.sequence.tolist()
    assert len(calls) == 2
    calls.clear()
    trial.evaluate_experiment(experiment, "harvest", "report")
    assert not calls


@pytest.mark.parametrize("change", ["input", "summary", "model", "code", "result"])
def test_selected_external_harvest_rejects_changed_fingerprints(external_prediction_run, monkeypatch, change):
    trial, experiment, calls = external_prediction_run
    result = trial.evaluate_experiment(experiment, "harvest")
    calls.clear()
    source = experiment / "generation/final_harvest/final_harvest_candidates.csv"
    if change == "input":
        rows = pd.read_csv(source)
        rows.loc[0, "sequence"] = "ACDEFA"
        rows.to_csv(source, index=False)
    elif change == "summary":
        source.with_name("final_harvest_summary.json").write_text('{"completed": false}', encoding="utf-8")
    elif change == "model":
        monkeypatch.setattr(trial, "_check_external", lambda context: {"fingerprint": "new models"})
    elif change == "code":
        (trial.ROOT / "stch_amp/config_io.py").write_text("# changed\n", encoding="utf-8")
    else:
        destination = Path(result["outputs"][0])
        destination.write_text(destination.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        trial.evaluate_experiment(experiment, "harvest")
    assert not calls


def test_selected_external_harvest_switches_experiment_and_output(external_prediction_run):
    trial, experiment, calls = external_prediction_run
    other = experiment.parent / "experiment_22"
    source = other / "generation/final_harvest/final_harvest_candidates.csv"
    source.parent.mkdir(parents=True)
    pd.DataFrame({"sequence": "WKR", "sample_id": [f"other:{i}" for i in range(10000)]}).to_csv(source, index=False)
    output = other / "custom_scores"
    result = trial.evaluate_experiment(other, "harvest", output_dir=output)
    assert result["outputs"] == [str(output / "mic_hc50_harvest.csv")]
    assert pd.read_csv(result["outputs"][0]).sequence.eq("WKR").all()
    assert (output / ".harvest_cache/prediction_protocol.json").is_file()
    assert not (experiment / "analysis/mic_hc50").exists()


@pytest.mark.parametrize("change", ["model", "code", "result"])
def test_selected_external_predictions_refuse_changed_fingerprints(external_prediction_run, monkeypatch, change):
    trial, experiment, calls = external_prediction_run
    result = trial.evaluate_experiment(experiment, "cycle_2")
    calls.clear()
    if change == "model":
        monkeypatch.setattr(trial, "_check_external", lambda context: {"fingerprint": "new models"})
    elif change == "code":
        (trial.ROOT / "stch_amp/config_io.py").write_text("# changed\n", encoding="utf-8")
    else:
        destination = Path(result["outputs"][0])
        destination.write_text(destination.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        trial.evaluate_experiment(experiment, "cycle_2")
    assert not calls


@pytest.mark.parametrize("selector", ["cycle", "cycle_5", "harvest", "final"])
def test_selected_external_cli_resolves_experiment_and_selector(external_prediction_run, monkeypatch, selector):
    import sys

    trial, experiment, _ = external_prediction_run
    calls = []
    monkeypatch.setattr(trial, "evaluate_experiment", lambda *args, **kwargs:
                        calls.append((args, kwargs)) or {"status": "complete"})
    monkeypatch.setattr(sys, "argv", ["stch_eval", "--experiment", "experiment_01", "--cycle", selector])
    trial.main()
    assert calls[0][0] == (experiment, selector, "all")


@pytest.mark.parametrize("failure", ["zero", "nan", "reordered"])
def test_selected_external_predictions_reject_incomplete_or_misaligned_scores(external_prediction_run, monkeypatch, failure):
    trial, experiment, _ = external_prediction_run

    def score(context, rows, purpose):
        predictions = rows.assign(**{c: 120.0 for c in trial.SCORE_COLUMNS})
        if failure == "reordered":
            return predictions.iloc[::-1]
        predictions.loc[0, "hc50_um"] = 0.0 if failure == "zero" else np.nan
        return predictions

    monkeypatch.setattr(trial, "_external_score_rows", score)
    with pytest.raises(ValueError):
        trial.evaluate_experiment(experiment, "cycle_2")
    assert not (experiment / "analysis/mic_hc50/mic_hc50_cycle_2.csv").exists()


def test_selected_external_pending_run_reuses_retained_batches(tmp_path, monkeypatch):
    from analysis import stch_eval as trial

    context = {"root": tmp_path, "base": tmp_path, "config": {"external_evaluation": {
        "query_batch_size": 1, "esampmic_model_dir": "models/mic",
        "prott5_weights_path": "models/prott5/weights.bin"}}}
    calls = []

    def external(arguments):
        output = Path(arguments[arguments.index("--output") + 1])
        calls.append(output.name)
        if "embed" in arguments:
            output.write_bytes(b"retained embedding fixture")
            return
        source = Path(arguments[arguments.index("--input") + 1])
        frame = pd.read_csv(source).assign(mic_sa_um=1.0, mic_ec_um=2.0, mic_pa_um=3.0)
        frame.to_csv(output, index=False)

    monkeypatch.setattr(trial, "_external_command", external)
    sequences = ["ACDE", "FGHI", "KLMN", "PQRS", "TVWY", "ACDE"]
    result = trial._external_query(context, sequences, kind="mic", purpose="cycle_0")
    assert len(result) == 5
    assert calls == ["embeddings.npy", "mic.csv", "embeddings.npy", "mic.csv"]
    calls.clear()
    # A crash before the cache's final rename leaves retained subprocess outputs.
    (tmp_path / "external_mic_cache.csv").rename(tmp_path / "retained_cache.csv")
    replayed = trial._external_query(context, sequences, kind="mic", purpose="cycle_0")
    pd.testing.assert_frame_equal(replayed, result)
    assert not calls
    trial._external_query(context, sequences, kind="mic", purpose="cycle_0")
    assert not calls
