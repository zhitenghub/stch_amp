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


def test_species_feedback_pilot_continues_until_quota_or_proposal_cap():
    path = PROJECT_DIR / "configs/iterative_generation_species_feedback_pilot.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    generation = CandidateGenerationConfig(**config["generation"])
    assert generation.target_selected == 2000
    assert generation.historical_feedback_count == 1000
    assert generation.max_proposals == 50000
    assert config["vae_update"]["generated_feedback_only"] is True
    assert config["vae_update"]["fixed_feedback_count"] == 2000
    assert generation.high_performance_feedback_count == 500
    assert generation.min_feasible_before_selection == 10000
    assert _should_generate_more(12288, 0, generation)
    assert _should_generate_more(12288, 1000, generation)
    assert not _should_generate_more(12288, 2000, generation)
    assert not _should_generate_more(generation.max_proposals, 0, generation)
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
        "data/property_predictor/qmap/dbaasp.json"
    )
    assert config["vae"]["local_fraction"] == pytest.approx(0.5)
    assert update_config.feedback_cluster_cap_fraction == pytest.approx(0.3)
    assert config["final_harvest"] == {
        "sampling_mode": "mixed",
        "enabled": True,
        "target_candidates": 10000,
        "max_proposals": 30000,
        "only_on_converged": True,
        "automatic_global_selection": False,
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


@pytest.fixture
def frozen_harvest_source(tmp_path):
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
        pd.DataFrame([_harvest_feedback_row(sequence, source_cycle=cycle)]).to_csv(path / "update_candidates.csv", index=False)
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
def test_harvest_only_reuses_best_cycle_and_recent_history_without_training(
    frozen_harvest_source, tmp_path, monkeypatch, mode,
):
    output = tmp_path / mode
    calls = []

    def build_predictor(base_dir, config, objectives, **kwargs):
        assert objectives.mic_scale == 0.7
        assert objectives.hc50_scale == 0.3
        assert kwargs["include_audit"] is False
        return object(), None

    def collect(**kwargs):
        calls.append(kwargs)
        return {"accepted_candidate_count": 10000, "raw_decoded_count": 20000}

    def unexpected_training(*args, **kwargs):
        pytest.fail("Harvest-only mode must never train or enter the outer loop.")

    closed = []
    monkeypatch.setattr(pipeline, "configure_visible_gpus", lambda tf: ())
    monkeypatch.setattr(pipeline, "_build_property_predictors", build_predictor)
    monkeypatch.setattr(pipeline, "_load_vae_models", lambda *args, **kwargs: (object(), object()))
    monkeypatch.setattr(pipeline, "CandidateEvaluator", lambda **kwargs: SimpleNamespace(close=lambda: closed.append(True)))
    monkeypatch.setattr(pipeline, "_collect_final_harvest", collect)
    monkeypatch.setattr(pipeline, "run_pipeline", unexpected_training)
    monkeypatch.setattr(pipeline, "update_vae", unexpected_training)
    monkeypatch.setattr(pipeline, "VAEUpdateTrainer", unexpected_training)
    result = pipeline.run_final_harvest(frozen_harvest_source, output, sampling_mode=mode)
    assert result["vae_updated"] is False
    assert closed == [True]
    assert len(calls) == 1
    assert calls[0]["feedback_cycle"] == 25
    assert calls[0]["config"].sampling_mode == mode
    assert calls[0]["config"].target_candidates == 10000
    assert calls[0]["recent_feedback_sequences"] == ["MNPQRSTVWY", "VRYTWPQNMS"]
    assert calls[0]["history_sequences"] == {"ACDEFGHIKL", "MNPQRSTVWY", "VRYTWPQNMS"}
    assert json.loads((output / "run_summary.json").read_text())["accepted_candidate_count"] == 10000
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
