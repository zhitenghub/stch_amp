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
    assert generation.high_performance_feedback_count == 1000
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


def test_whole_batch_monitor_keeps_infeasible_rows_in_the_denominator():
    objectives = np.asarray([[0.4, 0.5], [0.4, 0.5], [0.4, 0.5]])
    metrics = _monitor_tchebycheff_metrics(
        objectives, [True, False, False], TchebycheffConfig(),
        monitor_mode="whole_batch",
    )
    assert metrics["monitor_sample_count"] == 3
    assert metrics["monitor_scored_sample_count"] == 1
    assert metrics["monitor_tchebycheff_loss"] > 2.0 / 3.0
    all_invalid = _monitor_tchebycheff_metrics(
        objectives, [False, False, False], TchebycheffConfig(),
        monitor_mode="whole_batch",
    )
    assert all_invalid["monitor_tchebycheff_loss"] == 1.0
    assert all_invalid["monitor_mean_mic_objective"] is None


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
@pytest.mark.parametrize("overrides", [{}, {"target_count": 5000, "seed": 8419, "max_proposals": 40000}])
def test_harvest_only_reuses_best_cycle_and_recent_history_without_training(
    frozen_harvest_source, tmp_path, monkeypatch, mode, overrides,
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
        return {"accepted_candidate_count": kwargs["config"].target_candidates, "raw_decoded_count": 20000}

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


def test_external_gate_requires_every_paired_sample_and_retains_duplicates():
    from analysis.stch_activity_objective_pilot import _paired_gate
    config = json.loads((PROJECT_DIR / 'configs/measured_activity.json').read_text())
    config['experiment']['bootstrap_iterations'] = 100
    rows = pd.DataFrame({
        'sample_id': [f'{seed}:{row}' for seed in range(3) for row in range(4)],
        'seed': np.repeat(np.arange(3), 4),
        'sequence': [f'SEQ{i}' for i in range(12)],
        'scored': True,
        'mic_sa_um': 30., 'mic_ec_um': 8., 'mic_pa_um': 25., 'hc50_um': 120.,
    })
    treatment = rows.copy()
    treatment['mic_sa_um'] = 20.
    treatment['mic_pa_um'] = 15.
    assert _paired_gate({'config': config}, rows, treatment, count=4)['passed']
    assert not _paired_gate({'config': config}, rows, treatment.iloc[:-1], count=4)['passed']
    duplicated = treatment.copy()
    duplicated.loc[1, 'sample_id'] = duplicated.loc[0, 'sample_id']
    assert not _paired_gate({'config': config}, rows, duplicated, count=4)['passed']
    unscored = treatment.copy()
    unscored.loc[0, 'scored'] = False
    assert not _paired_gate({'config': config}, rows, unscored, count=4)['passed']


def test_external_scoring_backfills_duplicate_sequences_and_retains_invalid_rows(monkeypatch):
    from analysis import stch_activity_objective_pilot as trial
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


def test_iteration_audit_rejects_training_stage(monkeypatch):
    import sys
    from analysis import stch_activity_objective_pilot as trial
    monkeypatch.setattr(sys,'argv',['trial','--trial','iteration_audit','--stage','feedback'])
    with pytest.raises(SystemExit) as error:
        trial.main()
    assert error.value.code == 2


def test_iteration_scoring_uses_unique_query_ids_and_keeps_all_pairing_rows(monkeypatch):
    from analysis import stch_activity_objective_pilot as trial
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


def test_measured_generator_cli_uses_current_data_branch_and_cannot_expand(tmp_path,monkeypatch,capsys):
    import sys
    from analysis import stch_activity_objective_pilot as trial
    calls=[]
    def execute(output,stage,**kwargs):
        calls.append(kwargs);return {'status':'complete','full_10000_run':False}
    monkeypatch.setattr(trial,'_measured_activity_trial',execute)
    monkeypatch.setattr(sys,'argv',['trial','--trial','measured_activity_generator','--stage','all','--output-dir',str(tmp_path)])
    trial.main()
    assert calls==[{'gentle_activity':False}]
    monkeypatch.setattr(sys,'argv',['trial','--trial','measured_activity_generator','--stage','full_10000'])
    with pytest.raises(SystemExit): trial.main()


def test_all_species_gate_requires_ec_gain_instead_of_only_protection():
    from analysis import stch_activity_objective_pilot as trial
    n=1536
    control=pd.DataFrame({'sample_id':[f's{i}' for i in range(n)],'seed':np.repeat([3201,3202,3203],512),
        'sequence':[f'seq{i}' for i in range(n)],'scored':True,'mic_sa_um':20.,'mic_ec_um':8.,'mic_pa_um':20.,'hc50_um':120.})
    treatment=control.copy();treatment['mic_sa_um']=15.;treatment['mic_pa_um']=15.
    context={'config':{'acceptance':{'ec_median_ratio_max':1.05,'hc50_median_ratio_min':.95,'sa_pa_median_ratio_max':.9},'experiment':{'bootstrap_iterations':20}}}
    assert trial._paired_gate(context,control,treatment,count=512)['passed']
    assert not trial._paired_gate(context,control,treatment,count=512,all_species_improvement=True)['passed']
    treatment['mic_ec_um']=6.
    gate=trial._paired_gate(context,control,treatment,count=512,all_species_improvement=True)
    assert gate['passed'] and gate['paired_mean_log10_bootstrap']['mic_ec_um']['upper_below_zero']


def test_hc50_target_gate_accepts_goal_without_relative_reward_and_keeps_joint_guard():
    from analysis import stch_activity_objective_pilot as trial
    n=1536
    c=pd.DataFrame({'sample_id':[f's{i}' for i in range(n)],'seed':np.repeat([3201,3202,3203],512),
        'sequence':[f'seq{i}' for i in range(n)],'scored':True,'mic_sa_um':8.,'mic_ec_um':8.,'mic_pa_um':8.,'hc50_um':150.})
    t=c.copy();t[['mic_sa_um','mic_ec_um','mic_pa_um']]=6.;t['hc50_um']=101.
    ctx={'config':{'acceptance':{'ec_median_ratio_max':1.05,'hc50_median_ratio_min':.95,'sa_pa_median_ratio_max':.9},'experiment':{'bootstrap_iterations':20}}}
    assert not trial._paired_gate(ctx,c,t,count=512,all_species_improvement=True)['passed']
    assert trial._paired_gate(ctx,c,t,count=512,all_species_improvement=True,hc50_median_min_um=100.)['passed']
    t.loc[:300,'hc50_um']=99.
    # Median still meets the goal, but many individual outputs lose joint success.
    assert t.hc50_um.median()==101.
    assert not trial._paired_gate(ctx,c,t,count=512,all_species_improvement=True,hc50_median_min_um=100.)['passed']


def test_tradeoff_cli_selects_explicit_goal_mode_and_rejects_expansion(tmp_path,monkeypatch):
    import sys
    from analysis import stch_activity_objective_pilot as trial
    calls=[]
    monkeypatch.setattr(trial,'_measured_activity_trial',lambda output,stage,**kwargs:calls.append(kwargs) or {'status':'complete'})
    monkeypatch.setattr(sys,'argv',['trial','--trial','measured_activity_tradeoff','--stage','prepare','--output-dir',str(tmp_path)])
    trial.main();assert calls==[{'gentle_activity':True}]
    monkeypatch.setattr(sys,'argv',['trial','--trial','measured_activity_tradeoff','--stage','full_10000'])
    with pytest.raises(SystemExit):trial.main()


def test_frozen_full_batch_cli_keeps_hashes_in_file_and_rejects_training(tmp_path, monkeypatch, capsys):
    import sys
    from analysis import stch_activity_objective_pilot as trial

    calls = []

    def evaluate(output, stage, *, seed):
        calls.append((output, stage, seed))
        return {"status": "complete", "n_scored": 10000, "vae_updates": 0,
                "generation": {"proposal_artifacts": {"outputs.csv": "hash"}}}

    monkeypatch.setattr(trial, "_activity_charge_full_batch", evaluate)
    monkeypatch.setattr(sys, "argv", ["trial", "--trial", "activity_charge_full_batch",
        "--stage", "all", "--output-dir", str(tmp_path), "--final-seed", "194297"])
    trial.main()
    assert calls == [(tmp_path, "all", 194297)]
    result = json.loads(capsys.readouterr().out)
    assert result["n_scored"] == 10000 and result["vae_updates"] == 0
    assert "generation" not in result and "proposal_artifacts" not in result
    monkeypatch.setattr(sys, "argv", ["trial", "--trial", "activity_charge_full_batch", "--stage", "train"])
    with pytest.raises(SystemExit):
        trial.main()
    assert len(calls) == 1


def test_integrated_activity_excludes_cross_target_heldout_families(tmp_path, monkeypatch):
    from analysis import stch_activity_objective_pilot as trial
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
    trial._prepare_pipeline_references({"source_dir": tmp_path, "reference_dir": reference})
    active = pd.read_csv(reference / "activity_centers.csv")
    centers = pd.read_csv(reference / "control_centers.csv")
    assert set(active.Sequence) == {"KKLLAA", "RRWWVV", "PPGGTT"}
    assert set(active.eligible_species) == {"SA", "EC", "PA"}
    assert centers.sequence.tolist() == ["QQMMNN"]
    assert "ACDEFG" not in active.Sequence.tolist()


@pytest.mark.parametrize("passed", [False, True])
def test_integrated_activity_scores_this_runs_weights_and_promotes_only_after_gate(tmp_path, monkeypatch, passed):
    from analysis import stch_activity_objective_pilot as trial

    experiment = tmp_path / "experiment_90"
    root = experiment / "training/measured_activity"
    reference = root / "reference"
    reference.mkdir(parents=True)
    model_root = root / "models/activity"
    model = model_root / "checkpoints/epoch_006"
    model.mkdir(parents=True)
    original = experiment / "iteration_weights"
    original.mkdir()
    for directory in (original, model):
        for kind in ("encoder", "decoder"):
            (directory / f"{kind}.keras").write_bytes(directory.name.encode())
    feedback = experiment / "feedback.csv"
    feedback.write_text("sequence\nKKLLAA\n", encoding="utf-8")
    best = {"cycle": 2, "encoder": str(original / "encoder.keras"), "decoder": str(original / "decoder.keras"),
            "feedback_candidates_csv": str(feedback)}
    best_path = experiment / "generation/best_checkpoint.json"
    trial._write_json(best_path, best)
    original_best = best_path.read_bytes()
    for name in ("pretrain_vae.json", "iterative_generation.json"):
        trial._write_json(experiment / "intermediate/reproducibility/input_configs" / name, {})
    for name in ("mic_split_manifest.csv", "hc50_split_manifest.csv"):
        path = experiment / "training/properties" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Sequence,Split\nKKLLAA,train\n", encoding="utf-8")
    data = root / "fixed_data.csv"
    data.write_text("sequence,Split\nKKLLAA,train\n", encoding="utf-8")
    training_config = root / "configs/activity.json"
    trial._write_json(training_config, {})
    trial._write_json(root / "prepare.json", {"data": str(data), "data_sha256": trial._file_digest(data),
        "configs": {"activity": str(training_config)}, "config_hashes": {"activity": trial._file_digest(training_config)},
        "resampling_hashes": {}})
    trial._write_json(model_root / "completed.json", {"artifacts": {str(p): trial._file_digest(p) for p in model.glob("*.keras")}})
    assets = tmp_path / "external_assets.json"
    trial._write_json(assets, {"fingerprint": "same"})
    config = {"external_evaluation": {"reference_assets": str(assets), "reference_caches": {}}}
    monkeypatch.setattr(trial, "load_config", lambda path: (config, tmp_path))
    monkeypatch.setattr(trial, "_external_assets", lambda *args, **kwargs: {"fingerprint": "same"})
    monkeypatch.setattr(trial, "_generation_source", lambda context: (
        {"vae": {"latent_dim": 64, "local_fraction": .5, "local_scale": .35}}, best))
    conda = tmp_path / "bin/conda"
    conda.parent.mkdir()
    conda.touch()
    python = tmp_path / "envs/mic_hc50/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setenv("CONDA_EXE", str(conda))
    monkeypatch.setattr(trial, "_external_command", lambda *args, **kwargs: pytest.fail("Completed model must not retrain"))
    calls = []

    def score(output, stage, *, seed, context):
        calls.append(context)
        assert context["source_dir"] == experiment
        assert context["model_dir"] == model
        assert context["reference_dir"] == reference
        return {"status": "complete", "n_scored": 10000, "passed": passed, "vae_updates": 0}

    monkeypatch.setattr(trial, "_activity_charge_full_batch", score)
    result = trial._measured_activity_pipeline(experiment, "report", seed=194297)
    assert result["promoted"] is passed and len(calls) == 1
    assert best_path.read_bytes() == original_best
    promoted = experiment / "generation/measured_activity_checkpoint.json"
    assert promoted.exists() is passed
    acceptance = trial._read_json(experiment / "analysis/measured_activity/acceptance.json")
    assert acceptance["passed"] is passed and acceptance["candidate_checkpoint"]["encoder"] == str(model / "encoder.keras")


@pytest.fixture
def factorial_fixture(tmp_path, monkeypatch):
    from analysis import stch_activity_objective_pilot as trial

    experiment = tmp_path / "experiment_90"
    reference = experiment / "training/measured_activity"
    centers = reference / "reference"
    centers.mkdir(parents=True)
    records = []
    for i, sequence in enumerate(["AAKK", "CCRR", "DDLL", "EEWW", "FFGG", "HHII"]):
        records.append({"sequence": sequence, "Split": "train", "pool": "measured_active",
                        "eligible_species": ["SA", "EC", "PA"][i % 3], "SimilarityGroup": i})
    for i, sequence in enumerate(["KKLL", "MMNN", "PPQQ"]):
        records.append({"sequence": sequence, "Split": "train", "pool": "ordinary_amp",
                        "eligible_species": "", "SimilarityGroup": 10 + i})
    records.append({"sequence": "RRSS", "Split": "validation", "pool": "measured_active",
                    "eligible_species": "SA", "SimilarityGroup": 99})
    data = reference / "fixed_data.csv"
    pd.DataFrame(records).to_csv(data, index=False)
    plan = reference / "activity_resampling.csv"
    pd.DataFrame({"sequence": ["AAKK"] * 2000 + ["KKLL"] * 2000}).to_csv(plan, index=False)
    pd.DataFrame({"sequence": ["AAKK"]}).to_csv(centers / "control_centers.csv", index=False)
    pd.DataFrame({"Sequence": ["RRSS"], "is_heldout": [True]}).to_csv(centers / "measured_references.csv", index=False)
    initial = experiment / "initial"
    initial.mkdir()
    for name in ("encoder.keras", "decoder.keras"):
        (initial / name).write_bytes(b"original")
    best = {"encoder": str(initial / "encoder.keras"), "decoder": str(initial / "decoder.keras")}
    trial._write_json(experiment / "generation/best_checkpoint.json", best)
    source = {"vae": {"latent_dim": 64, "local_fraction": .5, "local_scale": .35}, "constraints": {"max_length": 40}}
    trial._write_json(experiment / "intermediate/reproducibility/input_configs/iterative_generation.json", source)
    baseline = reference / "models/activity"
    cfg = {"data": {"pretrain_csv": str(data), "fixed_split_path": str(data), "training_resampling_path": str(plan)},
           "model": {"beta": .05}, "training": {"epochs": 6, "seed": 7733, "learning_rate": 3e-5,
           "initial_encoder_path": best["encoder"], "initial_decoder_path": best["decoder"], "output_dir": str(baseline)}}
    cfg_path = reference / "configs/activity.json"
    trial._write_json(cfg_path, cfg)
    trial._write_json(baseline / "completed.json", {"artifacts": {}})
    trial._write_json(baseline / "vae_metadata.json", {"config_sha256": trial._file_digest(cfg_path)})
    trial._write_json(reference / "prepare.json", {"data_sha256": trial._file_digest(data),
        "config_hashes": {"activity": trial._file_digest(cfg_path)}, "resampling_hashes": {str(plan): trial._file_digest(plan)}})
    monkeypatch.setattr(trial, "_external_assets", lambda context: {"fingerprint": "same"})
    result = trial._activity_sampling_factorial(experiment, tmp_path / "trial", "prepare")
    return {"trial": trial, "experiment": experiment, "cfg": cfg, "records": records, "result": result, "output": tmp_path / "trial"}


def test_factorial_prepare_uses_only_active_training_and_preserves_all_other_settings(factorial_fixture):
    trial = factorial_fixture["trial"]
    experiment = factorial_fixture["experiment"]
    cfg = factorial_fixture["cfg"]
    records = factorial_fixture["records"]
    result = factorial_fixture["result"]
    actual = pd.read_csv(result["plan"])
    assert len(actual) == 4000
    assert set(actual.sequence) <= {row["sequence"] for row in records if row["pool"] == "measured_active" and row["Split"] == "train"}
    assert "RRSS" not in set(actual.sequence)
    updated = trial._read_json(Path(result["config"]))
    updated["data"]["training_resampling_path"] = cfg["data"]["training_resampling_path"]
    updated["training"]["output_dir"] = cfg["training"]["output_dir"]
    assert updated == cfg
    assert result["baseline_reused"] and result["new_training_jobs"] == 1
    assert sum(result["species_draw_quotas"].values()) == 4000
    assert trial._activity_sampling_factorial(experiment, factorial_fixture["output"], "prepare")["plan_sha256"] == result["plan_sha256"]


def test_factorial_cli_dispatches_without_changing_main_route(tmp_path, monkeypatch):
    import sys
    from analysis import stch_activity_objective_pilot as trial

    calls = []
    monkeypatch.setattr(trial, "_activity_sampling_factorial", lambda *args: calls.append(args) or {"status": "ready"})
    monkeypatch.setattr(trial, "_measured_activity_pipeline", lambda *args, **kwargs: pytest.fail("Factorial must not run the main route"))
    monkeypatch.setattr(sys, "argv", ["trial", "--trial", "activity_sampling_factorial", "--stage", "prepare",
        "--experiment-dir", str(tmp_path / "experiment_90"), "--output-dir", str(tmp_path / "trial")])
    trial.main()
    assert calls == [(tmp_path / "experiment_90", tmp_path / "trial", "prepare")]


def test_factorial_complete_generation_retains_all_rows_and_rejects_changed_queue(factorial_fixture, monkeypatch):
    from stch_amp import gen_iter

    trial = factorial_fixture["trial"]
    output = factorial_fixture["output"]
    experiment = factorial_fixture["experiment"]
    model_root = output / "models/high100"
    model = model_root / "checkpoints/epoch_006"
    model.mkdir(parents=True)
    for kind in ("encoder", "decoder"):
        (model / f"{kind}.keras").write_bytes(b"fixture weights")
    trial._write_json(model_root / "completed.json", {"artifacts": {str(p): trial._file_digest(p) for p in model.glob("*.keras")}})

    class Encoder:
        def predict(self, tokens, **kwargs):
            return np.zeros((len(tokens), 64)), np.zeros((len(tokens), 64)), np.zeros((len(tokens), 64))

    monkeypatch.setattr(gen_iter, "_load_vae_models", lambda *args, **kwargs: (Encoder(), None))

    def decode(context, queue_path, **kwargs):
        with np.load(queue_path, allow_pickle=False) as q:
            arrays = {name: q[name] for name in q.files}
        alphabet = "ACDEFGHIKLMNPQRSTVWY"
        sequences = ["ACDEFG" + alphabet[int(abs(value) * 100) % 20] for value in arrays["latents"][:, 0]]
        return pd.DataFrame({"sample_id": arrays["sample_id"], "seed": arrays["seed"], "sequence": sequences,
            "scored_sequence": sequences, "row_seed": arrays["row_seeds"]})

    monkeypatch.setattr(trial, "_decode_queue", decode)
    trial._activity_sampling_factorial(experiment, output, "generate")
    cohorts = pd.read_csv(output / "cohorts.csv")
    assert len(cohorts) == 6144
    assert cohorts.groupby(["arm", "seed"]).size().eq(512).all()
    assert cohorts.groupby("arm").sampling_scope.apply(lambda x: int(x.eq("global").sum())).to_dict() == {
        "high50_mixed": 768, "high50_global": 1536, "high100_mixed": 768, "high100_global": 1536}
    queue = output / "generation/high100_global/seed_5301_queue.npz"
    with np.load(queue, allow_pickle=False) as q:
        arrays = {name: q[name] for name in q.files}
    arrays["latents"][0, 0] += 1
    np.savez_compressed(queue, **arrays)
    with pytest.raises(ValueError, match="latent queue changed"):
        trial._activity_sampling_factorial(experiment, output, "score")


def test_custom_frozen_checkpoint_cli_uses_explicit_weights_and_source(tmp_path, monkeypatch):
    import sys
    from analysis import stch_activity_objective_pilot as trial

    calls = []
    def evaluate(output, stage, *, seed, context):
        calls.append((output, stage, seed, context))
        return {"status": "ready", "vae_updates": 0}
    monkeypatch.setattr(trial, "_activity_charge_full_batch", evaluate)
    monkeypatch.setattr(sys, "argv", ["trial", "--trial", "activity_charge_full_batch", "--stage", "prepare",
        "--experiment-dir", str(tmp_path / "experiment_90"), "--checkpoint-dir", str(tmp_path / "high100"),
        "--output-dir", str(tmp_path / "full"), "--final-seed", "204297"])
    trial.main()
    output, stage, seed, context = calls[0]
    assert output == tmp_path / "full" and stage == "prepare" and seed == 204297
    assert context["model_dir"] == tmp_path / "high100"
    assert context["source_dir"] == tmp_path / "experiment_90"
    assert context["reference_dir"] == tmp_path / "experiment_90/training/measured_activity/reference"
    monkeypatch.setattr(sys, "argv", ["trial", "--trial", "activity_charge_full_batch", "--checkpoint-dir", str(tmp_path / "high100")])
    with pytest.raises(SystemExit):
        trial.main()
    assert len(calls) == 1


def test_checkpoint_audit_preserves_duplicates_and_rejects_changed_pairing(tmp_path):
    from analysis import stch_activity_objective_pilot as trial

    arms = ("cycle32_current", "cycle28_rejected", "cycle35_rejected")
    seeds = (6401, 6402, 6403)
    for arm in arms:
        for seed in seeds:
            folder = tmp_path / "generation" / arm
            folder.mkdir(parents=True, exist_ok=True)
            ids = np.asarray([f"checkpoint:{seed}:{i}" for i in range(512)])
            data = pd.DataFrame({"sample_id": ids, "seed": seed, "sequence": "ACDEFG",
                                 "scored_sequence": "ACDEFG", "arm": arm})
            csv = folder / f"seed_{seed}.csv"
            queue = folder / f"seed_{seed}_queue.npz"
            data.to_csv(csv, index=False)
            np.savez_compressed(queue, sample_id=ids, row_seeds=np.arange(512), latents=np.zeros((512, 64)),
                                center_ids=np.zeros(256), local_noise=np.zeros((256, 64)))
            trial._write_json(folder / f"seed_{seed}_record.json", {"csv": trial._file_digest(csv), "queue": trial._file_digest(queue)})
    result = trial._checkpoint_audit_cohorts(tmp_path, arms, seeds)
    assert len(result) == 4608 and result.sequence.nunique() == 1
    queue = tmp_path / "generation/cycle35_rejected/seed_6401_queue.npz"
    with np.load(queue, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    arrays["row_seeds"][0] = 999
    np.savez_compressed(queue, **arrays)
    record = queue.parent / "seed_6401_record.json"
    trial._write_json(record, {"csv": trial._file_digest(queue.parent / "seed_6401.csv"), "queue": trial._file_digest(queue)})
    with pytest.raises(ValueError, match="pairing differs"):
        trial._checkpoint_audit_cohorts(tmp_path, arms, seeds)


def test_checkpoint_audit_cli_prohibits_training_and_dispatches_separate_output(tmp_path, monkeypatch):
    import sys
    from analysis import stch_activity_objective_pilot as trial

    calls = []
    monkeypatch.setattr(trial, "_checkpoint_acceptance_audit", lambda *args: calls.append(args) or {"status": "ready", "training_run": False})
    monkeypatch.setattr(sys, "argv", ["trial", "--trial", "checkpoint_acceptance_audit", "--stage", "prepare",
        "--experiment-dir", str(tmp_path / "experiment_90"), "--output-dir", str(tmp_path / "audit")])
    trial.main()
    assert calls == [(tmp_path / "experiment_90", tmp_path / "audit", "prepare")]
    monkeypatch.setattr(sys, "argv", ["trial", "--trial", "checkpoint_acceptance_audit", "--stage", "train"])
    with pytest.raises(SystemExit):
        trial.main()
    assert len(calls) == 1


def test_length_penalty_pilot_cli_is_separate_from_main_pipeline(tmp_path, monkeypatch):
    import sys
    from analysis import stch_activity_objective_pilot as trial

    calls = []
    monkeypatch.setattr(trial, "_feedback_length_penalty_pilot", lambda *args: calls.append(args) or {"status": "ready"})
    monkeypatch.setattr(trial, "_measured_activity_pipeline", lambda *args, **kwargs: pytest.fail("Ablation must not modify the main route"))
    monkeypatch.setattr(sys, "argv", ["trial", "--trial", "feedback_length_penalty", "--stage", "prepare",
        "--experiment-dir", str(tmp_path / "experiment_90"), "--output-dir", str(tmp_path / "pilot")])
    trial.main()
    assert calls == [(tmp_path / "experiment_90", tmp_path / "pilot", "prepare")]


def test_property_ablation_cli_changes_only_feedback_property_variant(tmp_path, monkeypatch):
    import sys
    from analysis import stch_activity_objective_pilot as trial
    calls = []
    def run(experiment, output, stage, **kwargs):
        calls.append((experiment, output, stage, kwargs))
        return {"status": "ready"}
    monkeypatch.setattr(trial, "_feedback_length_penalty_pilot", run)
    monkeypatch.setattr(sys, "argv", ["trial", "--trial", "feedback_property_ablation", "--stage", "prepare",
        "--experiment-dir", str(tmp_path / "experiment_90"), "--output-dir", str(tmp_path / "ablation")])
    trial.main()
    assert calls == [(tmp_path / "experiment_90", tmp_path / "ablation", "prepare", {"property_ablation": True})]
