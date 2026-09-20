from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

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
        "enabled": True,
        "target_candidates": 5000,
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
