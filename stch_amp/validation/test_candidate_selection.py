from __future__ import annotations

import numpy as np
import pytest

from stch_amp.generation.candidate_selection import (
    CandidateArchive,
    CandidateGenerationConfig,
    CandidatePool,
    merge_feedback_pools,
    _identity_filtered_shortlist,
    _species_resolved_high_performance_mask,
    fit_composition_cluster_reference,
    select_candidates,
    select_feedback_candidates,
)
from stch_amp.generation.candidate_quality import CandidateQualityConfig
from stch_amp.sequence.sequence_constraints import ConstraintConfig
from stch_amp.vae.tchebycheff import TchebycheffConfig


PREFERENCES = (
    (0.20, 0.80),
    (0.35, 0.65),
    (0.50, 0.50),
    (0.65, 0.35),
    (0.80, 0.20),
)


def test_feedback_solver_enforces_whole_set_bounds_and_exact_preferences():
    rng = np.random.default_rng(15)
    sequences = []
    preferences = []
    values = []
    for preference in range(5):
        for template, loss in (("RRKKWWACDEFGHILMNPQS", 0.1),
                               ("ACDEFGHIKLMNPQRSTVYAA", 0.8)):
            for _ in range(4):
                sequences.append("".join(rng.permutation(list(template))))
                preferences.append(preference)
                values.append([loss, loss])
    pool = CandidatePool()
    pool.add(sequences, np.asarray(values), [_quality_record(s) for s in sequences],
             preferences, _tchebycheff())
    config = CandidateGenerationConfig(
        target_selected=10, feedback_composition_limits=True,
        diversity_identity_threshold=0.65,
    )
    selected = select_feedback_candidates(
        pool, quality_config=CandidateQualityConfig(), generation_config=config,
        preference_count=5, rank_by_stch=True,
    )
    assert selected.metrics["target_reached"]
    assert selected.metrics["selected_by_preference"] == [2] * 5
    assert selected.metrics["feedback_rkw_fraction"] <= 0.3 + 1e-10
    assert selected.metrics["feedback_trp_fraction"] <= 0.05 + 1e-10
    assert selected.metrics["feedback_median_charge_density"] <= 0.22
    # The solver can balance high- and low-W candidates, unlike a prefix cap.
    assert any("W" in sequence for sequence in selected.sequences)


def test_feedback_solver_does_not_backfill_missing_preference():
    sequences = ("ACDEFGHIKLMNPQRSTVY", "YVTSRQPNMLKIHGFEDCA")
    pool = CandidatePool()
    pool.add(sequences, np.ones((2, 2)), [_quality_record(s) for s in sequences],
             [0, 0], _tchebycheff())
    selected = select_feedback_candidates(
        pool, quality_config=CandidateQualityConfig(), preference_count=2,
        generation_config=CandidateGenerationConfig(
            target_selected=2, feedback_composition_limits=True,
        ), rank_by_stch=True,
    )
    assert not selected.sequences
    assert not selected.metrics["target_reached"]


def test_feedback_solver_reserves_high_performance_candidates():
    rng = np.random.default_rng(43)
    template = "ACDEFGHIKLMNPQRSTVWY"
    sequences: list[str] = []
    records: list[dict[str, object]] = []
    objectives: list[list[float]] = []
    preferences: list[int] = []
    for preference in range(5):
        for index in range(4):
            sequence = "".join(rng.permutation(list(template)))
            record = _quality_record(sequence)
            high_performance = index < 2
            if not high_performance:
                record["robust_broad_log10_mic"] = 2.0
                record["robust_log10_hc50"] = 1.0
            sequences.append(sequence)
            records.append(record)
            objectives.append(
                [0.8, 0.8] if high_performance else [0.01, 0.01]
            )
            preferences.append(preference)
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray(objectives),
        records,
        np.asarray(preferences),
        _tchebycheff(),
    )

    selected = select_feedback_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=10,
            high_performance_feedback_count=4,
            feedback_composition_limits=True,
            diversity_identity_threshold=1.0,
        ),
        preference_count=5,
        rank_by_stch=True,
    )

    assert selected.metrics["target_reached"]
    assert selected.metrics["high_performance_target"] == 4
    assert selected.metrics["high_performance_selected_count"] >= 4
    assert sum(
        record["feedback_selection_role"] == "high_performance"
        for record in selected.records
    ) >= 4


def test_feedback_solver_waits_for_high_performance_candidates():
    rng = np.random.default_rng(47)
    template = "ACDEFGHIKLMNPQRSTVWY"
    sequences: list[str] = []
    records: list[dict[str, object]] = []
    objectives: list[list[float]] = []
    preferences: list[int] = []
    for preference in range(5):
        for _ in range(2):
            sequence = "".join(rng.permutation(list(template)))
            record = _quality_record(sequence)
            if len(sequences) >= 3:
                record["robust_broad_log10_mic"] = 2.0
                record["robust_log10_hc50"] = 1.0
            sequences.append(sequence)
            records.append(record)
            objectives.append([0.1, 0.1])
            preferences.append(preference)
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray(objectives),
        records,
        np.asarray(preferences),
        _tchebycheff(),
    )

    selected = select_feedback_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=10,
            high_performance_feedback_count=4,
            feedback_composition_limits=True,
            diversity_identity_threshold=1.0,
        ),
        preference_count=5,
        rank_by_stch=True,
    )

    assert not selected.sequences
    assert not selected.metrics["target_reached"]
    assert (
        selected.metrics["solver_status"]
        == "insufficient_high_performance_candidates"
    )


def test_composition_hard_limits_include_boundaries_and_histidine_definition():
    from stch_amp.sequence.sequence_constraints import evaluate_sequence
    config = ConstraintConfig(max_rkw_fraction=0.5, max_trp_fraction=0.15,
                              max_charge_density=0.4)
    result = evaluate_sequence("RRKKWWACDEFGHILMNPQS", config)
    assert result.feasible
    assert result.metrics["charge_density"] == pytest.approx(0.1)
    assert result.metrics["net_charge"] == pytest.approx(2.1)
    result = evaluate_sequence("RRKKWWWWACDEFGHILMNP", config)
    assert "trp_fraction_above_maximum" in result.reasons


@pytest.mark.parametrize("threshold", [0.0, 0.7, 0.75, 0.8, 1.0])
def test_compiled_distance_and_tree_match_exact_reference(threshold):
    from itertools import product
    from stch_amp.generation.candidate_selection import _DiversityIndex, _edit_distance

    def reference(left, right):
        previous = list(range(len(right) + 1))
        for row, residue in enumerate(left, 1):
            current = [row]
            for column, other in enumerate(right, 1):
                current.append(min(current[-1] + 1, previous[column] + 1,
                                   previous[column - 1] + (residue != other)))
            previous = current
        return previous[-1]

    sequences = ["".join(pair) for size in range(5) for pair in product("AK", repeat=size)]
    for left in sequences:
        for right in sequences:
            assert _edit_distance(left, right) == reference(left, right)
    index = _DiversityIndex(threshold)
    accepted = []
    for sequence in [*sequences, *reversed(sequences)]:
        expected = all(
            1.0 - reference(sequence, other) / max(len(sequence), len(other), 1) < threshold
            for other in accepted
        )
        assert index.accepts(sequence) == expected
        if expected:
            index.add(sequence)
            accepted.append(sequence)


def _tchebycheff() -> TchebycheffConfig:
    return TchebycheffConfig(
        preference_vectors=PREFERENCES,
        show_progress=False,
    )


def _quality_record(sequence: str) -> dict[str, object]:
    return {
        "sequence": sequence,
        "basic_feasible": True,
        "constraint_violation": 0.0,
        "robust_broad_log10_mic": 1.0,
        "robust_log10_hc50": 2.1,
        "broad_log10_mic_uncertainty": 0.1,
        "mic_ood_penalty": 0.0,
        "hc50_ood_penalty": 0.0,
    }


def _species_feedback_pool(
    high_performance_count: int = 5, *, high_trp: bool = False,
) -> CandidatePool:
    rng = np.random.default_rng(312)
    sequences, records, preferences = [], [], []
    for preference in range(5):
        for tier in range(4):
            high_performance = tier == 0 and preference < high_performance_count
            template = "ACDEFGHIKLMNPQRSTVYAA"
            if high_trp and high_performance:
                template = "WWCDEFGHIKLMNPQRSTVYA"
            sequence = "".join(rng.permutation(list(template)))
            record = _quality_record(sequence)
            for species in (
                "Staphylococcus aureus", "Escherichia coli",
                "Pseudomonas aeruginosa",
            ):
                record["robust_log10_MIC_" + species] = (
                    0.9 if high_performance else 1.3 + 0.1 * tier
                )
            if not high_performance:
                record["robust_log10_MIC_Pseudomonas aeruginosa"] = 1.3 + 0.1 * tier
            sequences.append(sequence)
            records.append(record)
            preferences.append(preference)
    pool = CandidatePool()
    pool.add(sequences, np.full((20, 2), 0.5), records,
             preferences, _tchebycheff())
    return pool


@pytest.mark.parametrize("mic,hc50,expected", [
    ([1.0, 1.0, 1.0], 2.0, True),
    ([0.9, 0.9, 0.9], 2.1, True),
    ([1.0, np.log10(17.8), np.log10(17.8)], 2.0, False),
    ([np.log10(17.8), 1.0, np.log10(17.8)], 2.0, False),
    ([np.log10(17.8), np.log10(17.8), 1.0], 2.0, False),
    ([1.0, np.log10(17.8001), 1.1], 2.0, False),
    ([1.0, 1.1, np.log10(17.8001)], 2.0, False),
    ([0.9, 0.9, 0.9], 1.99, False),
    ([1.01, 1.01, 1.01], 2.1, False),
    ([1.0, np.nan, 2.0], 2.0, False),
    ([1.0, 2.0, 2.0], np.nan, False),
])
def test_high_performance_requires_all_mic_and_strict_hc50(mic, hc50, expected):
    record = _quality_record("ACDEFGHIKLMNPQRSTVWY")
    for species, value in zip(
        ("Staphylococcus aureus", "Escherichia coli", "Pseudomonas aeruginosa"), mic,
    ):
        record["robust_log10_MIC_" + species] = value
    record["robust_log10_hc50"] = hc50
    assert bool(_species_resolved_high_performance_mask(
        [record], CandidateQualityConfig(),
    )[0]) is expected


def _history_feedback_pool(seed, count, high_count, source_cycle):
    rng = np.random.default_rng(seed)
    sequences = tuple("".join(rng.permutation(list("ACDEFGHIKLMNPQRSTVYAA"))) for _ in range(count))
    records = []
    for i, sequence in enumerate(sequences):
        record = _quality_record(sequence)
        record["source_cycle"] = source_cycle
        for species in ("Staphylococcus aureus", "Escherichia coli", "Pseudomonas aeruginosa"):
            record["robust_log10_MIC_" + species] = 0.9 if i < high_count else 1.2 + i / 1000
        records.append(record)
    pool = CandidatePool()
    pool.add(sequences, np.ones((count, 2)), records, np.arange(count) % 5, _tchebycheff())
    return pool


@pytest.mark.parametrize("history_count,history_high,current_high,exhausted,expected_history", [
    (30, 15, 10, False, 10),
    (30, 3, 10, False, None),
    (30, 3, 10, True, 10),
    (30, 15, 2, False, None),
    (30, 15, 2, True, 10),
    (3, 1, 2, True, 3),
    (0, 0, 2, False, None),
    (0, 0, 2, True, 0),
])
def test_mixed_feedback_reserves_sources_and_only_backfills_at_cap(
    history_count, history_high, current_high, exhausted, expected_history,
):
    current = _history_feedback_pool(915, 40, current_high, 1)
    history = _history_feedback_pool(518, history_count, history_high, 0)
    pool = merge_feedback_pools(current, history, cycle=1, excluded_sequences=set())
    selected = select_feedback_candidates(
        pool, quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=20, historical_feedback_count=10,
            high_performance_feedback_count=5, species_resolved_high_performance=True,
            feedback_composition_limits=True, diversity_identity_threshold=0.65,
        ), preference_count=5, rank_by_stch=True, proposal_budget_exhausted=exhausted,
    )
    if expected_history is None:
        assert not selected.metrics["target_reached"]
        assert not selected.sequences
        return
    assert len(selected.sequences) == len(set(selected.sequences)) == 20
    assert selected.metrics["historical_feedback_selected_count"] == expected_history
    counts = selected.metrics["feedback_role_counts"]
    assert sum(counts.values()) == 20
    assert counts["current_high_performance"] == min(5, current_high)
    assert counts["historical_high_performance"] == min(history_high, expected_history)
    assert counts["historical_ranked"] == expected_history - min(history_high, expected_history)
    assert counts["current_ranked"] == 20 - expected_history - min(5, current_high)
    assert selected.metrics["selected_by_preference"] == [4] * 5
    assert selected.metrics["composition_limits_satisfied"]
    for record in selected.records:
        assert record["source_cycle"] == (0 if record["feedback_source"] == "historical" else 1)


@pytest.mark.parametrize("current_high,history_high,at_cap", [
    (10, 10, False),
    (7, 6, False),
    (7, 6, True),
])
def test_mixed_feedback_full_current_share_can_backfill_at_cap(
    current_high, history_high, at_cap,
):
    current = _history_feedback_pool(915, 40, current_high, 1)
    history = _history_feedback_pool(518, 30, history_high, 0)
    pool = merge_feedback_pools(current, history, cycle=1, excluded_sequences=set())
    selected = select_feedback_candidates(
        pool, quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=20, historical_feedback_count=10,
            high_performance_feedback_count=10,
            species_resolved_high_performance=True,
            feedback_composition_limits=True,
            diversity_identity_threshold=0.65,
        ),
        preference_count=5, rank_by_stch=True,
        proposal_budget_exhausted=at_cap,
    )
    if current_high < 10 and not at_cap:
        assert not selected.metrics["target_reached"]
        return
    assert selected.metrics["target_reached"]
    assert len(selected.sequences) == len(set(selected.sequences)) == 20
    roles = selected.metrics["feedback_role_counts"]
    assert roles["current_high_performance"] == current_high
    assert roles["current_ranked"] == 10 - current_high
    assert roles["historical_high_performance"] == history_high
    assert roles["historical_ranked"] == 10 - history_high
    assert selected.metrics["selected_by_preference"] == [4] * 5


@pytest.mark.parametrize("at_cap", [False, True])
def test_mixed_feedback_keeps_alternative_after_similarity_conflict(at_cap):
    best = "AQIREFCSVLAAGDHPMYKTN"
    current_sequence = "GQIREFCSVLAAGDHPMYKTN"
    alternative = "FYPASAGKVTQILEMCDNRHA"
    current, history = CandidatePool(), CandidatePool()
    for sequence, value, pool in (
        (best, 0.1, history), (current_sequence, 0.5, current),
        (alternative, 0.9, history),
    ):
        record = _quality_record(sequence)
        record["source_cycle"] = 0
        record["robust_log10_hc50"] = 3.0 - value
        for species in ("Staphylococcus aureus", "Escherichia coli", "Pseudomonas aeruginosa"):
            record["robust_log10_MIC_" + species] = value
        pool.add((sequence,), np.ones((1, 2)), (record,), [0], _tchebycheff())
    selected = select_feedback_candidates(
        merge_feedback_pools(current, history, cycle=1, excluded_sequences=set()),
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=2, historical_feedback_count=1,
            high_performance_feedback_count=1, species_resolved_high_performance=True,
            feedback_composition_limits=True, diversity_identity_threshold=0.65,
        ),
        preference_count=1, rank_by_stch=True, proposal_budget_exhausted=at_cap,
    )
    assert selected.metrics["target_reached"]
    assert set(selected.sequences) == {current_sequence, alternative}
    assert selected.metrics["historical_feedback_selected_count"] == 1
    assert selected.metrics["high_performance_selected_count"] == 1


def test_history_merge_excludes_holdouts_and_rejects_future_sources():
    history = _history_feedback_pool(518, 10, 3, 0)
    current = _history_feedback_pool(518, 10, 3, 0)
    excluded = {history.arrays()[0][0]}
    combined = merge_feedback_pools(current, history, cycle=1, excluded_sequences=excluded)
    sequences, _, records, _, _ = combined.arrays()
    assert len(sequences) == 9
    assert not excluded.intersection(sequences)
    assert all(record["feedback_source"] == "historical" for record in records)
    with pytest.raises(ValueError, match="earlier cycle"):
        merge_feedback_pools(current, history, cycle=0, excluded_sequences=set())


def test_species_resolved_quota_and_four_target_ranking():
    pool = _species_feedback_pool()
    config = CandidateGenerationConfig(
        target_selected=10, high_performance_feedback_count=5,
        species_resolved_high_performance=True,
        feedback_composition_limits=True,
        diversity_identity_threshold=1.0,
    )
    selected = select_feedback_candidates(
        pool, quality_config=CandidateQualityConfig(),
        generation_config=config, preference_count=5, rank_by_stch=True,
    )
    assert selected.metrics["target_reached"]
    assert selected.metrics["high_performance_selected_count"] >= 5
    assert selected.metrics["selected_by_preference"] == [2] * 5
    assert selected.metrics["selection_method"] == "constrained_four_target_minimax"
    assert {record["feedback_selection_role"] for record in selected.records} == {
        "high_performance", "ranked_four_target"
    }
    assert all("feedback_four_target_score" in record for record in selected.records)


@pytest.mark.parametrize("runtime_format", [False, True])
@pytest.mark.parametrize("high_count", [0, 3, 5])
@pytest.mark.parametrize("at_cap", [False, True])
def test_species_feedback_backfills_only_at_proposal_cap(high_count, at_cap, runtime_format):
    pool = _species_feedback_pool(high_count)
    if runtime_format:
        for record in pool.arrays()[2]:
            prefix = "robust_log10_MIC_"
            record["robust_log10_mic_by_species"] = {
                name[len(prefix):]: record.pop(name)
                for name in list(record) if name.startswith(prefix)
            }
    selected = select_feedback_candidates(
        pool, quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=10, high_performance_feedback_count=5,
            species_resolved_high_performance=True,
            feedback_composition_limits=True, diversity_identity_threshold=0.65,
        ),
        preference_count=5, rank_by_stch=True, proposal_budget_exhausted=at_cap,
    )
    if not at_cap and high_count < 5:
        assert not selected.sequences
        assert not selected.metrics["target_reached"]
        return
    assert len(set(selected.sequences)) == 10
    assert selected.metrics["target_reached"]
    assert selected.metrics["selected_by_preference"] == [2] * 5
    assert selected.metrics["high_performance_selected_count"] == high_count
    assert selected.metrics["high_performance_effective_target"] == high_count
    assert selected.metrics["high_performance_shortfall"] == 5 - high_count
    assert selected.metrics["high_performance_quota_adapted"] is (high_count < 5)
    assert selected.metrics["composition_limits_satisfied"]
    # Lower-score candidates in each preference fill the remaining slots.
    assert all(
        (record["robust_log10_mic_by_species"]["Pseudomonas aeruginosa"]
         if runtime_format else record["robust_log10_MIC_Pseudomonas aeruginosa"])
        <= 1.4 + 1e-10
        for record in selected.records
    )


@pytest.mark.parametrize("runtime_format", [False, True])
def test_species_feedback_missing_mic_raises(runtime_format):
    pool = _species_feedback_pool()
    record = pool.arrays()[2][0]
    if runtime_format:
        record["robust_log10_mic_by_species"] = {"Escherichia coli": 0.9}
    else:
        del record["robust_log10_MIC_Staphylococcus aureus"]
    with pytest.raises(ValueError, match="all three species"):
        select_feedback_candidates(
            pool, quality_config=CandidateQualityConfig(),
            generation_config=CandidateGenerationConfig(
                target_selected=10, high_performance_feedback_count=5,
                species_resolved_high_performance=True,
                feedback_composition_limits=True,
            ),
            preference_count=5, rank_by_stch=True, proposal_budget_exhausted=True,
        )


def test_species_feedback_adapts_quota_without_relaxing_composition():
    kwargs = dict(
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=10, high_performance_feedback_count=5,
            species_resolved_high_performance=True,
            feedback_composition_limits=True, diversity_identity_threshold=0.65,
            feedback_max_trp_fraction=0.01,
        ),
        preference_count=5, rank_by_stch=True,
    )
    pool = _species_feedback_pool(high_trp=True)
    assert not select_feedback_candidates(pool, **kwargs).sequences
    selected = select_feedback_candidates(
        pool, **kwargs, proposal_budget_exhausted=True,
    )
    assert selected.metrics["target_reached"]
    assert selected.metrics["high_performance_eligible_count"] == 5
    assert selected.metrics["high_performance_effective_target"] == 1
    assert selected.metrics["high_performance_selected_count"] == 1
    assert selected.metrics["feedback_trp_fraction"] <= 0.01 + 1e-10
    assert selected.metrics["selected_by_preference"] == [2] * 5


def test_species_feedback_reserves_high_performers_before_ranking_the_remainder():
    sequences, objectives, records, preferences, _ = _species_feedback_pool(3).arrays()
    for record in records:
        if record["robust_log10_MIC_Pseudomonas aeruginosa"] < 1.0:
            record.update({
                "robust_log10_MIC_Staphylococcus aureus": 1.0,
                "robust_log10_MIC_Escherichia coli": 1.0,
                "robust_log10_MIC_Pseudomonas aeruginosa": 1.0,
                "robust_log10_hc50": 2.0,
            })
        else:
            # Very good other endpoints improve the mean term, but PA fails.
            record.update({
                "robust_log10_MIC_Staphylococcus aureus": -1.0,
                "robust_log10_MIC_Escherichia coli": -1.0,
                "robust_log10_MIC_Pseudomonas aeruginosa": 1.01,
                "robust_log10_hc50": 3.0,
            })
    pool = CandidatePool()
    pool.add(sequences, objectives, records, preferences, _tchebycheff())
    selected = select_feedback_candidates(
        pool, quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=10, high_performance_feedback_count=5,
            species_resolved_high_performance=True,
            feedback_composition_limits=True, diversity_identity_threshold=0.65,
        ),
        preference_count=5, rank_by_stch=True, proposal_budget_exhausted=True,
    )
    assert selected.metrics["target_reached"]
    assert selected.metrics["high_performance_selected_count"] == 3


def test_species_feedback_shortfall_does_not_relax_preference_quotas():
    sequences, objectives, records, _, _ = _species_feedback_pool(3).arrays()
    pool = CandidatePool()
    pool.add(sequences, objectives, records, np.zeros(len(sequences)), _tchebycheff())
    selected = select_feedback_candidates(
        pool, quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=10, high_performance_feedback_count=5,
            species_resolved_high_performance=True,
            feedback_composition_limits=True, diversity_identity_threshold=0.65,
        ),
        preference_count=5, rank_by_stch=True, proposal_budget_exhausted=True,
    )
    assert not selected.sequences
    assert not selected.metrics["target_reached"]
    assert selected.metrics["solver_status"] == 2


@pytest.mark.parametrize("failure", ["timeout", "fractional"])
def test_species_feedback_keeps_verified_reservation_if_ranking_fails(monkeypatch, failure):
    from types import SimpleNamespace
    from stch_amp.generation import candidate_selection

    real_milp = candidate_selection.milp
    calls = 0

    def fail_ranking(cost, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_milp(cost, **kwargs)
        return SimpleNamespace(
            status=1, message="simulated ranking failure",
            x=None if failure == "timeout" else np.full(len(cost), 0.5),
        )

    monkeypatch.setattr(candidate_selection, "milp", fail_ranking)
    selected = select_feedback_candidates(
        _species_feedback_pool(3), quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=10, high_performance_feedback_count=5,
            species_resolved_high_performance=True,
            feedback_composition_limits=True, diversity_identity_threshold=0.65,
        ),
        preference_count=5, rank_by_stch=True, proposal_budget_exhausted=True,
    )
    assert selected.metrics["target_reached"]
    assert selected.metrics["high_performance_selected_count"] == 3
    assert selected.metrics["selected_by_preference"] == [2] * 5
    assert selected.metrics["solution_source"] == "high_performance_reservation"
    assert selected.metrics["ranking_solver_status"] == 1


def test_species_feedback_does_not_fill_with_invalid_or_duplicate_candidates():
    selected = select_feedback_candidates(
        _species_feedback_pool(3), quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=25, high_performance_feedback_count=5,
            species_resolved_high_performance=True,
            feedback_composition_limits=True, diversity_identity_threshold=0.65,
        ),
        preference_count=5, rank_by_stch=True, proposal_budget_exhausted=True,
    )
    assert not selected.sequences
    assert not selected.metrics["target_reached"]


@pytest.mark.parametrize("at_cap", [False, True])
def test_species_resolved_quota_does_not_accept_missing_species_scores(at_cap):
    rng = np.random.default_rng(313)
    sequences = ["".join(rng.permutation(list("ACDEFGHIKLMNPQRSTVWY"))) for _ in range(10)]
    pool = CandidatePool()
    pool.add(sequences, np.full((10, 2), 0.5),
             [_quality_record(sequence) for sequence in sequences],
             [index // 2 for index in range(10)], _tchebycheff())
    with pytest.raises(ValueError, match="all three species"):
        select_feedback_candidates(
            pool, quality_config=CandidateQualityConfig(),
            generation_config=CandidateGenerationConfig(
                target_selected=10, high_performance_feedback_count=5,
                species_resolved_high_performance=True,
                feedback_composition_limits=True,
            ), preference_count=5, rank_by_stch=True, proposal_budget_exhausted=at_cap,
        )


def _fit_reference(
    sequences: tuple[str, ...],
    *,
    cluster_count: int,
    seed: int,
) -> tuple[np.ndarray, ConstraintConfig]:
    constraints = ConstraintConfig(min_length=11, max_length=19)
    centroids = fit_composition_cluster_reference(
        sequences,
        cluster_count=cluster_count,
        constraints=constraints,
        seed=seed,
    )
    return centroids, constraints


@pytest.mark.parametrize(
    "overrides",
    [
        {"proposal_batch_size": 0},
        {"guidance_batch_size": 0},
        {"min_proposals_before_stop": -1},
        {
            "min_proposals_before_stop": 20_001,
            "max_proposals": 20_000,
        },
        {"target_selected": 0},
        {
            "target_selected": 10,
            "high_performance_feedback_count": 11,
        },
        {"max_proposals": 9, "target_selected": 10},
        {"diversity_identity_threshold": -0.1},
        {"diversity_identity_threshold": 1.1},
        {"composition_signature_size": -1},
        {"composition_signature_size": 21},
        {"composition_pool_factor": 0},
        {"composition_cluster_count": -1},
        {"composition_cluster_count": True},
        {"seed": -1},
    ],
)
def test_generation_config_rejects_invalid_values(overrides):
    with pytest.raises((TypeError, ValueError)):
        CandidateGenerationConfig(**overrides)


def test_pool_deduplicates_and_keeps_first_occurrence():
    pool = CandidatePool()
    first_record = _quality_record("ACDEFGHIKLM")
    second_record = dict(first_record, source="second")

    pool.add(
        ("ACDEFGHIKLM",),
        np.asarray([[0.2, 0.4]]),
        (first_record,),
        np.asarray([0]),
        _tchebycheff(),
    )
    pool.add(
        ("ACDEFGHIKLM",),
        np.asarray([[0.0, 0.0]]),
        (second_record,),
        np.asarray([4]),
        _tchebycheff(),
    )

    sequences, objectives, records, preferences, _ = pool.arrays()
    assert sequences == ("ACDEFGHIKLM",)
    assert objectives.tolist() == [[0.2, 0.4]]
    assert "source" not in records[0]
    assert preferences.tolist() == [0]


def test_pool_ranks_by_corrected_objectives_and_preserves_internal_score():
    sequences = ("ACDEFGHIKLM", "LMKIHGFEDCA")
    records = [
        {**_quality_record(sequences[0]), "rank_corrected_F1": 2.0, "rank_corrected_F2": 2.0},
        {**_quality_record(sequences[1]), "rank_corrected_F1": 0.0, "rank_corrected_F2": 0.0},
    ]
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.1, 0.1], [0.9, 0.9]]),
        records,
        np.asarray([0, 0]),
        _tchebycheff(),
    )

    _, objectives, annotated, _, scores = pool.arrays()
    assert objectives.tolist() == [[0.1, 0.1], [0.9, 0.9]]
    assert scores[1] < scores[0]
    assert annotated[0]["internal_tchebycheff_score"] < annotated[1]["internal_tchebycheff_score"]
    assert all(record["tchebycheff_score_source"] == "rank_corrected" for record in annotated)


def test_selection_filters_quality_and_balances_five_preferences():
    sequences = (
        "AAAAAAAAAAA",
        "CCCCCCCCCCC",
        "DDDDDDDDDDD",
        "EEEEEEEEEEE",
        "FFFFFFFFFFF",
        "GGGGGGGGGGG",
        "HHHHHHHHHHH",
    )
    records = [_quality_record(sequence) for sequence in sequences]
    records[5] = {
        "sequence": sequences[5],
        "basic_feasible": False,
        "constraint_violation": 1.0,
    }
    records[6]["robust_broad_log10_mic"] = 2.0
    records[6]["robust_log10_hc50"] = 1.0
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.1, 0.1]] * len(sequences)),
        records,
        np.asarray([0, 1, 2, 3, 4, 0, 1]),
        _tchebycheff(),
    )

    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(target_selected=5),
        preference_count=5,
    )

    assert selection.sequences == sequences[:5]
    assert selection.metrics["feasible_count"] == 6
    assert selection.metrics["quality_count"] == 5
    assert selection.metrics["selected_count"] == 5
    assert selection.metrics["target_reached"] is True
    assert selection.metrics["selected_by_preference"] == [1, 1, 1, 1, 1]


def test_selection_metrics_follow_target_truncation():
    sequences = (
        "AAAAAAAAAAA",
        "CCCCCCCCCCC",
        "DDDDDDDDDDD",
        "EEEEEEEEEEE",
        "FFFFFFFFFFF",
    )
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.1, 0.1]] * len(sequences)),
        tuple(_quality_record(sequence) for sequence in sequences),
        np.arange(5, dtype=np.int32),
        _tchebycheff(),
    )

    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(target_selected=3),
        preference_count=5,
    )

    assert selection.sequences == sequences[:3]
    fractions = selection.metrics["selected_amino_acid_fractions"]
    assert fractions["A"] == pytest.approx(1.0 / 3.0)
    assert fractions["C"] == pytest.approx(1.0 / 3.0)
    assert fractions["D"] == pytest.approx(1.0 / 3.0)
    assert fractions["E"] == 0.0


def test_selection_never_lowers_quality_or_fills_with_duplicates():
    sequence = "ACDEFGHIKLM"
    pool = CandidatePool()
    pool.add(
        (sequence, sequence),
        np.asarray([[0.1, 0.1], [0.0, 0.0]]),
        (_quality_record(sequence), _quality_record(sequence)),
        np.asarray([0, 1]),
        _tchebycheff(),
    )

    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(target_selected=3),
        preference_count=5,
    )

    assert selection.sequences == (sequence,)
    assert selection.metrics["target_reached"] is False


def test_selection_rejects_high_identity_candidates():
    sequences = ("ACDEFGHIKLM", "ACDEFGHIKLN")
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.1, 0.1], [0.1, 0.1]]),
        tuple(_quality_record(sequence) for sequence in sequences),
        np.asarray([0, 1]),
        _tchebycheff(),
    )

    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=2,
            diversity_identity_threshold=0.80,
        ),
        preference_count=5,
    )

    assert selection.sequences == (sequences[0],)


def test_identity_filter_removes_near_duplicate_before_composition_ordering():
    sequences = (
        "RRRRYYYYAAA",
        "RRRRYYYYAAC",
        "KKKKVVVVGGG",
    )

    filtered = _identity_filtered_shortlist(
        np.arange(3, dtype=np.int32),
        sequences,
        identity_threshold=0.80,
        shortlist_size=2,
        reference_sequences=(),
    )

    assert filtered.tolist() == [0, 2]


def test_selection_excludes_candidates_close_to_current_cycle():
    sequences = ("ACDEFGHIKLM", "PQRSTVWYACD")
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.1, 0.1], [0.1, 0.1]]),
        tuple(_quality_record(sequence) for sequence in sequences),
        np.asarray([0, 1]),
        _tchebycheff(),
    )

    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=2,
            diversity_identity_threshold=0.80,
        ),
        preference_count=5,
        diversity_reference_sequences=("ACDEFGHIKLN",),
    )

    assert selection.sequences == (sequences[1],)
    assert selection.metrics["diversity_reference_count"] == 1


def test_selection_uses_full_composition_max_min_order():
    sequences = (
        "RRRRYYYYAAA",
        "RRRRYYYYAAC",
        "RRRRYYYYCCC",
    )
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray(
            [
                [0.01, 0.01],
                [0.02, 0.02],
                [0.03, 0.03],
            ]
        ),
        tuple(_quality_record(sequence) for sequence in sequences),
        np.zeros(len(sequences), dtype=np.int32),
        _tchebycheff(),
    )

    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=2,
            diversity_identity_threshold=1.0,
            composition_cluster_count=2,
        ),
        preference_count=1,
    )

    assert selection.sequences == (
        "RRRRYYYYAAA",
        "RRRRYYYYCCC",
    )
    assert selection.metrics["selected_composition_signature_count"] == 1
    assert selection.metrics["composition_cluster_reference_active"] is False


def test_fixed_cluster_reference_is_deterministic_and_deduplicated():
    sequences = (
        "RRRRYYYYAAA",
        "KKKKVVVVGGG",
        "DDDDEEEEAAA",
        "RRRRYYYYAAA",
    )
    first, _ = _fit_reference(
        sequences,
        cluster_count=3,
        seed=17,
    )
    second, _ = _fit_reference(
        sequences,
        cluster_count=3,
        seed=17,
    )

    assert first.shape == (3, 23)
    np.testing.assert_allclose(first, second)


def test_fixed_cluster_reference_requires_a_reference_sequence():
    with pytest.raises(ValueError, match="reference sequence"):
        _fit_reference(
            (),
            cluster_count=2,
            seed=17,
        )


def test_feedback_selection_meets_length_targets_when_quality_exists():
    sequences = (
        "ACDEFGHIKLM",
        "CDEFGHIKLMN",
        "DEFGHIKLMNP",
        "EFGHIKLMNPQ",
        "FGHIKLMNPQR",
        "GHIKLMNPQRS",
        "ACDEFGHIKLMNPQRSTVWYA",
        "CDEFGHIKLMNPQRSTVWYAC",
        "DEFGHIKLMNPQRSTVWYACD",
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLM",
    )
    pool = CandidatePool()
    records = tuple(_quality_record(sequence) for sequence in sequences)
    pool.add(
        sequences,
        np.asarray([[0.01, 0.01]] * len(sequences)),
        records,
        np.asarray([index % 5 for index in range(len(sequences))]),
        _tchebycheff(),
    )
    constraints = ConstraintConfig(min_length=1, max_length=40)
    centroids = fit_composition_cluster_reference(
        sequences,
        cluster_count=3,
        constraints=constraints,
        seed=31,
    )

    selection = select_feedback_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=10,
            diversity_identity_threshold=1.0,
            composition_cluster_count=3,
        ),
        preference_count=5,
        length_bands=((11, 20, 0.6), (21, 30, 0.3), (31, 40, 0.1)),
        constraint_config=constraints,
        composition_cluster_centroids=centroids,
    )

    assert selection.metrics["feedback_length_target"] == {
        "11-20": 6,
        "21-30": 3,
        "31-40": 1,
    }
    assert selection.metrics["feedback_length_actual"] == {
        "11-20": 6,
        "21-30": 3,
        "31-40": 1,
    }
    assert selection.metrics["feedback_strict_count"] == 10
    assert selection.metrics["feedback_near_threshold_count"] == 0
    assert selection.metrics["target_reached"] is True


def test_feedback_selection_backfills_without_lowering_quality():
    short = (
        "ACDEFGHIKLM",
        "CDEFGHIKLMN",
        "DEFGHIKLMNP",
        "EFGHIKLMNPQ",
        "FGHIKLMNPQR",
        "GHIKLMNPQRS",
        "HIKLMNPQRST",
        "IKLMNPQRSTV",
    )
    middle = "ACDEFGHIKLMNPQRSTVWYA"
    long = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLM"
    rejected = "CDEFGHIKLMNPQRSTVWYACDEFGHIKLMN"
    sequences = (*short, middle, long, rejected)
    records = [_quality_record(sequence) for sequence in sequences]
    records[-1]["robust_broad_log10_mic"] = 2.0
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.01, 0.01]] * len(sequences)),
        records,
        np.asarray([index % 5 for index in range(len(sequences))]),
        _tchebycheff(),
    )

    selection = select_feedback_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=10,
            diversity_identity_threshold=1.0,
        ),
        preference_count=5,
        length_bands=((11, 20, 0.6), (21, 30, 0.3), (31, 40, 0.1)),
    )

    assert rejected not in selection.sequences
    assert selection.metrics["feedback_length_actual"] == {
        "11-20": 8,
        "21-30": 1,
        "31-40": 1,
    }
    assert selection.metrics["feedback_missing_length_bands"] == {
        "11-20": 0,
        "21-30": 2,
        "31-40": 0,
    }
    assert selection.metrics["target_reached"] is True


def test_feedback_selection_covers_clusters_across_quality_tiers():
    strict_sequences = ("RRRRYYYYAAA", "RRRRYYYYAAC")
    near_sequence = "DDDDEEEEAAA"
    records = [
        *(_quality_record(sequence) for sequence in strict_sequences),
        _quality_record(near_sequence),
    ]
    records[-1]["robust_log10_hc50"] = 1.8
    sequences = (*strict_sequences, near_sequence)
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.01, 0.01], [0.02, 0.02], [0.03, 0.03]]),
        records,
        np.zeros(3, dtype=np.int32),
        _tchebycheff(),
    )
    constraints = ConstraintConfig(min_length=1, max_length=40)
    centroids = fit_composition_cluster_reference(
        (strict_sequences[0], near_sequence),
        cluster_count=2,
        constraints=constraints,
        seed=37,
    )

    selection = select_feedback_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=2,
            diversity_identity_threshold=1.0,
            composition_cluster_count=2,
        ),
        preference_count=1,
        length_bands=((11, 20, 1.0),),
        constraint_config=constraints,
        composition_cluster_centroids=centroids,
    )

    assert near_sequence in selection.sequences
    assert selection.metrics["feedback_cluster_counts"] == [1, 1]
    assert selection.metrics["feedback_strict_count"] == 1
    assert selection.metrics["feedback_near_threshold_count"] == 1


@pytest.mark.parametrize("length_bands", [(), ((11, 20, 1.0),)])
def test_feedback_cluster_cap_drops_excess_without_backfill(length_bands):
    dominant_cluster = (
        "RRRRYYYYAAA",
        "RRRRYYYYAAC",
        "RRRRYYYYAAG",
        "RRRRYYYYAAT",
        "RRRRYYYYAAV",
    )
    minority_cluster = "KKKKVVVVGGG"
    sequences = (*dominant_cluster, minority_cluster)
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.01, 0.01]] * len(sequences)),
        tuple(_quality_record(sequence) for sequence in sequences),
        np.zeros(len(sequences), dtype=np.int32),
        _tchebycheff(),
    )
    constraints = ConstraintConfig(min_length=1, max_length=40)
    centroids = fit_composition_cluster_reference(
        (dominant_cluster[0], minority_cluster),
        cluster_count=2,
        constraints=constraints,
        seed=41,
    )

    selection = select_feedback_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=6,
            diversity_identity_threshold=1.0,
            composition_cluster_count=2,
        ),
        preference_count=1,
        length_bands=length_bands,
        constraint_config=constraints,
        composition_cluster_centroids=centroids,
        cluster_cap_fraction=0.5,
    )

    assert sorted(selection.metrics["feedback_cluster_counts_before_cap"]) == [1, 5]
    assert sorted(selection.metrics["feedback_cluster_counts"]) == [1, 3]
    assert selection.metrics["feedback_cluster_cap_count"] == 3
    assert selection.metrics["feedback_cluster_cap_removed_count"] == 2
    assert selection.metrics["feedback_count_after_cap"] == 4
    assert selection.metrics["selected_count"] == 4
    assert selection.metrics["target_reached"] is False
    assert minority_cluster in selection.sequences


def test_feedback_cluster_cap_preserves_multiple_length_bands():
    short = (
        "RRRRYYYYAAA",
        "RRRRYYYYAAC",
        "RRRRYYYYAAG",
        "RRRRYYYYAAT",
    )
    middle = (
        "RRRRYYYYAAARRRRYYYYAA",
        "RRRRYYYYAACRRRRYYYYAA",
    )
    sequences = (*short, *middle)
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.01, 0.01]] * len(sequences)),
        tuple(_quality_record(sequence) for sequence in sequences),
        np.zeros(len(sequences), dtype=np.int32),
        _tchebycheff(),
    )
    constraints = ConstraintConfig(min_length=1, max_length=40)
    centroids = fit_composition_cluster_reference(
        (short[0], "KKKKVVVVGGG"),
        cluster_count=2,
        constraints=constraints,
        seed=43,
    )

    selection = select_feedback_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=6,
            diversity_identity_threshold=1.0,
            composition_cluster_count=2,
        ),
        preference_count=1,
        length_bands=((11, 20, 0.5), (21, 30, 0.5)),
        constraint_config=constraints,
        composition_cluster_centroids=centroids,
        cluster_cap_fraction=0.5,
    )

    assert selection.metrics["feedback_cluster_cap_count"] == 3
    assert selection.metrics[
        "feedback_cluster_cap_count_by_length_band"
    ] == {"11-20": 2, "21-30": 2}
    assert selection.metrics["feedback_length_actual"] == {
        "11-20": 2,
        "21-30": 1,
    }
    assert selection.metrics["feedback_count_after_cap"] == 3


def test_feedback_cluster_cap_requires_fixed_centroids():
    with pytest.raises(ValueError, match="requires fixed composition centroids"):
        select_feedback_candidates(
            CandidatePool(),
            quality_config=CandidateQualityConfig(),
            generation_config=CandidateGenerationConfig(target_selected=1),
            preference_count=1,
            length_bands=((11, 20, 1.0),),
            cluster_cap_fraction=0.3,
        )


def test_selection_round_robins_across_composition_clusters():
    sequences = (
        "RRRRYYYYAAA",
        "RRRRYYYYAAC",
        "RRRRYYYYAAG",
        "KKKKVVVVGGG",
    )
    pool = CandidatePool()
    records = tuple(_quality_record(sequence) for sequence in sequences)
    pool.add(
        sequences,
        np.asarray(
            [
                [0.01, 0.01],
                [0.02, 0.02],
                [0.03, 0.03],
                [0.04, 0.04],
            ]
        ),
        records,
        np.zeros(len(sequences), dtype=np.int32),
        _tchebycheff(),
    )
    config = CandidateGenerationConfig(
        target_selected=2,
        diversity_identity_threshold=1.0,
        composition_cluster_count=2,
        seed=17,
    )
    centroids, constraints = _fit_reference(
        sequences,
        cluster_count=2,
        seed=17,
    )

    first = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=config,
        preference_count=1,
        constraint_config=constraints,
        composition_cluster_centroids=centroids,
    )
    second = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=config,
        preference_count=1,
        constraint_config=constraints,
        composition_cluster_centroids=centroids,
    )

    assert first.sequences == (sequences[0], sequences[3])
    assert second.sequences == first.sequences
    assert first.metrics["composition_cluster_reference_active"] is True
    assert first.metrics["composition_reference_cluster_count"] == 2
    assert first.metrics["eligible_cluster_count"] == 2
    assert sum(first.metrics["eligible_cluster_counts"]) == len(sequences)
    assert first.metrics["selected_cluster_counts"] == [1, 1]
    assert first.metrics["selected_largest_cluster_fraction"] == pytest.approx(
        0.5
    )


def test_cluster_selection_keeps_strict_property_candidates_first():
    strict_sequences = ("RRRRYYYYAAA", "KKKKVVVVGGG")
    relaxed_sequence = "DDDDEEEEAAA"
    relaxed_record = _quality_record(relaxed_sequence)
    relaxed_record["robust_log10_hc50"] = 1.8
    pool = CandidatePool()
    records = (
        *(_quality_record(sequence) for sequence in strict_sequences),
        relaxed_record,
    )
    pool.add(
        (*strict_sequences, relaxed_sequence),
        np.asarray([[0.01, 0.01], [0.02, 0.02], [0.03, 0.03]]),
        records,
        np.zeros(3, dtype=np.int32),
        _tchebycheff(),
    )

    config = CandidateGenerationConfig(
        target_selected=2,
        diversity_identity_threshold=1.0,
        composition_cluster_count=3,
        seed=19,
    )
    centroids, constraints = _fit_reference(
        (*strict_sequences, relaxed_sequence),
        cluster_count=3,
        seed=19,
    )
    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=config,
        preference_count=1,
        constraint_config=constraints,
        composition_cluster_centroids=centroids,
    )

    assert set(selection.sequences) == set(strict_sequences)
    assert selection.metrics["selected_strict_quality_count"] == 2


def test_cluster_selection_preserves_preference_quotas():
    sequences = (
        "RRRRYYYYAAA",
        "KKKKVVVVGGG",
        "AAAALLLLCCC",
        "DDDDEEEEAAA",
        "NNNNQQQQVVV",
        "HHHHSSSSTTT",
    )
    pool = CandidatePool()
    records = tuple(_quality_record(sequence) for sequence in sequences)
    pool.add(
        sequences,
        np.asarray([[0.01, 0.01]] * len(sequences)),
        records,
        np.asarray([0, 0, 0, 1, 1, 1]),
        _tchebycheff(),
    )

    config = CandidateGenerationConfig(
        target_selected=4,
        diversity_identity_threshold=1.0,
        composition_cluster_count=3,
        seed=23,
    )
    centroids, constraints = _fit_reference(
        sequences,
        cluster_count=3,
        seed=23,
    )
    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=config,
        preference_count=2,
        constraint_config=constraints,
        composition_cluster_centroids=centroids,
    )

    assert selection.metrics["selected_by_preference"] == [2, 2]
    assert selection.metrics["selected_count"] == 4


def test_cluster_selection_redistributes_absent_cluster_capacity():
    reference_sequences = (
        "RRRRYYYYAAA",
        "KKKKVVVVGGG",
        "DDDDEEEEAAA",
    )
    centroids, constraints = _fit_reference(
        reference_sequences,
        cluster_count=3,
        seed=29,
    )
    sequences = ("RRRRYYYYAAA", "RRRRYYYYAAC")
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.01, 0.01], [0.02, 0.02]]),
        tuple(_quality_record(sequence) for sequence in sequences),
        np.zeros(2, dtype=np.int32),
        _tchebycheff(),
    )

    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=2,
            diversity_identity_threshold=1.0,
            composition_cluster_count=3,
            seed=29,
        ),
        preference_count=1,
        constraint_config=constraints,
        composition_cluster_centroids=centroids,
    )

    assert selection.metrics["eligible_cluster_count"] == 1
    assert sorted(selection.metrics["eligible_cluster_counts"]) == [0, 0, 2]
    assert selection.metrics["eligible_largest_cluster_fraction"] == 1.0
    assert selection.metrics["selected_count"] == 2
    assert selection.metrics["target_reached"] is True


def test_zero_signature_size_only_disables_signature_metrics():
    sequences = (
        "RRRRYYYYAAA",
        "RRRRYYYYCCC",
        "KKKKVVVVAAA",
    )
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.01, 0.01], [0.02, 0.02], [0.03, 0.03]]),
        tuple(_quality_record(sequence) for sequence in sequences),
        np.zeros(len(sequences), dtype=np.int32),
        _tchebycheff(),
    )

    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=2,
            diversity_identity_threshold=1.0,
            composition_signature_size=0,
        ),
        preference_count=1,
    )

    assert selection.sequences == (sequences[0], sequences[2])
    assert selection.metrics["selected_composition_signature_count"] == 0


def test_selection_reports_aggregate_amino_acid_composition():
    sequences = ("AAAAAAAAAA", "CCCCCCCCCC")
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.01, 0.01], [0.02, 0.02]]),
        tuple(_quality_record(sequence) for sequence in sequences),
        np.zeros(2, dtype=np.int32),
        _tchebycheff(),
    )

    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=2,
            diversity_identity_threshold=1.0,
        ),
        preference_count=1,
    )

    fractions = selection.metrics["selected_amino_acid_fractions"]
    assert fractions["A"] == pytest.approx(0.5)
    assert fractions["C"] == pytest.approx(0.5)
    assert selection.metrics["selected_top_six_residues"] == ["A", "C"]
    assert selection.metrics["selected_top_six_residue_fraction"] == pytest.approx(
        1.0
    )
    assert selection.metrics[
        "selected_effective_amino_acid_count"
    ] == pytest.approx(2.0)


def test_selection_prioritizes_compositions_absent_from_reference():
    sequences = ("RRRRYYYYAAA", "KKKKVVVVAAA")
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.01, 0.01], [0.04, 0.04]]),
        tuple(_quality_record(sequence) for sequence in sequences),
        np.zeros(len(sequences), dtype=np.int32),
        _tchebycheff(),
    )

    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=1,
            diversity_identity_threshold=1.0,
        ),
        preference_count=1,
        diversity_reference_sequences=("RRRRYYYYCCC",),
    )

    assert selection.sequences == ("KKKKVVVVAAA",)
    assert selection.metrics["composition_reference_signature_count"] == 1


def test_composition_diversity_does_not_displace_strict_property_candidates():
    strict_sequences = ("RRRRYYYYAAA", "RRRRYYYYCCC")
    relaxed_sequence = "KKKKVVVVAAA"
    relaxed_record = _quality_record(relaxed_sequence)
    relaxed_record["robust_log10_hc50"] = 1.8
    pool = CandidatePool()
    pool.add(
        (*strict_sequences, relaxed_sequence),
        np.asarray([[0.01, 0.01], [0.02, 0.02], [0.03, 0.03]]),
        (
            *(_quality_record(sequence) for sequence in strict_sequences),
            relaxed_record,
        ),
        np.zeros(3, dtype=np.int32),
        _tchebycheff(),
    )

    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=2,
            diversity_identity_threshold=1.0,
        ),
        preference_count=1,
    )

    assert selection.sequences == strict_sequences
    assert selection.metrics["selected_strict_quality_count"] == 2


def test_selection_uses_relaxed_candidates_to_fill_missing_preference_quota():
    sequences = (
        "AAAAAAAAAAA",
        "CCCCCCCCCCC",
        "DDDDDDDDDDD",
        "EEEEEEEEEEE",
    )
    records = [_quality_record(sequence) for sequence in sequences]
    records[2]["robust_log10_hc50"] = 1.8
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.01, 0.01]] * 4),
        records,
        np.asarray([0, 0, 0, 1]),
        _tchebycheff(),
    )

    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(target_selected=4),
        preference_count=2,
    )

    assert set(selection.sequences) == set(sequences)
    assert selection.metrics["selected_by_preference"] == [3, 1]
    assert selection.metrics["selected_strict_quality_count"] == 3


def test_archive_keeps_each_selected_sequence_once():
    sequence = "ACDEFGHIKLM"
    pool = CandidatePool()
    pool.add(
        (sequence,),
        np.asarray([[0.1, 0.1]]),
        (_quality_record(sequence),),
        np.asarray([2]),
        _tchebycheff(),
    )
    selection = select_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(target_selected=1),
        preference_count=5,
    )
    archive = CandidateArchive()

    archive.add_selection(selection)
    archive.add_selection(selection)

    sequences, objectives, records, preferences, scores = archive.arrays()
    assert sequences == (sequence,)
    assert objectives.shape == (1, 2)
    assert len(records) == 1
    assert preferences.tolist() == [2]
    assert scores.shape == (1,)


def test_feedback_without_length_quotas_matches_global_selection():
    sequences = (
        "ACDEFGHI",
        "CDEFGHIK",
        "DEFGHIKL",
        "EFGHIKLM",
        "FGHIKLMN",
        "GHIKLMNP",
        "ACDEFGHIKLMNPQRSTVWYA",
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNP",
        "ACDEFGHIK",
        "A" * 41,
    )
    records = [_quality_record(sequence) for sequence in sequences]
    records[-2]["robust_broad_log10_mic"] = 2.0
    pool = CandidatePool()
    pool.add(
        sequences,
        np.asarray([[0.01, 0.01]] * len(sequences)),
        records,
        np.asarray([index % 5 for index in range(len(sequences))]),
        _tchebycheff(),
    )
    config = CandidateGenerationConfig(
        target_selected=6,
        diversity_identity_threshold=1.0,
    )
    selection = select_feedback_candidates(
        pool,
        quality_config=CandidateQualityConfig(),
        generation_config=config,
        preference_count=5,
    )
    expected = select_candidates(
        pool.length_subset(1, 40),
        quality_config=CandidateQualityConfig(),
        generation_config=config,
        preference_count=5,
        cluster_coverage_across_quality_tiers=True,
    )
    assert selection.sequences == expected.sequences
    assert any(len(sequence) < 11 for sequence in selection.sequences)
    assert sequences[-2] not in selection.sequences
    assert sequences[-1] not in selection.sequences
    assert selection.metrics["feedback_length_quotas_enabled"] is False
    assert selection.metrics["feedback_length_target"] == {}
    assert selection.metrics["feedback_cluster_cap_count_by_length_band"] == {}
    assert sum(selection.metrics["feedback_length_distribution"].values()) == 6
    assert selection.metrics["feedback_eligible_length_distribution"]["8"] == 6


def test_stch_feedback_ignores_property_gates_but_keeps_sequence_rules():
    sequences = (
        "ACDEFGHIKLMNPQR", "CDEFGHIKLMNPQRS", "DEFGHIKLMNPQRST",
        "EFGHIKLMNPQRSTV", "FGHIKLMNPQRSTVW", "AAAACDEFGHIKLMN",
    )
    records = [_quality_record(sequence) for sequence in sequences]
    for record in records:
        record.update(robust_broad_log10_mic=3.0, robust_log10_hc50=0.0,
                      broad_log10_mic_uncertainty=2.0, mic_ood_penalty=2.0,
                      hc50_ood_penalty=2.0)
    pool = CandidatePool()
    pool.add(sequences, np.asarray([[1.0, 1.0]] * 5 + [[0.0, 0.0]]),
             records, np.asarray([0, 1, 2, 3, 4, 0]), _tchebycheff())
    kwargs = dict(
        quality_config=CandidateQualityConfig(max_broad_log10_mic_uncertainty=0.35),
        generation_config=CandidateGenerationConfig(target_selected=5,
                                                   diversity_identity_threshold=1.0),
        preference_count=5,
    )
    final_selection = select_candidates(pool, **kwargs)
    feedback = select_feedback_candidates(
        pool, **kwargs, rank_by_stch=True,
        constraint_config=ConstraintConfig(max_run_length=3),
    )
    assert final_selection.sequences == ()
    assert set(feedback.sequences) == set(sequences[:5])
    assert feedback.metrics["selected_by_preference"] == [1] * 5


def test_stch_feedback_skips_full_clusters_and_continues_ranking():
    sequences = ("ACDEFGHI", "CDEFGHIA", "DEFGHIAC", "EFGHIACD",
                 "KLMNPQRS", "LMNPQRSK")
    pool = CandidatePool()
    pool.add(sequences, np.asarray([[index, index] for index in range(6)]),
             tuple(_quality_record(sequence) for sequence in sequences),
             np.zeros(6, dtype=np.int32), _tchebycheff())
    constraints = ConstraintConfig(max_run_length=3)
    centroids = fit_composition_cluster_reference(
        (sequences[0], sequences[4]), cluster_count=2,
        constraints=constraints, seed=41,
    )
    selection = select_feedback_candidates(
        pool, quality_config=CandidateQualityConfig(),
        generation_config=CandidateGenerationConfig(
            target_selected=4, diversity_identity_threshold=1.0,
            composition_cluster_count=2,
        ),
        preference_count=1, rank_by_stch=True,
        constraint_config=constraints, composition_cluster_centroids=centroids,
        cluster_cap_fraction=0.5,
    )
    assert selection.sequences == (sequences[0], sequences[1], sequences[4], sequences[5])
    assert selection.metrics["selected_cluster_counts"] == [2, 2]
    assert selection.metrics["target_reached"]
