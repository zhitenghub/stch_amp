from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stch_amp.generation.candidate_evaluator import CandidateEvaluator
from stch_amp.sequence.sequence_constraints import (
    ConstraintConfig,
    repair_sequence,
)


@dataclass(frozen=True)
class FakeConstraint:
    feasible: bool
    violation: float
    reasons: tuple[str, ...]
    metrics: dict[str, float]


class FakePropertyPredictor:
    max_length = 40

    def __init__(self, signature: str = "a") -> None:
        self.calls = 0
        self.cache_signature = {"model": signature}

    def predict(self, sequences):
        self.calls += 1
        count = len(sequences)
        log10_mic = np.tile(np.arange(6, dtype=float), (count, 1))
        broad_mic = np.arange(count, dtype=float) + 0.5
        log_hc50 = np.arange(count, dtype=float) + 2.0
        mic_uncertainty = np.full_like(log10_mic, 0.1)
        return {
            "species": ("EC", "EF", "ES", "KP", "PA", "SA"),
            "mic_um_by_species": 10.0**log10_mic,
            "log10_mic_by_species": log10_mic,
            "standardized_log10_mic_by_species": log10_mic / 10.0,
            "log10_mic_uncertainty_by_species": mic_uncertainty,
            "robust_log10_mic_by_species": log10_mic + mic_uncertainty,
            "broad_log10_mic_score": broad_mic,
            "broad_log10_mic_uncertainty": np.full(count, 0.1),
            "robust_broad_log10_mic": broad_mic + 0.1,
            "log10_hc50": log_hc50,
            "hc50_um": 10.0**log_hc50,
            "log10_hc50_uncertainty": np.full(count, 0.1),
            "robust_log10_hc50": log_hc50 - 0.1,
            "mic_target_loss": broad_mic,
            "hc50_target_loss": -log_hc50,
            "mic_support_distance": np.zeros(count),
            "hc50_support_distance": np.zeros(count),
            "mic_ood_penalty": np.zeros(count),
            "hc50_ood_penalty": np.zeros(count),
            "objectives": np.column_stack((broad_mic, -log_hc50)),
        }


class FakeRankCorrector:
    def __init__(self, signature: str) -> None:
        self.signature = {"trained_on": signature}

    def annotate_records(self, records) -> None:
        for record in records:
            record["rank_corrected_F1"] = 0.25
            record["rank_corrected_F2"] = 0.50


def test_sequence_repair_does_not_change_length():
    constraints = ConstraintConfig(min_length=5, max_length=8)

    assert repair_sequence("ACD", constraints) == "ACD"
    assert repair_sequence("ACDEFGHIK", constraints) == "ACDEFGHIK"


def test_two_objectives_and_cache(monkeypatch, tmp_path):
    import stch_amp.sequence.sequence_constraints as constraints

    monkeypatch.setattr(
        constraints,
        "evaluate_sequence",
        lambda sequence, config: FakeConstraint(
            True,
            0.0,
            (),
            {"length": len(sequence)},
        ),
    )
    predictor = FakePropertyPredictor()
    evaluator = CandidateEvaluator(
        property_predictor=predictor,
        constraint_config={},
        cache_path=tmp_path / "cache.sqlite",
    )
    first = evaluator.evaluate(["ACDEFG", "HIKLMN"])
    assert evaluator.last_cache_stats == {
        "input_count": 2, "unique_count": 2, "cache_hits": 0, "cache_misses": 2,
    }
    second = evaluator.evaluate(["HIKLMN", "ACDEFG"])
    assert evaluator.last_cache_stats == {
        "input_count": 2, "unique_count": 2, "cache_hits": 2, "cache_misses": 0,
    }
    evaluator.evaluate([])
    assert evaluator.last_cache_stats["input_count"] == 0
    assert evaluator.last_cache_stats["cache_hits"] == 0
    evaluator.close()

    assert first.objectives.shape == (2, 2)
    assert np.allclose(first.objectives, [[0.5, -2.0], [1.5, -3.0]])
    assert np.all(second.feasible)
    assert predictor.calls == 1
    assert first.records[0]["hc50_um"] == 100.0
    assert first.records[0]["mic_um_by_species"]["EC"] == 1.0


def test_invalid_sequence_does_not_reach_property_predictor(monkeypatch):
    import stch_amp.sequence.sequence_constraints as constraints

    monkeypatch.setattr(
        constraints,
        "evaluate_sequence",
        lambda sequence, config: FakeConstraint(
            False,
            0.5,
            ("invalid",),
            {},
        ),
    )
    predictor = FakePropertyPredictor()
    evaluator = CandidateEvaluator(
        property_predictor=predictor,
        constraint_config={},
    )
    result = evaluator.evaluate(["AAAA"])
    evaluator.close()

    assert predictor.calls == 0
    assert result.objectives.tolist() == [[1000.5, 1000.5]]
    assert not result.feasible[0]


def test_cache_key_tracks_property_model_signature():
    first = CandidateEvaluator(
        property_predictor=FakePropertyPredictor("a"),
        constraint_config={},
    )
    second = CandidateEvaluator(
        property_predictor=FakePropertyPredictor("b"),
        constraint_config={},
    )
    try:
        assert first.evaluator_key != second.evaluator_key
        assert first.cache_key_payload["objective_count"] == 2
    finally:
        first.close()
        second.close()


def test_rank_correction_changes_cache_identity_and_candidate_records(monkeypatch):
    import stch_amp.sequence.sequence_constraints as constraints

    monkeypatch.setattr(
        constraints,
        "evaluate_sequence",
        lambda sequence, config: FakeConstraint(True, 0.0, (), {}),
    )
    first = CandidateEvaluator(
        property_predictor=FakePropertyPredictor(),
        constraint_config={},
        rank_corrector=FakeRankCorrector("first"),
    )
    second = CandidateEvaluator(
        property_predictor=FakePropertyPredictor(),
        constraint_config={},
        rank_corrector=FakeRankCorrector("second"),
    )
    try:
        result = first.evaluate(["ACDEFG"])
        assert result.records[0]["rank_corrected_F1"] == 0.25
        assert result.records[0]["rank_corrected_F2"] == 0.50
        assert result.objectives.tolist() == [[0.5, -2.0]]
        assert first.evaluator_key != second.evaluator_key
    finally:
        first.close()
        second.close()
