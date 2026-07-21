from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amp_iterative_gen.nsga2.candidate_evaluator import CandidateEvaluator


@dataclass
class FakeConstraint:
    feasible: bool
    violation: float
    reasons: tuple[str, ...]
    metrics: dict[str, float]


class FakeMIC:
    def predict(self, sequences):
        count = len(sequences)
        pmic = np.tile(np.arange(6, dtype=float), (count, 1))
        return {
            "species_order": ("EC", "EF", "ES", "KP", "PA", "SA"),
            "pMIC_by_species": pmic,
            "broad_score": np.full(count, 2.0),
            "F1": np.full(count, -2.0),
        }


class SignedFakeMIC(FakeMIC):
    def __init__(self, version):
        self.cache_signature = {"model_sha256": version}


class FakeHemo:
    def predict(self, sequences):
        class Result:
            pass

        result = Result()
        result.hc50_um = np.full(len(sequences), 100.0)
        result.f2 = np.full(len(sequences), -2.0)
        return result


class FakeSol:
    def predict(self, sequences):
        return {
            "p_soluble": np.full(len(sequences), 0.8),
            "f3": np.full(len(sequences), 0.2),
            "in_domain": np.ones(len(sequences), dtype=bool),
        }


class FakeToxin:
    threshold = 0.38

    def __init__(self):
        self.calls = 0

    def predict(self, sequences):
        self.calls += 1

        class Result:
            pass

        result = Result()
        result.score = np.full(len(sequences), 0.1)
        result.toxic = np.zeros(len(sequences), dtype=bool)
        return result


def test_three_objectives_and_cache(monkeypatch, tmp_path):
    def fake_constraint(sequence, config):
        return FakeConstraint(True, 0.0, (), {"length": len(sequence)})

    import amp_iterative_gen.sequence.sequence_constraints as constraints

    monkeypatch.setattr(constraints, "evaluate_sequence", fake_constraint)
    toxin = FakeToxin()
    evaluator = CandidateEvaluator(
        mic_predictor=FakeMIC(),
        hemopi2_predictor=FakeHemo(),
        solrnn_predictor=FakeSol(),
        toxinpred3_predictor=toxin,
        constraint_config={},
        cache_path=tmp_path / "cache.sqlite",
    )
    first = evaluator.evaluate(["ACDEFGHIKLMNPQRSTVW", "ACDEFGHIKLMNPQRSTVW"])
    second = evaluator.evaluate(["ACDEFGHIKLMNPQRSTVW"])
    assert first.objectives.shape == (2, 3)
    assert np.allclose(first.objectives[0], [-2.0, -2.0, 0.2])
    assert first.feasible.all()
    assert second.records[0]["pmic_by_species"]["EC"] == 0.0
    assert toxin.calls == 1
    evaluator.close()


def test_calibration_properties_use_three_predictors_without_toxicity_filter():
    toxin = FakeToxin()
    evaluator = CandidateEvaluator(
        mic_predictor=FakeMIC(),
        hemopi2_predictor=FakeHemo(),
        solrnn_predictor=FakeSol(),
        toxinpred3_predictor=toxin,
        constraint_config={},
    )
    try:
        records = evaluator.predict_property_records(
            ["ACDEFGHIK", "LMNPQRSTV"]
        )
    finally:
        evaluator.close()

    assert toxin.calls == 0
    assert len(records) == 2
    assert records[0] == {
        "broad_activity_score": 2.0,
        "broad_mic_score": 2.0,
        "hc50_um": 100.0,
        "p_soluble": 0.8,
        "solrnn_in_domain": True,
    }


def test_cache_key_tracks_predictor_artifacts_and_objective_sentinel():
    shared = {
        "hemopi2_predictor": FakeHemo(),
        "solrnn_predictor": FakeSol(),
        "toxinpred3_predictor": FakeToxin(),
        "constraint_config": {},
    }
    first = CandidateEvaluator(mic_predictor=SignedFakeMIC("a"), **shared)
    second = CandidateEvaluator(mic_predictor=SignedFakeMIC("b"), **shared)
    third = CandidateEvaluator(
        mic_predictor=SignedFakeMIC("a"), infeasible_objective=999.0, **shared
    )
    try:
        assert first.evaluator_key != second.evaluator_key
        assert first.evaluator_key != third.evaluator_key
    finally:
        first.close()
        second.close()
        third.close()
