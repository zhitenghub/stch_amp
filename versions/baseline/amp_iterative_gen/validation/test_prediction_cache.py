from __future__ import annotations

from amp_iterative_gen.generation.prediction_cache import PredictionCache


def test_prediction_cache_is_versioned_and_persistent(tmp_path):
    path = tmp_path / "predictions.sqlite"
    with PredictionCache(path) as cache:
        cache.set_many("v1", {"AAAA": {"f1": 1.0}, "RRRR": {"f1": 2.0}})
        assert cache.get_many("v1", ["AAAA", "missing"]) == {"AAAA": {"f1": 1.0}}
        assert cache.get_many("v2", ["AAAA"]) == {}

    with PredictionCache(path) as cache:
        assert cache.get_many("v1", ["RRRR"]) == {"RRRR": {"f1": 2.0}}
