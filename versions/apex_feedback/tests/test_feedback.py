"""Feedback invariants, independent of external assets and wet-lab measurements."""

import numpy as np
import pandas as pd
import pytest

from amp_iterative_gen.generation.apex_selection import (
    MIC_COLUMNS, TARGET_COLUMNS, align_predictions, fit_scale, rank_candidates,
    sample_history, valid_sequence,
)
from amp_iterative_gen.generation.pipeline import apex_shards, visible_gpu_ids


SETTINGS = {
    "weights": [0.4, 0.4, 0.2], "smooth_temperature": 0.1,
    "quantiles": [0.1, 0.9], "minimum_log_scale": 0.1,
}


def predictions() -> pd.DataFrame:
    result = pd.DataFrame({"sequence": ["ACDEFG", "KLMNPQ"]})
    for index, column in enumerate(MIC_COLUMNS):
        result[column] = [index + 1.0, 2 * (index + 1.0)]
    return result


def test_alignment_worst_strain_and_original_labels() -> None:
    inputs = pd.DataFrame({"sequence": ["KLMNPQ", "ACDEFG"], "tchebycheff_preference_index": [4, 0]})
    result = align_predictions(inputs, predictions())
    assert result.sequence.tolist() == ["KLMNPQ", "ACDEFG"]
    assert result.tchebycheff_preference_index.tolist() == [4, 0]
    np.testing.assert_array_equal(result[list(TARGET_COLUMNS)].to_numpy(), [[8, 18, 14], [4, 9, 7]])


@pytest.mark.parametrize("problem", ["missing", "duplicate", "nonfinite", "zero", "missing_strain"])
def test_invalid_prediction_is_never_silently_used(problem: str) -> None:
    inputs = pd.DataFrame({"sequence": ["ACDEFG", "KLMNPQ"]})
    frame = predictions()
    if problem == "missing":
        frame = frame.iloc[:1]
    elif problem == "duplicate":
        frame.loc[1, "sequence"] = frame.loc[0, "sequence"]
    elif problem == "nonfinite":
        frame.loc[0, MIC_COLUMNS[0]] = np.nan
    elif problem == "zero":
        frame.loc[0, MIC_COLUMNS[0]] = 0
    else:
        frame = frame.drop(columns=[MIC_COLUMNS[-1]])
    with pytest.raises((ValueError, KeyError)):
        align_predictions(inputs, frame)


def test_dominating_candidate_has_lower_score_and_ignores_hc50() -> None:
    frame = pd.DataFrame({"sequence": ["AAAA", "CCCC"], "HC50": [1, 10000]})
    for column in TARGET_COLUMNS:
        frame[column] = [1.0, 10.0]
    ranked = rank_candidates(frame, SETTINGS, fit_scale(frame, SETTINGS))
    assert ranked.sequence.tolist() == ["AAAA", "CCCC"]
    assert ranked.apex_stch_score.iloc[0] < ranked.apex_stch_score.iloc[1]
    swapped = frame.assign(HC50=[10000, 1])
    np.testing.assert_array_equal(
        ranked.apex_stch_score,
        rank_candidates(swapped, SETTINGS, fit_scale(swapped, SETTINGS)).apex_stch_score,
    )


def test_constant_objective_and_ties_are_deterministic() -> None:
    frame = pd.DataFrame({"sequence": ["CCCC", "AAAA"], **{column: [10, 10] for column in TARGET_COLUMNS}})
    scale = fit_scale(frame, SETTINGS)
    ranked = rank_candidates(frame, SETTINGS, scale)
    assert ranked.sequence.tolist() == ["AAAA", "CCCC"]
    assert np.isfinite(ranked.apex_stch_score).all()
    assert scale["width"] == [0.1, 0.1, 0.1]


def test_history_excludes_current_and_preserves_provenance() -> None:
    archive = pd.DataFrame({"sequence": ["AAAA", "CCCC", "DDDD"], "source_cycle": [0, 1, 0], "tchebycheff_preference_index": [0, 4, 2]})
    current = pd.DataFrame({"sequence": ["CCCC"]})
    sampled = sample_history(archive, current, count=1000, seed=23)
    assert set(sampled.sequence) == {"AAAA", "DDDD"}
    assert dict(zip(sampled.sequence, sampled.tchebycheff_preference_index)) == {"AAAA": 0, "DDDD": 2}
    pd.testing.assert_frame_equal(sampled, sample_history(archive, current, count=1000, seed=23))


@pytest.mark.parametrize("sequence,expected", [("A", True), ("A" * 40, True), ("A" * 41, False), ("acde", False), ("ACX", False), ("", False), (" ACDE", False)])
def test_only_canonical_length_checks(sequence: str, expected: bool) -> None:
    # Low complexity and short lengths are not covert feedback filters.
    assert valid_sequence(sequence, 40) == expected


def test_training_counts_and_preference_sampling() -> None:
    from amp_iterative_gen.vae.vae_update import (
        VAEUpdateConfig, _sample_candidate_pool, _training_source_counts,
    )
    config = VAEUpdateConfig(min_training_size=4000)
    first = _training_source_counts(1000, 0, config)
    assert (first.current, first.historical, first.replay) == (2000, 0, 2000)
    normal = _training_source_counts(1000, 1000, config)
    assert (normal.current, normal.historical, normal.replay) == (1000, 1000, 2000)
    short = _training_source_counts(1000, 300, config)
    assert (short.current, short.historical, short.replay) == (1700, 300, 2000)
    sequences = ["AAAA", "CCCC", "DDDD"]
    sampled, preferences = _sample_candidate_pool(sequences, np.array([0, 0, 4]), 3, np.random.default_rng(23), include_all=True)
    assert dict(zip(sampled, preferences)) == {"AAAA": 0, "CCCC": 0, "DDDD": 4}


def test_visible_gpu_ids_and_apex_sharding_follow_user_order() -> None:
    assert visible_gpu_ids("3,1,0,2") == ("3", "1", "0", "2")
    frame = pd.DataFrame({"sequence": [f"SEQ{i}" for i in range(10)]})
    shards = apex_shards(frame, ("3", "1", "0", "2"))
    assert [len(shard) for shard in shards] == [3, 3, 2, 2]
    assert pd.concat(shards, ignore_index=True).sequence.tolist() == frame.sequence.tolist()


@pytest.mark.parametrize("value", [None, "", ",", "0,0", "  ,  "])
def test_invalid_visible_gpu_configuration_is_rejected(value: str | None) -> None:
    with pytest.raises(ValueError):
        visible_gpu_ids(value)
