"""Small deterministic tests for the opt-in feedback selector."""
import numpy as np
import pandas as pd
import pytest

from stch_amp.generation.four_target_feedback import (
    FeedbackQuota, MIC_COLUMNS, four_target_distances, pareto_order,
    select_four_target_feedback,
)


def candidates(seed: int, count: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    alphabet = list("ACDEFGHIKLMNPQRSTVY")
    rows = []
    for _ in range(count):
        rows.append({"sequence": "".join(rng.choice(alphabet, 20)), "basic_feasible": True,
                     **{col: .8 for col in MIC_COLUMNS}, "robust_log10_hc50": 2.2,
                     "broad_log10_mic_uncertainty": .1, "mic_ood_penalty": .1,
                     "hc50_ood_penalty": .1})
    return pd.DataFrame(rows)


def test_exact_roles_history_and_external_columns_are_ignored() -> None:
    current, history = candidates(10, 30), candidates(11, 10)
    quota = FeedbackQuota(elite=2, pareto=6, historical=2, uniref=10)
    selected, metrics = select_four_target_feedback(current, history, quota=quota)
    assert metrics["ready_for_training"]
    assert selected.feedback_role.value_counts().to_dict() == {"pareto": 6, "balanced_elite": 2, "historical": 2}
    assert selected.sequence.is_unique
    current["rank_corrected_log10_hc50"] = -999
    current["external_hc50_um"] = 1e10
    other, _ = select_four_target_feedback(current.iloc[::-1], history.iloc[::-1], quota=quota)
    assert selected.sequence.tolist() == other.sequence.tolist()


def test_one_weak_species_blocks_elite_and_no_silent_topup() -> None:
    current = candidates(1, 30)
    current[MIC_COLUMNS[2]] = 2.0
    selected, metrics = select_four_target_feedback(current, current.head(0), quota=FeedbackQuota(2, 6, 2, 10))
    assert metrics["elite_selected"] == 0
    assert not metrics["ready_for_training"]
    assert metrics["bootstrap_no_history"]
    assert len(selected) == 8


def test_nonfinite_scores_rejected_and_pareto_layers() -> None:
    current = candidates(2, 2)
    current.loc[0, MIC_COLUMNS[0]] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        four_target_distances(current)
    values = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [0, 2, 0, 0]])
    assert pareto_order(values, ["a", "b", "c"]) == [1, 0, 2]
