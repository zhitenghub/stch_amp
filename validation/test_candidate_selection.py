from __future__ import annotations

import numpy as np
import pytest

from amp_iterative_gen.generation.candidate_selection import (
    CandidateArchive,
    CandidateGenerationConfig,
    CandidatePool,
    select_candidates,
)
from amp_iterative_gen.generation.candidate_quality import CandidateQualityConfig
from amp_iterative_gen.vae.tchebycheff import TchebycheffConfig


PREFERENCES = (
    (0.20, 0.80),
    (0.35, 0.65),
    (0.50, 0.50),
    (0.65, 0.35),
    (0.80, 0.20),
)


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


@pytest.mark.parametrize(
    "overrides",
    [
        {"proposal_batch_size": 0},
        {"guidance_batch_size": 0},
        {"target_selected": 0},
        {"max_proposals": 9, "target_selected": 10},
        {"diversity_identity_threshold": -0.1},
        {"diversity_identity_threshold": 1.1},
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
