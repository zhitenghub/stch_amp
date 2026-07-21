from __future__ import annotations

from amp_iterative_gen.train import exact_sequence_group_split


def test_pretraining_split_keeps_exact_duplicates_together_and_is_repeatable():
    sequences = ["ACDE", "FGHI", "ACDE", "KLMN", "PQRS", "TVWY"]

    first = exact_sequence_group_split(
        sequences,
        validation_fraction=0.3,
        seed=17,
    )
    repeated = exact_sequence_group_split(
        sequences,
        validation_fraction=0.3,
        seed=17,
    )

    assert first == repeated
    training, validation = first
    assert set(training).isdisjoint(validation)
    assert training.count("ACDE") in (0, 2)
    assert validation.count("ACDE") in (0, 2)
