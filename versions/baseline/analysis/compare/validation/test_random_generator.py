from __future__ import annotations

from ..methods.random_peptide.generator.generate import generate_random_sequences


def test_random_generation_is_reproducible_and_in_range() -> None:
    arguments = {
        "count": 20,
        "min_length": 11,
        "max_length": 19,
        "alphabet": "ACDEFGHIKLMNPQRSTVWY",
        "seed": 2025,
    }

    first = generate_random_sequences(**arguments)
    second = generate_random_sequences(**arguments)

    assert first == second
    assert len(first) == 20
    assert all(11 <= len(sequence) <= 19 for sequence in first)
    assert all(set(sequence) <= set(arguments["alphabet"]) for sequence in first)
