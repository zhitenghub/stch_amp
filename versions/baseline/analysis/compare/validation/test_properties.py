from __future__ import annotations

import math

import pytest

from ..evaluation.properties import calculate_properties, peptide_charge


def test_single_alanine_has_expected_basic_descriptors() -> None:
    properties = calculate_properties("A")

    assert properties.length == 1
    assert properties.molecular_weight_da == pytest.approx(89.09408)
    assert properties.hydrophobicity_eisenberg == pytest.approx(0.62)
    assert properties.hydrophobic_moment_eisenberg == pytest.approx(0.62)
    assert 0.0 <= properties.isoelectric_point <= 14.0
    assert math.isfinite(properties.charge_ph7)


def test_charge_model_orders_basic_and_acidic_peptides() -> None:
    assert peptide_charge("KKKK", 7.0) > peptide_charge("DDDD", 7.0)


def test_noncanonical_sequence_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-canonical"):
        calculate_properties("ABZ")

