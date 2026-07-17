from __future__ import annotations

from amp_iterative_gen.validation.audit_uniref import audit_uniref


def test_audit_uniref_reports_invalid_and_length_statistics(tmp_path):
    table = tmp_path / "uniref.csv"
    table.write_text(
        "sequence\nACDEFGHIKLM\nACDEFGHIKLMNPQRSTVWY\nAXXX\n\n",
        encoding="utf-8",
    )
    report = audit_uniref(table, sample_size=10)
    assert report["rows"] == 3
    assert report["valid_standard_sequences"] == 2
    assert report["invalid_sequences"] == 1
    assert report["length"]["minimum"] == 11
    assert report["sample"]["unique_fraction"] == 1.0
