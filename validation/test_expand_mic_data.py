from __future__ import annotations

import csv

from amp_iterative_gen.validation.expand_mic_data import (
    OUTPUT_COLUMNS,
    Measurement,
    _write_species_table,
)


def test_species_table_keeps_only_compact_columns(tmp_path):
    path = tmp_path / "EF.csv"
    path.write_text(
        "ID,DBAASP_ID,Sequence,Activity,Source,SourceRecordID,"
        "TargetSpecies,MIC_uM,RetrievedDate\n"
        "EF_0,16,ACDEFG,-1.0,DBAASP_snapshot,DBAASP_16,"
        "Enterococcus faecium,10.0,legacy_snapshot\n",
        encoding="utf-8",
    )

    report = _write_species_table(
        path,
        code="EF",
        target_species="Enterococcus faecium",
        new_measurements=[
            Measurement(
                sequence="RRWWRR",
                mic_um=2.0,
                source="DRAMP_3.0",
                database_id="DRAMP:DRAMP00001",
            )
        ],
    )

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        handle.seek(0)
        header = tuple(next(csv.reader(handle)))
    assert header == OUTPUT_COLUMNS
    assert len(rows) == 2
    assert rows[0] == {
        "ID": "EF_0",
        "Database_ID": "DBAASP:16",
        "Sequence": "ACDEFG",
        "Activity": "-1",
        "Source": "DBAASP_snapshot",
    }
    assert rows[1]["Database_ID"] == "DRAMP:DRAMP00001"
    assert report["rows_before"] == 1
    assert report["rows_added"] == 1
