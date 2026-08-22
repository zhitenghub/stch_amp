from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from amp_iterative_gen.prepare_data import (
    build_short_peptide_data,
    download_ampsphere,
)


def _read_sequences(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["sequence"]
        return [row["sequence"] for row in reader]


def test_build_short_peptide_data_filters_and_deduplicates_tsv(tmp_path):
    uniref = tmp_path / "uniref.csv"
    uniref.write_text(
        "sequence\n"
        "ACDEFGHIKLM\n"
        "ACDEFGHIKLM\n"
        "ACDEFGHIKL\n"
        "ACDEFGHIKLMNPQRSTVW\n"
        "ACDEFGHIKLX\n",
        encoding="utf-8",
    )
    ampsphere = tmp_path / "ampsphere.tsv"
    ampsphere.write_text(
        "accession\tSequence\tfamily\n"
        "AMP1\tACDEFGHIKLM\tF1\n"
        "AMP2\tRRRRRRRRRRR\tF2\n"
        "AMP3\trrrrrrrrrrr\tF2\n"
        "AMP4\tAAAAAAAAAAAAAAAAAAAA\tF3\n"
        "AMP5\tACDEFGHIKLB\tF4\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "pretraining"

    metadata = build_short_peptide_data(
        uniref_path=uniref,
        ampsphere_path=ampsphere,
        output_dir=output_dir,
        ampsphere_sequence_column="sequence",
        seed=17,
    )

    ampsphere_sequences = set(_read_sequences(output_dir / "ampsphere_short.csv"))
    combined_sequences = set(_read_sequences(output_dir / "short_peptides.csv"))
    assert ampsphere_sequences == {
        "ACDEFGHIKLM",
        "RRRRRRRRRRR",
        "AAAAAAAAAAAAAAAAAAAA",
    }
    assert combined_sequences == {
        "ACDEFGHIKL",
        "ACDEFGHIKLM",
        "ACDEFGHIKLMNPQRSTVW",
        "RRRRRRRRRRR",
        "AAAAAAAAAAAAAAAAAAAA",
    }
    assert metadata["sources"]["uniref"]["stats"]["duplicate_records"] == 1
    assert metadata["sources"]["ampsphere"]["stats"]["duplicate_records"] == 1
    assert metadata["combined"]["cross_source_overlap"] == 1
    assert metadata["combined"]["unique_sequences"] == 5
    assert metadata["filters"]["minimum_length"] == 1
    assert metadata["filters"]["maximum_length"] == 40

    saved_metadata = json.loads(
        (output_dir / "short_peptides.json").read_text(encoding="utf-8")
    )
    assert saved_metadata == metadata
    assert (
        metadata["outputs"]["short_peptides"]["sha256"]
        == hashlib.sha256(
            (output_dir / "short_peptides.csv").read_bytes()
        ).hexdigest()
    )


def test_build_reads_gzip_fasta_and_is_seed_reproducible(tmp_path):
    uniref = tmp_path / "uniref.csv"
    uniref.write_text(
        "sequence\nACDEFGHIKLM\nMNPQRSTVWYA\n",
        encoding="utf-8",
    )
    ampsphere = tmp_path / "AMPSphere.faa.gz"
    with gzip.open(ampsphere, "wt", encoding="utf-8") as handle:
        handle.write(
            ">AMP1\nRRRRRRRRRRR\n"
            ">AMP2\nVVVVVVVVVVVV\n"
            ">AMP3\nRRRRRRRRRRR\n"
        )

    first = tmp_path / "first"
    second = tmp_path / "second"
    build_short_peptide_data(
        uniref_path=uniref,
        ampsphere_path=ampsphere,
        output_dir=first,
        seed=23,
    )
    build_short_peptide_data(
        uniref_path=uniref,
        ampsphere_path=ampsphere,
        output_dir=second,
        seed=23,
    )

    assert (first / "ampsphere_short.csv").read_bytes() == (
        second / "ampsphere_short.csv"
    ).read_bytes()
    assert (first / "short_peptides.csv").read_bytes() == (
        second / "short_peptides.csv"
    ).read_bytes()
    metadata = json.loads((first / "short_peptides.json").read_text(encoding="utf-8"))
    assert metadata["sources"]["ampsphere"]["stats"]["unique_sequences"] == 2


def test_missing_ampsphere_reports_explicit_download_command(tmp_path):
    uniref = tmp_path / "uniref.csv"
    uniref.write_text("sequence\nACDEFGHIKLM\n", encoding="utf-8")
    missing = tmp_path / "missing.faa.gz"

    with pytest.raises(FileNotFoundError) as error:
        build_short_peptide_data(
            uniref_path=uniref,
            ampsphere_path=missing,
            output_dir=tmp_path / "output",
        )

    message = str(error.value)
    assert str(missing) in message
    assert "download-ampsphere" in message
    assert "--output" in message


def test_download_checks_hash_and_refuses_overwrite(tmp_path):
    source = tmp_path / "source.faa.gz"
    payload = b"pinned AMPSphere test asset"
    source.write_bytes(payload)
    output = tmp_path / "downloaded.faa.gz"

    report = download_ampsphere(
        output,
        url=source.as_uri(),
        expected_md5=hashlib.md5(payload, usedforsecurity=False).hexdigest(),
        timeout_seconds=2,
        max_bytes=1024,
    )

    assert output.read_bytes() == payload
    assert report["bytes"] == len(payload)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        download_ampsphere(
            output,
            url=source.as_uri(),
            expected_md5=report["md5"],
        )
