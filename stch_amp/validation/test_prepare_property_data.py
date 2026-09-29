from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

import stch_amp.prepare_property_data as property_data
from stch_amp.prepare_property_data import (
    QMAPFile,
    build_esampmic_mic_data,
    build_property_data,
    download_qmap,
)


def _qmap_record(
    identifier: int,
    sequence: str,
    *,
    targets: Mapping[str, Sequence[float]] | None = None,
    hc50: Sequence[float] | None = None,
    nterminal: str | None = None,
    bonds: Sequence[Any] = (),
) -> dict[str, Any]:
    return {
        "id": identifier,
        "sequence": sequence,
        "smiles": [],
        "nterminal": nterminal,
        "cterminal": None,
        "bonds": list(bonds),
        "targets": dict(targets or {}),
        "hemolytic_hc50": list(hc50) if hc50 is not None else None,
    }


def _write_json(path: Path, value: Any) -> QMAPFile:
    payload = json.dumps(value, separators=(",", ":")).encode("utf-8")
    path.write_bytes(payload)
    return QMAPFile(path.name, hashlib.sha256(payload).hexdigest())


def _write_qmap_fixture(qmap_dir: Path) -> tuple[QMAPFile, ...]:
    qmap_dir.mkdir(parents=True)
    dbaasp = [
        _qmap_record(
            1,
            "AAAAA",
            targets={"Escherichia coli": [4.0, 16.0, 8.0]},
            hc50=[100.0, 200.0, 150.0],
        ),
        _qmap_record(
            2,
            "CCCCC",
            targets={"Staphylococcus aureus": [16.0, 64.0, 32.0]},
        ),
        _qmap_record(
            3,
            "ddddd",
            targets={"Escherichia coli": [1.0, 4.0, 2.0]},
        ),
        _qmap_record(
            4,
            "EEEEE",
            targets={"Escherichia coli": [1.0, 4.0, 2.0]},
            nterminal="ACT",
        ),
        _qmap_record(
            5,
            "FFFFF",
            targets={"Escherichia coli": [1.0, 4.0, 2.0]},
            bonds=[[1, 5, "DSB"]],
        ),
        _qmap_record(
            6,
            "GGGG",
            targets={"Escherichia coli": [1.0, 4.0, 2.0]},
        ),
    ]
    specs = [_write_json(qmap_dir / "dbaasp.json", dbaasp)]
    split_sequences = (
        ("AAAAA", "HHHHH"),
        ("CCCCC",),
        ("MMMMM",),
        ("NNNNN",),
        ("KKKKK",),
    )
    for index, sequences in enumerate(split_sequences):
        records = [
            _qmap_record(100 + index * 10 + offset, sequence)
            for offset, sequence in enumerate(sequences)
        ]
        records.append(_qmap_record(900 + index, "ppppp"))
        specs.append(
            _write_json(qmap_dir / f"benchmark_split_{index}.json", records)
        )
    return tuple(specs)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_build_esampmic_preserves_official_strain_splits(tmp_path):
    esampmic_dir = tmp_path / "esampmic"
    data_dir = esampmic_dir / "data"
    data_dir.mkdir(parents=True)
    sequences = iter(
        ("AAAAA", "CCCCC", "DDDDD", "EEEEE", "FFFFF", "GGGGG", "HHHHH", "IIIII", "KKKKK")
    )
    for alias in ("EC", "SA", "PA"):
        for role in ("train", "val", "test"):
            sequence = next(sequences)
            (data_dir / f"{alias}_X_{role}_40.csv").write_text(
                "ID,SEQUENCE,NEW-CONCENTRATION\n"
                f"{alias}_{role},{sequence},1.0\n",
                encoding="utf-8",
            )

    mic_path = tmp_path / "labels" / "mic.csv"
    split_path = tmp_path / "splits" / "mic.csv"
    report_path = tmp_path / "reports" / "mic.json"
    report = build_esampmic_mic_data(
        esampmic_dir=esampmic_dir,
        mic_output=mic_path,
        split_output=split_path,
        report_output=report_path,
    )

    mic_rows = _read_csv(mic_path)
    split_rows = _read_csv(split_path)
    assert len(mic_rows) == 9
    assert {row["Source"] for row in mic_rows} == {"esAMPMIC"}
    assert {float(row["MIC_uM"]) for row in mic_rows} == {10.0}
    assert {row["Role"] for row in split_rows} == {
        "train", "validation", "test",
    }
    assert report["rows_by_role"] == {
        "test": 3,
        "train": 3,
        "validation": 3,
    }


def test_build_uses_only_qmap_mic_and_creates_split_manifests(tmp_path):
    qmap_dir = tmp_path / "raw" / "qmap"
    specs = _write_qmap_fixture(qmap_dir)

    hemopi2_dir = tmp_path / "raw" / "hemopi2"
    hemopi2_dir.mkdir(parents=True)
    (hemopi2_dir / "cross_val_dataset.csv").write_text(
        "SEQUENCE,μM\nAAAAA,10\nKKKKK,50\n",
        encoding="utf-8",
    )
    (hemopi2_dir / "independent_dataset.csv").write_text(
        "SEQUENCE,μM\nLLLLL,200\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "processed"
    split_dir = tmp_path / "splits"
    report_path = tmp_path / "reports" / "property_data.json"
    conflicts_path = tmp_path / "reports" / "label_conflicts.csv"

    def identity_masker(
        sequences: Sequence[str],
        test_records: Sequence[Mapping[str, Any]],
        threshold: float,
        num_threads: int | None,
    ) -> Sequence[bool]:
        assert test_records
        assert threshold == pytest.approx(0.60)
        assert num_threads is None
        return [True] * len(sequences)

    report = build_property_data(
        qmap_dir=qmap_dir,
        hemopi2_dir=hemopi2_dir,
        mic_output=output_dir / "mic.csv",
        hc50_output=output_dir / "hc50.csv",
        split_output_dir=split_dir,
        report_output=report_path,
        conflicts_output=conflicts_path,
        identity_masker=identity_masker,
        file_specs=specs,
    )

    mic_rows = _read_csv(output_dir / "mic.csv")
    mic_by_key = {
        (row["Sequence"], row["Species"]): row for row in mic_rows
    }
    qmap_mic = mic_by_key[("AAAAA", "Escherichia coli")]
    assert float(qmap_mic["MIC_uM"]) == pytest.approx(8.0)
    assert qmap_mic["Source"] == "QMAP"
    assert len(mic_by_key) == len(mic_rows)
    assert {row["Source"] for row in mic_rows} == {"QMAP"}
    assert not {"ddddd", "EEEEE", "FFFFF", "GGGG"} & {
        row["Sequence"] for row in mic_rows
    }

    hc50_rows = _read_csv(output_dir / "hc50.csv")
    hc50_by_sequence = {row["Sequence"]: row for row in hc50_rows}
    assert float(hc50_by_sequence["AAAAA"]["HC50_uM"]) == pytest.approx(10.0)
    assert hc50_by_sequence["AAAAA"]["Source"] == "HemoPI2"
    assert "QMAP_HC50_uM" not in hc50_by_sequence["AAAAA"]
    assert hc50_by_sequence["AAAAA"]["DatasetRole"] == "development"
    assert hc50_by_sequence["LLLLL"]["DatasetRole"] == "test"
    assert {row["Source"] for row in hc50_rows} == {"HemoPI2"}
    assert float(hc50_by_sequence["KKKKK"]["HC50_uM"]) == pytest.approx(50.0)
    assert float(hc50_by_sequence["LLLLL"]["HC50_uM"]) == pytest.approx(200.0)
    assert len(hc50_by_sequence) == len(hc50_rows)

    conflicts = _read_csv(conflicts_path)
    assert conflicts == []

    split_zero = {
        row["Sequence"]: row["Role"]
        for row in _read_csv(split_dir / "qmap_split_0.csv")
    }
    assert split_zero["AAAAA"] == "test"
    assert split_zero["HHHHH"] == "test"
    assert split_zero["CCCCC"] == "development"
    assert all((split_dir / f"qmap_split_{index}.csv").is_file() for index in range(5))

    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report == report
    assert "not five cross-validation folds" in report["qmap"]["split_semantics"]
    assert report["mic"]["source"] == "QMAP/DBAASP only"
    assert report["mic"]["qmap_keys"] == 2
    assert report["hc50"]["source"] == "HemoPI2"
    assert report["hc50"]["output_rows"] == 3
    assert set(report["outputs"]) == {
        "mic_csv",
        "hc50_csv",
        "label_conflicts_csv",
        "qmap_split_0_csv",
        "qmap_split_1_csv",
        "qmap_split_2_csv",
        "qmap_split_3_csv",
        "qmap_split_4_csv",
    }
    assert report["mic"]["output_rows_by_species"] == {
        "Escherichia coli": 1,
        "Staphylococcus aureus": 1,
    }


class _FakeResponse:
    def __init__(self, payload: bytes):
        self.payload = payload
        self.offset = 0
        self.headers = {"Content-Length": str(len(payload))}

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self, size: int) -> bytes:
        chunk = self.payload[self.offset : self.offset + size]
        self.offset += len(chunk)
        return chunk


def test_download_is_atomic_checks_hash_and_refuses_overwrite(tmp_path, monkeypatch):
    payload = b"pinned qmap fixture"
    spec = QMAPFile("dbaasp.json", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(
        property_data,
        "urlopen",
        lambda request, timeout: _FakeResponse(payload),
    )

    report = download_qmap(
        tmp_path,
        timeout_seconds=2,
        max_bytes_per_file=1024,
        file_specs=(spec,),
    )

    assert (tmp_path / "dbaasp.json").read_bytes() == payload
    assert report["files"]["dbaasp.json"]["sha256"] == spec.sha256
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        download_qmap(tmp_path, file_specs=(spec,))


def test_download_checksum_failure_leaves_no_output(tmp_path, monkeypatch):
    payload = b"corrupted fixture"
    spec = QMAPFile("dbaasp.json", "0" * 64)
    monkeypatch.setattr(
        property_data,
        "urlopen",
        lambda request, timeout: _FakeResponse(payload),
    )

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        download_qmap(tmp_path, file_specs=(spec,))

    assert not (tmp_path / "dbaasp.json").exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_build_refuses_to_overwrite_before_processing(tmp_path):
    existing = tmp_path / "mic.csv"
    existing.write_text("owned by user\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        build_property_data(
            qmap_dir=tmp_path / "missing-qmap",
            hemopi2_dir=tmp_path / "missing-hemo",
            mic_output=existing,
            hc50_output=tmp_path / "hc50.csv",
            split_output_dir=tmp_path / "splits",
            report_output=tmp_path / "report.json",
            conflicts_output=tmp_path / "conflicts.csv",
            identity_masker=lambda sequences, records, threshold, threads: [],
        )


def test_official_identity_mask_reports_missing_dependency(monkeypatch):
    def missing_version(name: str) -> str:
        assert name == "qmap-benchmark"
        raise property_data.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(property_data.importlib.metadata, "version", missing_version)

    with pytest.raises(RuntimeError, match="qmap-benchmark==0.1.1"):
        property_data._official_identity_mask(
            ["AAAAA"],
            [_qmap_record(1, "CCCCC")],
            0.60,
            None,
        )


def test_repository_config_uses_pinned_qmap_and_split_zero():
    config_path = Path(property_data.__file__).parent / "configs" / "property_data.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert config["qmap"]["revision"] == property_data.QMAP_REVISION
    assert config["qmap"]["split_index"] == 0
    assert config["qmap"]["sha256"] == {
        spec.filename: spec.sha256 for spec in property_data.QMAP_FILES
    }
    assert config["inputs"] == {
        "qmap_dir": "data/property_predictor/qmap",
        "hemopi2_dir": "data/property_predictor/hemopi2",
        "esampmic_dir": "data/property_predictor/esampmic",
    }
