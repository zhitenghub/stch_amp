from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import stch_amp.prepare_property_data as property_data
from stch_amp.prepare_property_data import (
    QMAPFile,
    build_property_data,
    download_qmap,
)


def _write_json(path: Path, value: Any) -> QMAPFile:
    payload = json.dumps(value, separators=(",", ":")).encode("utf-8")
    path.write_bytes(payload)
    return QMAPFile(path.name, hashlib.sha256(payload).hexdigest())


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture
def property_inputs(tmp_path):
    spec = _write_json(tmp_path / "dbaasp.json", [])
    data_dir = tmp_path / "esampmic" / "data"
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
    hemopi2 = tmp_path / "hemopi2"
    hemopi2.mkdir()
    (hemopi2 / "cross_val_dataset.csv").write_text("SEQUENCE,μM\nAAAAA,10\nKKKKK,50\n")
    (hemopi2 / "independent_dataset.csv").write_text("SEQUENCE,μM\nLLLLL,200\n")
    return {
        "dbaasp_path": tmp_path / "dbaasp.json", "file_specs": (spec,),
        "hemopi2_dir": hemopi2, "esampmic_dir": data_dir.parent,
        "mic_output": tmp_path / "labels" / "mic.csv",
        "hc50_output": tmp_path / "labels" / "hc50.csv",
        "split_output": tmp_path / "labels" / "mic_official_split.csv",
        "report_output": tmp_path / "property_data.json",
    }


def test_build_preserves_official_mic_splits_and_writes_one_report(property_inputs):
    # MIC still has a 40-residue model domain when the shared limit is 60.
    source = property_inputs["esampmic_dir"] / "data/EC_X_train_40.csv"
    with source.open("a") as handle:
        handle.write("long," + "A" * 41 + ",1.0\n")
    report = build_property_data(**property_inputs)
    mic_rows = _read_csv(property_inputs["mic_output"])
    split_rows = _read_csv(property_inputs["split_output"])
    assert len(mic_rows) == 9
    assert {row["Source"] for row in mic_rows} == {"esAMPMIC"}
    assert {float(row["MIC_uM"]) for row in mic_rows} == {10.0}
    assert {row["Role"] for row in split_rows} == {"train", "validation", "test"}
    assert report["mic"]["rows_by_role"] == {"test": 3, "train": 3, "validation": 3}
    assert report["mic"]["excluded_outside_model_support"] == 1
    assert len(report["mic"]["files"]) == 9
    assert len(report["hc50"]["local_input"]["files"]) == 2
    assert set(report["outputs"]) == {"mic_csv", "hc50_csv", "mic_split_manifest"}
    assert report["composition_reference"]["sha256"] == property_inputs["file_specs"][0].sha256
    for artifact, field in (("mic_csv", "mic_output"), ("hc50_csv", "hc50_output"), ("mic_split_manifest", "split_output")):
        payload = property_inputs[field].read_bytes()
        assert report["outputs"][artifact] == {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    assert json.loads(property_inputs["report_output"].read_text()) == report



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


def test_build_hc50_preserves_hemopi2_labels_and_official_membership(property_inputs):
    report = build_property_data(**property_inputs)
    rows = {row["Sequence"]: row for row in _read_csv(property_inputs["hc50_output"])}
    assert set(rows) == {"AAAAA", "KKKKK", "LLLLL"}
    assert {sequence: float(row["HC50_uM"]) for sequence, row in rows.items()} == pytest.approx({
        "AAAAA": 10.0, "KKKKK": 50.0, "LLLLL": 200.0,
    })
    assert {row["Source"] for row in rows.values()} == {"HemoPI2"}
    assert rows["AAAAA"]["DatasetRole"] == rows["KKKKK"]["DatasetRole"] == "development"
    assert rows["LLLLL"]["DatasetRole"] == "test"
    assert report["hc50"]["output_rows"] == 3


@pytest.mark.parametrize("invalid_source", ["hemopi2", "esampmic"])
def test_invalid_input_leaves_all_combined_outputs_unpublished(property_inputs, invalid_source):
    if invalid_source == "hemopi2":
        path = property_inputs["hemopi2_dir"] / "independent_dataset.csv"
        path.write_text("SEQUENCE,μM\nLLLLL,-1\n")
    else:
        path = property_inputs["esampmic_dir"] / "data/EC_X_train_40.csv"
        path.write_text("ID,SEQUENCE,NEW-CONCENTRATION\nEC_bad,AAAAA,nan\n")
    with pytest.raises(ValueError):
        build_property_data(**property_inputs)
    for key in ("mic_output", "hc50_output", "split_output", "report_output"):
        assert not property_inputs[key].exists()


def test_download_cli_verifies_existing_reference_without_redownloading(tmp_path, monkeypatch):
    payload = b"pinned fixture"
    names = ["dbaasp.json"]
    specs = tuple(QMAPFile(name, hashlib.sha256(payload).hexdigest()) for name in names)
    monkeypatch.setattr(property_data, "QMAP_FILES", specs)
    calls = []
    def response(request, timeout):
        calls.append(request.full_url)
        return _FakeResponse(payload)
    monkeypatch.setattr(property_data, "urlopen", response)
    template = Path(property_data.__file__).parent / "configs/property_data.json"
    config = json.loads(template.read_text())
    config["project_root"] = str(tmp_path)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    first = property_data._run_download(path)
    assert set(first["files"]) == {"dbaasp.json"}
    assert len(calls) == 1
    second = property_data._run_download(path)
    assert second["files"]["dbaasp.json"]["sha256"] == specs[0].sha256
    assert len(calls) == 1
    reference = tmp_path / config["inputs"]["dbaasp_path"]
    reference.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        property_data._run_download(path)
    assert len(calls) == 1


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


@pytest.mark.parametrize("existing_output", ["mic_output", "hc50_output", "split_output", "report_output"])
def test_build_refuses_to_overwrite_before_processing(property_inputs, existing_output):
    existing = property_inputs[existing_output]
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_text("owned by user\n", encoding="utf-8")
    property_inputs["dbaasp_path"] = existing.parent / "missing" / "dbaasp.json"
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        build_property_data(**property_inputs)
    assert existing.read_text() == "owned by user\n"


def test_qmap_pins_have_one_definition_in_code():
    config_path = Path(property_data.__file__).parent / "configs" / "property_data.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))

    assert "qmap" not in config
    assert not {"split_dir", "conflicts_csv", "esampmic_report_json"} & config["outputs"].keys()
    assert len(property_data.QMAP_FILES) == 1
    assert property_data.QMAP_FILES[0].filename == "dbaasp.json"
    assert all(len(spec.sha256) == 64 and property_data.QMAP_REVISION in spec.url
               for spec in property_data.QMAP_FILES)
    assert config["inputs"] == {
        "dbaasp_path": "data/dbaasp.json",
        "hemopi2_dir": "data/property_predictor/hemopi2",
        "esampmic_dir": "data/property_predictor/esampmic",
    }
