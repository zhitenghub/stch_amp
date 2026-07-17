from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from amp_iterative_gen.predictors.hemopi2 import (
    DEFAULT_HEMOPI2_DIR,
    HemoPI2AssetsError,
    HemoPI2Predictor,
    InvalidPeptideSequenceError,
)
from amp_iterative_gen.predictors.toxinpred3 import (
    DEFAULT_TOXINPRED3_DIR,
    ToxinPred3AssetsError,
    ToxinPred3InvalidSequenceError,
    ToxinPred3Predictor,
)


FAKE_HEMOPI2 = r'''#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("-i", required=True)
parser.add_argument("-j")
parser.add_argument("-d")
parser.add_argument("-wd", required=True)
args = parser.parse_args()

ids = []
sequences = []
for line in Path(args.i).read_text().splitlines():
    if line.startswith(">"):
        ids.append(line[1:])
    elif line:
        sequences.append(line)

log = os.environ.get("FAKE_PREDICTOR_LOG")
if log:
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(str(Path.cwd()) + "\n")

output = Path(args.wd) / "final_output.csv"
with output.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow(["SeqID", "Sequence", "HC50(μM)", "Prediction"])
    for identifier, sequence in reversed(list(zip(ids, sequences))):
        value = float(int(identifier.rsplit("_", 1)[-1]) + 100)
        writer.writerow([identifier, sequence, value, "Non-Hemolytic"])
'''


FAKE_TOXINPRED3 = r'''#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("-i", required=True)
parser.add_argument("-o", required=True)
parser.add_argument("-t", type=float, required=True)
parser.add_argument("-m", type=int, required=True)
parser.add_argument("-d")
args = parser.parse_args()

ids = []
sequences = []
for line in Path(args.i).read_text().splitlines():
    if line.startswith(">"):
        ids.append(line[1:])
    elif line:
        sequences.append(line)

if len(ids) == 1:
    raise SystemExit("upstream single-row np.loadtxt failure")

log = os.environ.get("FAKE_PREDICTOR_LOG")
if log:
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(str(Path.cwd()) + "\n")

id_column = "ID" if args.m == 1 else "Subject"
score_column = "ML Score" if args.m == 1 else "Hybrid Score"
with Path(args.o).open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow([id_column, "Sequence", score_column, "Prediction"])
    for identifier, sequence in reversed(list(zip(ids, sequences))):
        score = 0.2 if int(identifier.split("_")[1]) % 2 == 0 else 0.8
        writer.writerow(
            [identifier, sequence, score, "Toxin" if score > args.t else "Non-Toxin"]
        )
'''


def _make_fake_hemopi2(directory: Path) -> Path:
    directory.mkdir()
    (directory / "Model" / "Data").mkdir(parents=True)
    (directory / "Model" / "HemoPI2_reg.sav").write_bytes(b"model")
    (directory / "Model" / "composition_calculate_hemopi2_2.py").write_text("# fake\n")
    (directory / "Model" / "Data" / "PhysicoChemical.csv").write_text("fake\n")
    script = directory / "hemopi2_regression.py"
    script.write_text(FAKE_HEMOPI2, encoding="utf-8")
    return directory


def _make_fake_toxinpred3(directory: Path) -> Path:
    directory.mkdir()
    (directory / "model").mkdir()
    (directory / "model" / "toxinpred3.0_model.pkl").write_bytes(b"model")
    (directory / "merci").mkdir()
    (directory / "merci" / "MERCI_motif_locator.pl").write_text("# fake\n")
    (directory / "motifs").mkdir()
    (directory / "motifs" / "pos_motif.txt").write_text("fake\n")
    (directory / "motifs" / "neg_motif.txt").write_text("fake\n")
    script = directory / "toxinpred3.py"
    script.write_text(FAKE_TOXINPRED3, encoding="utf-8")
    return directory


def test_official_assets_are_present() -> None:
    HemoPI2Predictor(
        DEFAULT_HEMOPI2_DIR,
        python_executable=sys.executable,
        validate_runtime=False,
    ).validate_assets()
    ToxinPred3Predictor(
        DEFAULT_TOXINPRED3_DIR,
        python_executable=sys.executable,
        validate_runtime=False,
    ).validate_assets()


def test_missing_assets_fail_fast(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(HemoPI2AssetsError, match="Missing HemoPI2 assets"):
        HemoPI2Predictor(
            missing, python_executable=sys.executable, validate_runtime=False
        )
    with pytest.raises(ToxinPred3AssetsError, match="Missing ToxinPred3 assets"):
        ToxinPred3Predictor(
            missing,
            python_executable=sys.executable,
            model=1,
            validate_runtime=False,
        )


def test_hemopi2_batching_order_objective_and_temp_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool_dir = _make_fake_hemopi2(tmp_path / "fake_hemopi2")
    log_path = tmp_path / "hemopi2_workdirs.log"
    monkeypatch.setenv("FAKE_PREDICTOR_LOG", str(log_path))
    predictor = HemoPI2Predictor(
        tool_dir,
        python_executable=sys.executable,
        batch_size=2,
        temp_root=tmp_path,
        validate_runtime=False,
    )
    sequences = ["ACDEFGHI", "KLMNPQRS", "TVWYACDE"]
    result = predictor.predict(sequences)

    assert result["sequences"] == tuple(sequences)
    np.testing.assert_allclose(result["hc50_um"], [100.0, 101.0, 102.0])
    np.testing.assert_allclose(result["f2"], -np.log10([100.0, 101.0, 102.0]))
    workdirs = log_path.read_text().splitlines()
    assert len(workdirs) == 2
    assert len(set(workdirs)) == 2
    assert all(not Path(path).exists() for path in workdirs)


def test_toxinpred3_batching_order_and_temp_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool_dir = _make_fake_toxinpred3(tmp_path / "fake_toxinpred3")
    log_path = tmp_path / "toxin_workdirs.log"
    monkeypatch.setenv("FAKE_PREDICTOR_LOG", str(log_path))
    predictor = ToxinPred3Predictor(
        tool_dir,
        python_executable=sys.executable,
        model=2,
        threshold=0.38,
        batch_size=2,
        temp_root=tmp_path,
        validate_runtime=False,
    )
    sequences = ["ACDEFGHI", "KLMNPQRS", "TVWYACDE"]
    result = predictor.predict(sequences)

    assert result["sequences"] == tuple(sequences)
    np.testing.assert_allclose(result["score"], [0.2, 0.8, 0.2])
    np.testing.assert_array_equal(result["toxic"], [False, True, False])
    workdirs = log_path.read_text().splitlines()
    assert len(workdirs) == 2
    assert len(set(workdirs)) == 2
    assert all(not Path(path).exists() for path in workdirs)


def test_toxinpred3_ml_score_is_invariant_to_batch_companions(tmp_path: Path) -> None:
    tool_dir = _make_fake_toxinpred3(tmp_path / "fake_toxinpred3_ml")
    predictor = ToxinPred3Predictor(
        tool_dir,
        python_executable=sys.executable,
        model=1,
        threshold=0.38,
        validate_runtime=False,
    )
    target = "ACDEFGHI"
    singleton = predictor.predict([target])
    batched = predictor.predict([target, "KLMNPQRS"])
    np.testing.assert_allclose(singleton["score"], batched["score"][:1])
    np.testing.assert_array_equal(singleton["toxic"], batched["toxic"][:1])


@pytest.mark.parametrize("sequence", ["", "acdefghi", "ACD-X"])
def test_hemopi2_invalid_sequences_are_rejected(sequence: str) -> None:
    predictor = HemoPI2Predictor(
        DEFAULT_HEMOPI2_DIR,
        python_executable=sys.executable,
        validate_runtime=False,
    )
    with pytest.raises(InvalidPeptideSequenceError):
        predictor.predict([sequence])


def test_hemopi2_rejects_upstream_silent_truncation() -> None:
    predictor = HemoPI2Predictor(
        DEFAULT_HEMOPI2_DIR,
        python_executable=sys.executable,
        validate_runtime=False,
    )
    with pytest.raises(InvalidPeptideSequenceError, match="silently truncates"):
        predictor.predict(["A" * 41])


@pytest.mark.parametrize("sequence", ["", "A", "acdefghi", "ACD-X"])
def test_toxinpred3_invalid_sequences_are_rejected(sequence: str) -> None:
    predictor = ToxinPred3Predictor(
        DEFAULT_TOXINPRED3_DIR,
        python_executable=sys.executable,
        validate_runtime=False,
    )
    with pytest.raises(ToxinPred3InvalidSequenceError):
        predictor.predict([sequence])


def test_empty_batches_do_not_launch_subprocesses() -> None:
    hemo = HemoPI2Predictor(
        DEFAULT_HEMOPI2_DIR,
        python_executable=sys.executable,
        validate_runtime=False,
    )
    toxin = ToxinPred3Predictor(
        DEFAULT_TOXINPRED3_DIR,
        python_executable=sys.executable,
        validate_runtime=False,
    )
    assert hemo.predict([])["hc50_um"].shape == (0,)
    assert toxin.predict([])["score"].shape == (0,)
    assert toxin.predict([])["toxic"].dtype == np.bool_


def test_setup_script_verifies_pinned_assets() -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "external"
        / "setup_external_predictors.py"
    )
    completed = subprocess.run(
        [sys.executable, str(script), "--verify-only"],
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Verified HemoPI2" in completed.stdout
    assert "Verified ToxinPred3" in completed.stdout
    assert "Verified MahLooL/Sol-RNN" in completed.stdout


def test_setup_script_can_select_solrnn_for_verification() -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "external"
        / "setup_external_predictors.py"
    )
    completed = subprocess.run(
        [sys.executable, str(script), "--verify-only", "--only", "solrnn"],
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Verified MahLooL/Sol-RNN assets" in completed.stdout


@pytest.mark.skipif(
    os.environ.get("RUN_EXTERNAL_PREDICTOR_SMOKE") != "1",
    reason="set RUN_EXTERNAL_PREDICTOR_SMOKE=1 to execute official third-party models",
)
def test_real_external_predictors_smoke() -> None:
    common_python = os.environ.get("EXTERNAL_PREDICTOR_PYTHON", sys.executable)
    hemopi2_python = os.environ.get("HEMOPI2_PYTHON", common_python)
    toxinpred3_python = os.environ.get("TOXINPRED3_PYTHON", common_python)
    sequences = ["GIGKFLHSAKKFGKAFVGEIMNS", "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK"]

    hemo = HemoPI2Predictor(DEFAULT_HEMOPI2_DIR, python_executable=hemopi2_python)
    hemo_result = hemo.predict(sequences)
    assert np.all(np.isfinite(hemo_result["hc50_um"]))
    assert np.all(hemo_result["hc50_um"] > 0)

    toxin = ToxinPred3Predictor(
        DEFAULT_TOXINPRED3_DIR,
        python_executable=toxinpred3_python,
        model=1,
    )
    toxin_result = toxin.predict(sequences)
    assert np.all(np.isfinite(toxin_result["score"]))
    assert np.all((toxin_result["score"] >= 0) & (toxin_result["score"] <= 1))

    singleton = toxin.predict([sequences[0]])
    assert singleton["score"].shape == (1,)
    assert singleton["toxic"].shape == (1,)
    np.testing.assert_allclose(singleton["score"], toxin_result["score"][:1])
    np.testing.assert_array_equal(singleton["toxic"], toxin_result["toxic"][:1])
