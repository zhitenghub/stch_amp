"""Call the frozen HemoPI2 regression implementation without truncating peptides."""

from __future__ import annotations

import csv
import os
import subprocess
from pathlib import Path
from tempfile import mkdtemp
from typing import Dict, Sequence


def predict_hc50(
    sequences: Sequence[str],
    *,
    hemopi2_root: Path,
    python_executable: Path,
) -> Dict[str, float]:
    """Predict HC50 in micromolar and verify exact sequence/order preservation."""

    if not sequences:
        return {}
    script = hemopi2_root / "hemopi2_regression.py"
    model = hemopi2_root / "Model" / "HemoPI2_reg.sav"
    if not script.is_file() or not model.is_file():
        raise FileNotFoundError(
            f"HemoPI2 regression script or model is missing from {hemopi2_root}."
        )

    work_dir = Path(mkdtemp(prefix="mic_hc50_hemopi2_"))
    generated_paths = [
        work_dir / "input.fasta",
        work_dir / "out_len",
        work_dir / "out2",
        work_dir / "out4",
        work_dir / "final_output.csv",
        work_dir / "Mw_output2",
        work_dir / "aac_output2",
        work_dir / "dpc_output2",
        work_dir / "length_output2",
    ]
    rows = []
    try:
        fasta_path = work_dir / "input.fasta"
        with fasta_path.open("w", encoding="utf-8") as handle:
            for index, sequence in enumerate(sequences):
                handle.write(f">seq_{index}\n{sequence}\n")
        command = [
            str(python_executable),
            str(script),
            "--input",
            str(fasta_path),
            "--working",
            str(work_dir),
            "--job",
            "1",
            "--display",
            "2",
        ]
        environment = os.environ.copy()
        environment["PATH"] = (
            f"{python_executable.parent}{os.pathsep}{environment.get('PATH', '')}"
        )
        completed = subprocess.run(
            command,
            cwd=hemopi2_root,
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "HemoPI2 regression failed with exit code "
                f"{completed.returncode}: {completed.stderr[-2000:]}"
            )
        output_path = work_dir / "final_output.csv"
        if not output_path.is_file():
            raise RuntimeError("HemoPI2 completed without producing final_output.csv.")
        with output_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    finally:
        for generated_path in generated_paths:
            if generated_path.is_file():
                generated_path.unlink()
        if work_dir.is_dir():
            work_dir.rmdir()

    if len(rows) != len(sequences):
        raise RuntimeError(
            f"HemoPI2 returned {len(rows)} rows for {len(sequences)} sequences."
        )
    predictions: Dict[str, float] = {}
    for index, (sequence, row) in enumerate(zip(sequences, rows)):
        returned_sequence = str(row.get("Sequence", "")).strip().upper()
        if returned_sequence != sequence:
            raise RuntimeError(
                "HemoPI2 changed or reordered an input sequence at row "
                f"{index}: expected {sequence!r}, found {returned_sequence!r}."
            )
        predictions[sequence] = float(row["HC50(μM)"])
    return predictions


__all__ = ["predict_hc50"]
