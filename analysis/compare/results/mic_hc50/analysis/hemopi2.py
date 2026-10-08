"""Call the frozen HemoPI2 regression implementation without truncating peptides."""

from __future__ import annotations

import csv
import argparse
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
    preserve_work_files: bool = False,
    working_directory: Path | None = None,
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

    work_dir = Path(mkdtemp(prefix="mic_hc50_hemopi2_")) if working_directory is None else working_directory
    work_dir.mkdir(parents=True, exist_ok=True)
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
        if preserve_work_files:
            environment["HEMOPI2_KEEP_WORK"] = "1"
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
        if preserve_work_files:
            print(f"Preserved HemoPI2 working directory: {work_dir}")
        else:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8", newline="") as handle:
        sequences = [row["sequence"] for row in csv.DictReader(handle)]
    import sys
    predictions = predict_hc50(
        sequences, hemopi2_root=args.root, python_executable=Path(sys.executable),
        preserve_work_files=True, working_directory=args.work_dir,
    )
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sequence", "hc50_um"])
        writer.writeheader()
        writer.writerows({"sequence": sequence, "hc50_um": predictions[sequence]} for sequence in sequences)


if __name__ == "__main__":
    main()
