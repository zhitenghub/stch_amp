"""Batch adapter for the official HemoPI2 HC50 regression program.

The upstream script relies on paths relative to its current working directory.
Every batch therefore runs in a private temporary directory containing only a
symlink to the immutable model assets.  This also prevents concurrent NSGA-II
evaluations from sharing scratch files.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from typing import Iterable, Sequence, TypedDict

import numpy as np


STANDARD_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
DEFAULT_HEMOPI2_DIR = Path(__file__).resolve().parents[1] / "external" / "hemopi2"


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class HemoPI2Error(RuntimeError):
    """Base error raised by the HemoPI2 adapter."""


class HemoPI2AssetsError(HemoPI2Error):
    """Raised when an executable, script, or model asset is unavailable."""


class HemoPI2ExecutionError(HemoPI2Error):
    """Raised when the official HemoPI2 subprocess fails or returns bad data."""


class InvalidPeptideSequenceError(ValueError):
    """Raised when a sequence cannot be evaluated without silent modification."""


class HemoPI2Prediction(TypedDict):
    """Ordered HemoPI2 regression output for one input batch."""

    sequences: tuple[str, ...]
    hc50_um: np.ndarray
    f2: np.ndarray


def _resolve_executable(value: str | os.PathLike[str]) -> Path:
    raw = os.fspath(value)
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        # Preserve a virtual-environment launcher symlink. Resolving it would
        # silently switch back to the base interpreter and its dependencies.
        return candidate.absolute()
    resolved = shutil.which(raw)
    if resolved is None:
        raise HemoPI2AssetsError(f"Python executable was not found: {raw}")
    return Path(resolved).absolute()


def _validate_sequences(sequences: Sequence[str], max_length: int) -> tuple[str, ...]:
    if isinstance(sequences, (str, bytes)):
        raise TypeError("sequences must be a sequence of peptide strings, not one string")

    validated: list[str] = []
    for index, sequence in enumerate(sequences):
        if not isinstance(sequence, str):
            raise TypeError(f"Sequence {index} is not a string")
        if not sequence:
            raise InvalidPeptideSequenceError(f"Sequence {index} is empty")
        if sequence != sequence.strip().upper():
            raise InvalidPeptideSequenceError(
                f"Sequence {index} must already be stripped and uppercase"
            )
        invalid = sorted(set(sequence) - STANDARD_AMINO_ACIDS)
        if invalid:
            raise InvalidPeptideSequenceError(
                f"Sequence {index} contains non-standard residues: {''.join(invalid)}"
            )
        if len(sequence) > max_length:
            raise InvalidPeptideSequenceError(
                f"Sequence {index} has length {len(sequence)}; official HemoPI2 silently "
                f"truncates sequences above {max_length}, so this adapter rejects it"
            )
        validated.append(sequence)
    return tuple(validated)


def _chunks(values: tuple[str, ...], size: int) -> Iterable[tuple[int, tuple[str, ...]]]:
    for start in range(0, len(values), size):
        yield start, values[start : start + size]


def _format_process_failure(command: list[str], completed: subprocess.CompletedProcess[str]) -> str:
    stdout = (completed.stdout or "")[-4000:]
    stderr = (completed.stderr or "")[-4000:]
    return (
        f"HemoPI2 exited with code {completed.returncode}. Command: {command!r}\n"
        f"stdout (tail):\n{stdout}\nstderr (tail):\n{stderr}"
    )


class HemoPI2Predictor:
    """Run official HemoPI2 HC50 regression in isolated subprocess batches.

    HemoPI2 truncates inputs longer than 40 residues.  The adapter deliberately
    rejects those sequences so optimization never receives a score for a
    different sequence than the one it generated.
    """

    def __init__(
        self,
        tool_dir: str | os.PathLike[str] = DEFAULT_HEMOPI2_DIR,
        python_executable: str | os.PathLike[str] = sys.executable,
        *,
        batch_size: int = 512,
        timeout_seconds: float = 900.0,
        max_length: int = 40,
        temp_root: str | os.PathLike[str] | None = None,
        validate_runtime: bool = True,
    ) -> None:
        self.tool_dir = Path(tool_dir).expanduser().resolve()
        self.python_executable = _resolve_executable(python_executable)
        self.batch_size = int(batch_size)
        self.timeout_seconds = float(timeout_seconds)
        self.max_length = int(max_length)
        self.temp_root = None if temp_root is None else Path(temp_root).expanduser().resolve()
        self.validate_runtime = bool(validate_runtime)

        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive finite number")
        if self.max_length < 1 or self.max_length > 40:
            raise ValueError("max_length must be between 1 and HemoPI2's limit of 40")
        if self.temp_root is not None and not self.temp_root.is_dir():
            raise HemoPI2AssetsError(f"Temporary-directory root does not exist: {self.temp_root}")
        self.validate_assets()
        runtime_versions = self.validate_python_runtime() if self.validate_runtime else {}
        signature_files = (
            self.script_path,
            self.model_dir / "HemoPI2_reg.sav",
            self.model_dir / "composition_calculate_hemopi2_2.py",
            *tuple(
                sorted(
                    path
                    for path in (self.model_dir / "Data").rglob("*")
                    if path.is_file() and not path.name.startswith(".")
                )
            ),
        )
        self.cache_signature = {
            "adapter_source_sha256": _sha256_file(Path(__file__).resolve()),
            "files_sha256": {
                str(path.relative_to(self.tool_dir)): _sha256_file(path)
                for path in signature_files
            },
            "max_length": self.max_length,
            "runtime_versions": runtime_versions,
        }

    @property
    def script_path(self) -> Path:
        return self.tool_dir / "hemopi2_regression.py"

    @property
    def model_dir(self) -> Path:
        return self.tool_dir / "Model"

    def validate_assets(self) -> None:
        required = (
            self.script_path,
            self.model_dir / "HemoPI2_reg.sav",
            self.model_dir / "composition_calculate_hemopi2_2.py",
            self.model_dir / "Data" / "PhysicoChemical.csv",
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise HemoPI2AssetsError("Missing HemoPI2 assets: " + ", ".join(missing))

        child_python = self.python_executable.parent / "python3"
        if not child_python.is_file():
            raise HemoPI2AssetsError(
                "HemoPI2 launches a child command named 'python3'; the configured "
                f"environment does not provide {child_python}"
            )

    def validate_python_runtime(self) -> dict[str, str]:
        """Fail early unless the external interpreter has the tested ML stack."""

        probe = (
            "import json, numpy, pandas, sklearn; "
            "print(json.dumps({'numpy': numpy.__version__, "
            "'pandas': pandas.__version__, 'sklearn': sklearn.__version__}))"
        )
        environment = os.environ.copy()
        environment["PYTHONNOUSERSITE"] = "1"
        completed = subprocess.run(
            [str(self.python_executable), "-c", probe],
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
            env=environment,
        )
        if completed.returncode != 0:
            raise HemoPI2AssetsError(
                f"The HemoPI2 Python environment {self.python_executable} cannot import "
                f"numpy, pandas, and scikit-learn: {(completed.stderr or '').strip()}"
            )
        try:
            versions = json.loads(completed.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError) as exc:
            raise HemoPI2AssetsError(
                f"Unable to read dependency versions from {self.python_executable}: "
                f"{completed.stdout!r}"
            ) from exc
        if versions.get("sklearn") != "1.3.1":
            raise HemoPI2AssetsError(
                "The pinned HemoPI2 pickle requires scikit-learn 1.3.1; "
                f"{self.python_executable} provides {versions.get('sklearn')!r}. "
                "Use /data/zzt/app/venvs/amp_hemopi2/bin/python or an equivalent "
                "isolated environment."
            )
        return {str(key): str(value) for key, value in versions.items()}

    def predict(self, sequences: Sequence[str]) -> HemoPI2Prediction:
        """Predict HC50 in micromolar for all sequences, preserving input order."""

        validated = _validate_sequences(sequences, self.max_length)
        if not validated:
            empty = np.empty((0,), dtype=np.float64)
            return {"sequences": validated, "hc50_um": empty, "f2": empty.copy()}

        predictions: list[np.ndarray] = []
        for start, batch in _chunks(validated, self.batch_size):
            predictions.append(self._predict_batch(batch, id_offset=start))
        hc50 = np.concatenate(predictions).astype(np.float64, copy=False)
        if hc50.shape != (len(validated),):
            raise HemoPI2ExecutionError(
                f"Expected {len(validated)} HC50 values, received shape {hc50.shape}"
            )
        return {
            "sequences": validated,
            "hc50_um": hc50,
            "f2": -np.log10(hc50),
        }

    def _predict_batch(self, sequences: tuple[str, ...], id_offset: int) -> np.ndarray:
        with tempfile.TemporaryDirectory(
            prefix="amp_hemopi2_",
            dir=None if self.temp_root is None else str(self.temp_root),
        ) as temporary:
            workdir = Path(temporary)
            model_link = workdir / "Model"
            model_link.symlink_to(self.model_dir, target_is_directory=True)
            results_dir = workdir / "results"
            results_dir.mkdir()
            input_path = workdir / "input.fasta"

            identifiers = [f"amp_{id_offset + index:08d}" for index in range(len(sequences))]
            with input_path.open("w", encoding="ascii", newline="\n") as handle:
                for identifier, sequence in zip(identifiers, sequences):
                    handle.write(f">{identifier}\n{sequence}\n")

            command = [
                str(self.python_executable),
                str(self.script_path),
                "-i",
                str(input_path),
                "-j",
                "1",
                "-d",
                "2",
                "-wd",
                str(results_dir),
            ]
            environment = os.environ.copy()
            environment["PATH"] = (
                str(self.python_executable.parent)
                + os.pathsep
                + environment.get("PATH", "")
            )
            environment["PYTHONNOUSERSITE"] = "1"
            try:
                completed = subprocess.run(
                    command,
                    cwd=workdir,
                    env=environment,
                    text=True,
                    capture_output=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise HemoPI2ExecutionError(
                    f"HemoPI2 exceeded the {self.timeout_seconds:g}-second timeout"
                ) from exc
            except OSError as exc:
                raise HemoPI2ExecutionError(f"Unable to start HemoPI2: {exc}") from exc

            if completed.returncode != 0:
                raise HemoPI2ExecutionError(_format_process_failure(command, completed))

            output_path = results_dir / "final_output.csv"
            if not output_path.is_file():
                raise HemoPI2ExecutionError(
                    "HemoPI2 reported success but did not create final_output.csv"
                )
            return self._read_output(output_path, identifiers)

    @staticmethod
    def _read_output(output_path: Path, identifiers: list[str]) -> np.ndarray:
        with output_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or []
            id_column = next((name for name in fieldnames if name.lower() == "seqid"), None)
            hc50_column = next(
                (name for name in fieldnames if name.lower().startswith("hc50")), None
            )
            if id_column is None or hc50_column is None:
                raise HemoPI2ExecutionError(
                    f"Unexpected HemoPI2 columns in {output_path}: {fieldnames}"
                )

            by_id: dict[str, float] = {}
            for row in reader:
                identifier = (row.get(id_column) or "").strip().lstrip(">")
                if not identifier or identifier in by_id:
                    raise HemoPI2ExecutionError(
                        f"Missing or duplicate SeqID in HemoPI2 output: {identifier!r}"
                    )
                try:
                    value = float(row[hc50_column])
                except (KeyError, TypeError, ValueError) as exc:
                    raise HemoPI2ExecutionError(
                        f"Invalid HC50 value for {identifier!r}: {row.get(hc50_column)!r}"
                    ) from exc
                if not math.isfinite(value) or value <= 0:
                    raise HemoPI2ExecutionError(
                        f"HC50 must be positive and finite for {identifier!r}; got {value!r}"
                    )
                by_id[identifier] = value

        expected = set(identifiers)
        received = set(by_id)
        if expected != received:
            missing = sorted(expected - received)
            unexpected = sorted(received - expected)
            raise HemoPI2ExecutionError(
                f"HemoPI2 output IDs did not match input; missing={missing}, "
                f"unexpected={unexpected}"
            )
        return np.asarray([by_id[identifier] for identifier in identifiers], dtype=np.float64)


__all__ = [
    "DEFAULT_HEMOPI2_DIR",
    "HemoPI2AssetsError",
    "HemoPI2Error",
    "HemoPI2ExecutionError",
    "HemoPI2Prediction",
    "HemoPI2Predictor",
    "InvalidPeptideSequenceError",
]
