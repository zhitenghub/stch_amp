"""Batch adapter for the official ToxinPred3 command-line program.

ToxinPred3 writes several fixed scratch filenames.  Each batch is executed in
its own temporary directory, with a read-only-style symlink to the model
directory, so concurrent optimizer workers cannot corrupt one another.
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
DEFAULT_TOXINPRED3_DIR = Path(__file__).resolve().parents[1] / "external" / "toxinpred3"


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ToxinPred3Error(RuntimeError):
    """Base error raised by the ToxinPred3 adapter."""


class ToxinPred3AssetsError(ToxinPred3Error):
    """Raised when an executable, script, or model asset is unavailable."""


class ToxinPred3ExecutionError(ToxinPred3Error):
    """Raised when ToxinPred3 fails or emits malformed results."""


class ToxinPred3InvalidSequenceError(ValueError):
    """Raised when ToxinPred3 cannot safely evaluate an input sequence."""


class ToxinPred3Prediction(TypedDict):
    """Ordered toxicity predictions for one input batch."""

    sequences: tuple[str, ...]
    score: np.ndarray
    toxic: np.ndarray


def _resolve_executable(value: str | os.PathLike[str]) -> Path:
    raw = os.fspath(value)
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        # Preserve a virtual-environment launcher symlink. Resolving it would
        # silently switch back to the base interpreter and its dependencies.
        return candidate.absolute()
    resolved = shutil.which(raw)
    if resolved is None:
        raise ToxinPred3AssetsError(f"Python executable was not found: {raw}")
    return Path(resolved).absolute()


def _validate_sequences(sequences: Sequence[str]) -> tuple[str, ...]:
    if isinstance(sequences, (str, bytes)):
        raise TypeError("sequences must be a sequence of peptide strings, not one string")

    validated: list[str] = []
    for index, sequence in enumerate(sequences):
        if not isinstance(sequence, str):
            raise TypeError(f"Sequence {index} is not a string")
        if sequence != sequence.strip().upper():
            raise ToxinPred3InvalidSequenceError(
                f"Sequence {index} must already be stripped and uppercase"
            )
        if len(sequence) < 2:
            raise ToxinPred3InvalidSequenceError(
                f"Sequence {index} must contain at least two residues"
            )
        invalid = sorted(set(sequence) - STANDARD_AMINO_ACIDS)
        if invalid:
            raise ToxinPred3InvalidSequenceError(
                f"Sequence {index} contains non-standard residues: {''.join(invalid)}"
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
        f"ToxinPred3 exited with code {completed.returncode}. Command: {command!r}\n"
        f"stdout (tail):\n{stdout}\nstderr (tail):\n{stderr}"
    )


class ToxinPred3Predictor:
    """Run ToxinPred3 in isolated, configurable subprocess batches."""

    def __init__(
        self,
        tool_dir: str | os.PathLike[str] = DEFAULT_TOXINPRED3_DIR,
        python_executable: str | os.PathLike[str] = sys.executable,
        *,
        threshold: float = 0.38,
        model: int = 2,
        batch_size: int = 512,
        timeout_seconds: float = 900.0,
        temp_root: str | os.PathLike[str] | None = None,
        validate_runtime: bool = True,
    ) -> None:
        self.tool_dir = Path(tool_dir).expanduser().resolve()
        self.python_executable = _resolve_executable(python_executable)
        self.threshold = float(threshold)
        self.model = int(model)
        self.batch_size = int(batch_size)
        self.timeout_seconds = float(timeout_seconds)
        self.temp_root = None if temp_root is None else Path(temp_root).expanduser().resolve()
        self.validate_runtime = bool(validate_runtime)

        if not math.isfinite(self.threshold) or not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be a finite number between 0 and 1")
        if self.model not in (1, 2):
            raise ValueError("model must be 1 (ML) or 2 (ML + MERCI hybrid)")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive finite number")
        if self.temp_root is not None and not self.temp_root.is_dir():
            raise ToxinPred3AssetsError(
                f"Temporary-directory root does not exist: {self.temp_root}"
            )
        self.validate_assets()
        runtime_versions = self.validate_python_runtime() if self.validate_runtime else {}
        signature_files = [self.script_path, self.model_dir / "toxinpred3.0_model.pkl"]
        if self.model == 2:
            signature_files.extend(
                [
                    self.tool_dir / "merci" / "MERCI_motif_locator.pl",
                    self.tool_dir / "motifs" / "pos_motif.txt",
                    self.tool_dir / "motifs" / "neg_motif.txt",
                ]
            )
        self.cache_signature = {
            "adapter_source_sha256": _sha256_file(Path(__file__).resolve()),
            "files_sha256": {
                str(path.relative_to(self.tool_dir)): _sha256_file(path)
                for path in signature_files
            },
            "model": self.model,
            "threshold": self.threshold,
            "runtime_versions": runtime_versions,
        }

    @property
    def script_path(self) -> Path:
        return self.tool_dir / "toxinpred3.py"

    @property
    def model_dir(self) -> Path:
        return self.tool_dir / "model"

    def validate_assets(self) -> None:
        required = [
            self.script_path,
            self.model_dir / "toxinpred3.0_model.pkl",
        ]
        if self.model == 2:
            required.extend(
                [
                    self.tool_dir / "merci" / "MERCI_motif_locator.pl",
                    self.tool_dir / "motifs" / "pos_motif.txt",
                    self.tool_dir / "motifs" / "neg_motif.txt",
                ]
            )
            if shutil.which("perl") is None:
                raise ToxinPred3AssetsError(
                    "ToxinPred3 hybrid model requires a 'perl' executable on PATH"
                )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise ToxinPred3AssetsError("Missing ToxinPred3 assets: " + ", ".join(missing))

    def validate_python_runtime(self) -> dict[str, str]:
        """Fail early unless the external interpreter has the tested ML stack."""

        probe = (
            "import json, joblib, numpy, pandas, sklearn; "
            "print(json.dumps({'joblib': joblib.__version__, 'numpy': numpy.__version__, "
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
            raise ToxinPred3AssetsError(
                f"The ToxinPred3 Python environment {self.python_executable} cannot "
                "import joblib, numpy, pandas, and scikit-learn: "
                f"{(completed.stderr or '').strip()}"
            )
        try:
            versions = json.loads(completed.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError) as exc:
            raise ToxinPred3AssetsError(
                f"Unable to read dependency versions from {self.python_executable}: "
                f"{completed.stdout!r}"
            ) from exc
        if versions.get("sklearn") != "1.0.2":
            raise ToxinPred3AssetsError(
                "The pinned ToxinPred3 pickle requires scikit-learn 1.0.2; "
                f"{self.python_executable} provides {versions.get('sklearn')!r}. "
                "Use /data/zzt/app/venvs/amp_toxinpred3/bin/python or an equivalent "
                "isolated environment."
            )
        return {str(key): str(value) for key, value in versions.items()}

    def predict(self, sequences: Sequence[str]) -> ToxinPred3Prediction:
        """Predict toxicity scores and labels, preserving input order."""

        validated = _validate_sequences(sequences)
        if not validated:
            return {
                "sequences": validated,
                "score": np.empty((0,), dtype=np.float64),
                "toxic": np.empty((0,), dtype=np.bool_),
            }

        scores: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        for start, batch in _chunks(validated, self.batch_size):
            batch_scores, batch_labels = self._predict_batch(batch, id_offset=start)
            scores.append(batch_scores)
            labels.append(batch_labels)

        score = np.concatenate(scores).astype(np.float64, copy=False)
        toxic = np.concatenate(labels).astype(np.bool_, copy=False)
        expected_shape = (len(validated),)
        if score.shape != expected_shape or toxic.shape != expected_shape:
            raise ToxinPred3ExecutionError(
                f"Expected output shape {expected_shape}; got score={score.shape}, "
                f"toxic={toxic.shape}"
            )
        return {"sequences": validated, "score": score, "toxic": toxic}

    def _predict_batch(
        self, sequences: tuple[str, ...], id_offset: int
    ) -> tuple[np.ndarray, np.ndarray]:
        with tempfile.TemporaryDirectory(
            prefix="amp_toxinpred3_",
            dir=None if self.temp_root is None else str(self.temp_root),
        ) as temporary:
            workdir = Path(temporary)
            (workdir / "model").symlink_to(self.model_dir, target_is_directory=True)
            input_path = workdir / "input.fasta"
            output_path = workdir / "output.csv"
            identifiers = [f"amp_{id_offset + index:08d}" for index in range(len(sequences))]
            execution_sequences = sequences
            execution_identifiers = identifiers
            if len(sequences) == 1:
                # The upstream np.loadtxt calls collapse a one-row AAC/DPC
                # matrix to 1-D and then concatenate on axis=1. Run a duplicate
                # with a unique disposable ID, parse both rows strictly, and
                # return only the requested prediction.
                execution_sequences = (sequences[0], sequences[0])
                execution_identifiers = [identifiers[0], identifiers[0] + "_padding"]
            with input_path.open("w", encoding="ascii", newline="\n") as handle:
                for identifier, sequence in zip(execution_identifiers, execution_sequences):
                    handle.write(f">{identifier}\n{sequence}\n")

            command = [
                str(self.python_executable),
                str(self.script_path),
                "-i",
                str(input_path),
                "-o",
                str(output_path),
                "-t",
                str(self.threshold),
                "-m",
                str(self.model),
                "-d",
                "2",
            ]
            environment = os.environ.copy()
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
                raise ToxinPred3ExecutionError(
                    f"ToxinPred3 exceeded the {self.timeout_seconds:g}-second timeout"
                ) from exc
            except OSError as exc:
                raise ToxinPred3ExecutionError(f"Unable to start ToxinPred3: {exc}") from exc

            if completed.returncode != 0:
                raise ToxinPred3ExecutionError(_format_process_failure(command, completed))
            if not output_path.is_file():
                raise ToxinPred3ExecutionError(
                    "ToxinPred3 reported success but did not create its output CSV"
                )
            scores, labels = self._read_output(output_path, execution_identifiers)
            return scores[: len(sequences)], labels[: len(sequences)]

    def _read_output(
        self, output_path: Path, identifiers: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        with output_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or []
            id_column = next(
                (name for name in fieldnames if name.lower() in {"id", "subject"}), None
            )
            preferred_score = "ML Score" if self.model == 1 else "Hybrid Score"
            score_column = next(
                (name for name in fieldnames if name.lower() == preferred_score.lower()), None
            )
            prediction_column = next(
                (name for name in fieldnames if name.lower() == "prediction"), None
            )
            if id_column is None or score_column is None or prediction_column is None:
                raise ToxinPred3ExecutionError(
                    f"Unexpected ToxinPred3 columns in {output_path}: {fieldnames}"
                )

            by_id: dict[str, tuple[float, bool]] = {}
            for row in reader:
                identifier = (row.get(id_column) or "").strip().lstrip(">")
                if not identifier or identifier in by_id:
                    raise ToxinPred3ExecutionError(
                        f"Missing or duplicate ID in ToxinPred3 output: {identifier!r}"
                    )
                try:
                    value = float(row[score_column])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ToxinPred3ExecutionError(
                        f"Invalid toxicity score for {identifier!r}: {row.get(score_column)!r}"
                    ) from exc
                if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                    raise ToxinPred3ExecutionError(
                        f"Toxicity score must be finite and in [0, 1] for "
                        f"{identifier!r}; got {value!r}"
                    )
                prediction = (row.get(prediction_column) or "").strip().lower()
                if prediction not in {"toxin", "non-toxin"}:
                    raise ToxinPred3ExecutionError(
                        f"Unexpected toxicity label for {identifier!r}: {prediction!r}"
                    )
                by_id[identifier] = (value, prediction == "toxin")

        expected = set(identifiers)
        received = set(by_id)
        if expected != received:
            missing = sorted(expected - received)
            unexpected = sorted(received - expected)
            raise ToxinPred3ExecutionError(
                f"ToxinPred3 output IDs did not match input; missing={missing}, "
                f"unexpected={unexpected}"
            )
        return (
            np.asarray([by_id[identifier][0] for identifier in identifiers], dtype=np.float64),
            np.asarray([by_id[identifier][1] for identifier in identifiers], dtype=np.bool_),
        )


__all__ = [
    "DEFAULT_TOXINPRED3_DIR",
    "ToxinPred3AssetsError",
    "ToxinPred3Error",
    "ToxinPred3ExecutionError",
    "ToxinPred3InvalidSequenceError",
    "ToxinPred3Prediction",
    "ToxinPred3Predictor",
]
