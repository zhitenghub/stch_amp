"""Retrain and sample the Mueller et al. generative LSTM baseline.

The released repository contains the 1,554-sequence training set but no
trained generator checkpoint. This module therefore reproduces the released
character-level architecture with modern ``tf.keras`` while preserving the
paper implementation's vocabulary, padding, next-residue objective, and
de novo sampling procedure.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import subprocess
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


CANONICAL_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWY")
VOCABULARY = tuple("ABCDEFGHIKLMNPQRSTVWY ")
START_TOKEN = "B"
PAD_TOKEN = " "


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision(source_root: Path) -> str:
    result = subprocess.run(
        ("git", "-C", str(source_root), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _write_csv(
    path: Path,
    rows: Iterable[Mapping[str, object]],
    columns: Sequence[str],
    *,
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(
    path: Path,
    payload: Mapping[str, object],
    *,
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def load_training_sequences(
    path: Path,
    *,
    expected_count: int,
) -> list[str]:
    """Load and validate the official one-sequence-per-line training file."""

    if expected_count < 1:
        raise ValueError("expected_count must be positive.")
    with path.open("r", encoding="utf-8") as handle:
        sequences = [line.strip().upper() for line in handle if line.strip()]
    if len(sequences) != expected_count:
        raise ValueError(
            f"Expected {expected_count} LSTM training sequences, found "
            f"{len(sequences)} in {path}."
        )
    invalid = [sequence for sequence in sequences if not set(sequence) <= CANONICAL_ALPHABET]
    if invalid:
        raise ValueError("LSTM training data contains non-canonical residues.")
    return sequences


def encode_training_sequences(
    sequences: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Encode start-prefixed, right-padded next-residue training tensors."""

    if not sequences:
        raise ValueError("At least one LSTM training sequence is required.")
    maximum_length = max(len(sequence) for sequence in sequences)
    token_to_index = {token: index for index, token in enumerate(VOCABULARY)}
    inputs = np.zeros(
        (len(sequences), maximum_length, len(VOCABULARY)),
        dtype=np.float32,
    )
    targets = np.zeros_like(inputs)
    for row, sequence in enumerate(sequences):
        padded = START_TOKEN + sequence + PAD_TOKEN * (maximum_length - len(sequence))
        for column, token in enumerate(padded[:-1]):
            inputs[row, column, token_to_index[token]] = 1.0
        for column, token in enumerate(padded[1:]):
            targets[row, column, token_to_index[token]] = 1.0
    return inputs, targets, maximum_length


def _build_model(
    tensorflow: object,
    *,
    seed: int,
    hidden_size: int,
    layer_count: int,
    dropout: float,
    learning_rate: float,
) -> object:
    tf = tensorflow
    if hidden_size < 1 or layer_count < 1:
        raise ValueError("LSTM hidden_size and layer_count must be positive.")
    if not 0.0 <= dropout < 0.5:
        raise ValueError("LSTM dropout must be in [0, 0.5).")
    if learning_rate <= 0.0:
        raise ValueError("LSTM learning_rate must be positive.")

    kernel_initializer = tf.keras.initializers.RandomNormal(
        mean=0.0,
        stddev=0.05,
        seed=seed,
    )
    model = tf.keras.Sequential(name="mueller_generative_lstm")
    model.add(tf.keras.Input(shape=(None, len(VOCABULARY))))
    for layer_index in range(layer_count):
        layer_dropout = dropout * (layer_index + 1)
        model.add(
            tf.keras.layers.LSTM(
                hidden_size,
                return_sequences=True,
                kernel_initializer=kernel_initializer,
                dropout=layer_dropout,
                recurrent_dropout=layer_dropout,
                name=f"lstm_{layer_index + 1}",
            )
        )
    model.add(
        tf.keras.layers.Dense(
            len(VOCABULARY),
            activation="softmax",
            kernel_initializer=kernel_initializer,
        )
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
    )
    return model


def _temperature_sample(
    probabilities: np.ndarray,
    *,
    temperature: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("Sampling temperature must be finite and positive.")
    clipped = np.clip(probabilities.astype(np.float64), 1e-12, 1.0)
    logits = np.log(clipped) / temperature
    logits -= np.max(logits, axis=1, keepdims=True)
    scaled = np.exp(logits)
    scaled /= np.sum(scaled, axis=1, keepdims=True)
    cumulative = np.cumsum(scaled, axis=1)
    draws = rng.random((len(probabilities), 1))
    return np.sum(cumulative < draws, axis=1)


def sample_sequences(
    model: object,
    *,
    count: int,
    minimum_length: int,
    maximum_length: int,
    temperature: float,
    batch_size: int,
    seed: int,
) -> list[str]:
    """Autoregressively sample raw sequences from a trained LSTM."""

    if count < 1 or batch_size < 1:
        raise ValueError("Sampling count and batch_size must be positive.")
    if minimum_length < 1 or maximum_length < minimum_length:
        raise ValueError("Invalid LSTM sampling length interval.")
    token_to_index = {token: index for index, token in enumerate(VOCABULARY)}
    rng = np.random.default_rng(seed)
    sampled: list[str] = []
    for start in range(0, count, batch_size):
        current_count = min(batch_size, count - start)
        target_lengths = rng.integers(
            minimum_length,
            maximum_length + 1,
            size=current_count,
        )
        prefixes = [START_TOKEN for _ in range(current_count)]
        active = np.ones(current_count, dtype=bool)
        for residue_index in range(maximum_length):
            active_indices = np.flatnonzero(
                active & (residue_index < target_lengths)
            )
            if not len(active_indices):
                break
            step_length = residue_index + 1
            encoded = np.zeros(
                (len(active_indices), step_length, len(VOCABULARY)),
                dtype=np.float32,
            )
            for local_row, sequence_index in enumerate(active_indices):
                for column, token in enumerate(prefixes[sequence_index]):
                    encoded[local_row, column, token_to_index[token]] = 1.0
            predictions = np.asarray(model(encoded, training=False))[:, -1, :]
            next_indices = _temperature_sample(
                predictions,
                temperature=temperature,
                rng=rng,
            )
            for sequence_index, next_index in zip(active_indices, next_indices):
                token = VOCABULARY[int(next_index)]
                if token == PAD_TOKEN:
                    active[sequence_index] = False
                else:
                    prefixes[sequence_index] += token
        sampled.extend(prefix[1:].rstrip() for prefix in prefixes)
    return sampled


def prepare_native_cohort(
    raw_sequences: Sequence[str],
    *,
    final_count: int,
    minimum_length: int,
    maximum_length: int,
) -> tuple[list[dict[str, object]], list[str]]:
    """Validate samples and select the first fixed-seed unique valid cohort."""

    if final_count < 1:
        raise ValueError("final_count must be positive.")
    if minimum_length < 1 or maximum_length < minimum_length:
        raise ValueError("Invalid LSTM final-set length interval.")
    seen: set[str] = set()
    selected: list[str] = []
    rows: list[dict[str, object]] = []
    for index, raw_sequence in enumerate(raw_sequences):
        sequence = str(raw_sequence).strip().upper()
        canonical = bool(sequence and set(sequence) <= CANONICAL_ALPHABET)
        length_in_range = minimum_length <= len(sequence) <= maximum_length
        duplicate = bool(canonical and length_in_range and sequence in seen)
        native_selected = bool(
            canonical
            and length_in_range
            and not duplicate
            and len(selected) < final_count
        )
        if canonical and length_in_range:
            seen.add(sequence)
        if native_selected:
            selected.append(sequence)
        rows.append(
            {
                "generation_index": index,
                "raw_sequence": str(raw_sequence),
                "sequence": sequence,
                "canonical": canonical,
                "length_in_range": length_in_range,
                "duplicate": duplicate,
                "native_selected": native_selected,
            }
        )
    if len(selected) != final_count:
        raise RuntimeError(
            f"LSTM produced only {len(selected)} unique valid sequences; "
            f"{final_count} are required."
        )
    return rows, selected


def run_lstm_pipeline(
    *,
    source_root: Path,
    expected_revision: str,
    training_csv: Path,
    output_dir: Path,
    raw_count: int,
    final_count: int,
    expected_training_count: int,
    seed: int,
    epochs: int,
    batch_size: int,
    hidden_size: int,
    layer_count: int,
    dropout: float,
    learning_rate: float,
    validation_fraction: float,
    temperature: float,
    minimum_length: int,
    maximum_length: int,
    sampling_batch_size: int,
    overwrite: bool,
) -> int:
    """Retrain the released LSTM method and write a fixed comparison cohort."""

    if raw_count < final_count or epochs < 1 or batch_size < 1:
        raise ValueError("Invalid LSTM training or generation counts.")
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1).")
    source_root = source_root.resolve()
    revision = _git_revision(source_root)
    if revision != expected_revision:
        raise ValueError(
            f"LSTM source revision {revision} does not match "
            f"the configured revision {expected_revision}."
        )
    sequences = load_training_sequences(
        training_csv.resolve(),
        expected_count=expected_training_count,
    )
    sequence_counts = Counter(sequences)
    unique_training_sequence_count = len(sequence_counts)
    duplicated_training_sequence_count = sum(
        count > 1 for count in sequence_counts.values()
    )
    duplicate_training_record_count = (
        len(sequences) - unique_training_sequence_count
    )
    permutation = np.random.default_rng(seed).permutation(len(sequences))
    sequences = [sequences[int(index)] for index in permutation]
    inputs, targets, training_maximum_length = encode_training_sequences(sequences)

    output_dir = output_dir.resolve()
    work_dir = output_dir / "work"
    if work_dir.exists() and any(work_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"LSTM work directory is not empty: {work_dir}")
        retry_index = 1
        while True:
            retry_dir = output_dir / f"work_retry_{retry_index}"
            if not retry_dir.exists():
                work_dir = retry_dir
                break
            retry_index += 1
    work_dir.mkdir(parents=True, exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    if hasattr(tf.config.experimental, "enable_op_determinism"):
        tf.config.experimental.enable_op_determinism()
    model = _build_model(
        tf,
        seed=seed,
        hidden_size=hidden_size,
        layer_count=layer_count,
        dropout=dropout,
        learning_rate=learning_rate,
    )
    history = model.fit(
        inputs,
        targets,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_fraction,
        shuffle=False,
        verbose=2,
    )
    model_path = work_dir / "final_generator.keras"
    model.save(model_path)
    history_rows = []
    for epoch_index in range(epochs):
        row: dict[str, object] = {
            "epoch": epoch_index + 1,
            "loss": float(history.history["loss"][epoch_index]),
        }
        if "val_loss" in history.history:
            row["val_loss"] = float(history.history["val_loss"][epoch_index])
        else:
            row["val_loss"] = ""
        history_rows.append(row)
    _write_csv(
        work_dir / "training_history.csv",
        history_rows,
        ("epoch", "loss", "val_loss"),
        overwrite=overwrite,
    )

    raw_sequences = sample_sequences(
        model,
        count=raw_count,
        minimum_length=minimum_length,
        maximum_length=maximum_length,
        temperature=temperature,
        batch_size=sampling_batch_size,
        seed=seed,
    )
    rows, selected = prepare_native_cohort(
        raw_sequences,
        final_count=final_count,
        minimum_length=minimum_length,
        maximum_length=maximum_length,
    )
    _write_csv(
        output_dir / "original_output.csv",
        rows,
        (
            "generation_index",
            "raw_sequence",
            "sequence",
            "canonical",
            "length_in_range",
            "duplicate",
            "native_selected",
        ),
        overwrite=overwrite,
    )
    _write_csv(
        output_dir / "final_sequences.csv",
        ({"sequence": sequence} for sequence in selected),
        ("sequence",),
        overwrite=overwrite,
    )
    _write_json(
        output_dir / "metadata.json",
        {
            "method": "LSTM",
            "implementation_kind": "method reproduction from released data and architecture",
            "native_final_definition": (
                "First fixed-seed unique canonical samples in the official length "
                "domain; the released method has no native post-generation ranker."
            ),
            "source_root": str(source_root),
            "source_revision": revision,
            "training_csv": str(training_csv.resolve()),
            "training_csv_sha256": _sha256(training_csv.resolve()),
            "training_sequence_count": len(sequences),
            "unique_training_sequence_count": unique_training_sequence_count,
            "duplicated_training_sequence_count": (
                duplicated_training_sequence_count
            ),
            "duplicate_training_record_count": duplicate_training_record_count,
            "training_maximum_length": training_maximum_length,
            "raw_count": len(raw_sequences),
            "final_count": len(selected),
            "seed": seed,
            "training": {
                "epochs": epochs,
                "batch_size": batch_size,
                "hidden_size": hidden_size,
                "layer_count": layer_count,
                "dropout": dropout,
                "learning_rate": learning_rate,
                "validation_fraction": validation_fraction,
            },
            "generation": {
                "temperature": temperature,
                "minimum_length": minimum_length,
                "maximum_length": maximum_length,
                "sampling_batch_size": sampling_batch_size,
            },
            "checkpoint": str(model_path),
            "checkpoint_sha256": _sha256(model_path),
            "common_evaluation_applied_during_generation": False,
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "tensorflow": tf.__version__,
            },
        },
        overwrite=overwrite,
    )
    return len(selected)


__all__ = [
    "encode_training_sequences",
    "load_training_sequences",
    "prepare_native_cohort",
    "run_lstm_pipeline",
    "sample_sequences",
]
