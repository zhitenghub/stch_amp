"""MahLooL/Sol-RNN solubility predictor.

This module reproduces the preprocessing and inference graph published in the
``ur-whitelab/peptide-dashboard`` repository.  The upstream Keras JSON was
written by Keras 2.8 and is not reliably deserializable by Keras 3, so the
small inference graph is rebuilt explicitly and the official weights are
loaded unchanged.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Sequence, TypedDict

import numpy as np


AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
AA_TO_INDEX = {aa: index for index, aa in enumerate(AA_ORDER, start=1)}

UPSTREAM_COMMIT = "b02d011a1ee64887e663730b66fdc2c1e92a0c43"
DEFAULT_MODEL_DIR = (
    Path(__file__).resolve().parents[1]
    / "external"
    / "peptide_dashboard"
    / "sol-rnn"
)

# Checksums are for the files at UPSTREAM_COMMIT.  Verifying all four files
# also ensures that the model is accompanied by its model card and license.
EXPECTED_SHA256 = {
    "model.json": "26f25e96466f7ac043de48b6a214d8c661934692fc3e96da1393d7cfe0da16b9",
    "model_weights.h5": "57dc53b72569379ace5d691b79aa9a0becc4ce2e826de2faf3a369d6a5ce4814",
    "card.json": "6a7b42f5fe60ff64809dfec2d2ab3e306bac30ed19d0250ae0584f31ef4178aa",
    "LICENSE": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986",
}


class SolRNNAssetsError(RuntimeError):
    """Raised when the official Sol-RNN asset bundle is unavailable or invalid."""


class InvalidPeptideSequenceError(ValueError):
    """Raised when a sequence is empty or contains a non-canonical residue."""


class SolRNNPrediction(TypedDict):
    """Batch prediction returned by :meth:`SolRNNPredictor.predict`."""

    p_soluble: np.ndarray
    in_domain: np.ndarray
    f3: np.ndarray
    sequences: tuple[str, ...]
    domain_reason: tuple[str, ...]


def _normalize_sequences(sequences: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(sequences, str):
        sequences = (sequences,)

    normalized: list[str] = []
    for row, raw_sequence in enumerate(sequences):
        if not isinstance(raw_sequence, str):
            raise InvalidPeptideSequenceError(
                f"Sequence at row {row} must be a string, got "
                f"{type(raw_sequence).__name__}."
            )
        sequence = raw_sequence.strip().upper()
        if not sequence:
            raise InvalidPeptideSequenceError(f"Sequence at row {row} is empty.")
        invalid = sorted(set(sequence).difference(AA_TO_INDEX))
        if invalid:
            raise InvalidPeptideSequenceError(
                f"Sequence at row {row} contains non-canonical residues: "
                f"{''.join(invalid)}."
            )
        normalized.append(sequence)
    return tuple(normalized)


def encode_sequences(
    sequences: Sequence[str] | str,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    """Encode sequences exactly as the peptide-dashboard web implementation.

    Residues use the upstream ``ARNDCQEGHILKMFPSTWYV`` vocabulary with zero
    reserved for right padding.  Amino-acid frequencies are calculated per
    sequence and do not include padding.
    """

    normalized = _normalize_sequences(sequences)
    if not normalized:
        return (
            normalized,
            np.zeros((0, 0), dtype=np.int32),
            np.zeros((0, len(AA_ORDER)), dtype=np.float32),
        )

    tokens = np.zeros((len(normalized), max(map(len, normalized))), dtype=np.int32)
    frequencies = np.zeros((len(normalized), len(AA_ORDER)), dtype=np.float32)

    for row, sequence in enumerate(normalized):
        encoded = np.fromiter(
            (AA_TO_INDEX[residue] for residue in sequence),
            dtype=np.int32,
            count=len(sequence),
        )
        tokens[row, : len(encoded)] = encoded
        counts = np.bincount(encoded, minlength=len(AA_ORDER) + 1)[1:]
        frequencies[row] = counts.astype(np.float32) / np.float32(len(sequence))

    return normalized, tokens, frequencies


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_model_assets(model_dir: str | Path, verify_checksums: bool = True) -> Path:
    """Validate the pinned model bundle and return its resolved directory."""

    directory = Path(model_dir).expanduser().resolve()
    missing = [name for name in EXPECTED_SHA256 if not (directory / name).is_file()]
    if missing:
        raise SolRNNAssetsError(
            f"Sol-RNN model assets are missing from {directory}: "
            f"{', '.join(missing)}."
        )

    if verify_checksums:
        mismatches = []
        for name, expected in EXPECTED_SHA256.items():
            observed = _file_sha256(directory / name)
            if observed != expected:
                mismatches.append(f"{name} (expected {expected}, observed {observed})")
        if mismatches:
            raise SolRNNAssetsError(
                "Sol-RNN asset checksum verification failed: " + "; ".join(mismatches)
            )
    return directory


def _build_model(weights_path: Path, device: str):
    """Rebuild the Keras 2.8 inference graph with Keras 3-compatible APIs."""

    try:
        import tensorflow as tf
        from tensorflow import keras
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise SolRNNAssetsError(
            "TensorFlow is required to run MahLooL/Sol-RNN."
        ) from exc

    # GPU/cuDNN and CPU LSTM kernels legitimately differ at roughly 1e-4 for
    # this legacy float32 model.  A fixed CPU placement keeps NSGA-II scores
    # comparable across machines and independent of which other TF model ran
    # earlier in the process.  Callers can explicitly override the device.
    with tf.device(device):
        sequence_input = keras.Input(shape=(None,), dtype="int32", name="input_3")
        x = keras.layers.Embedding(
            input_dim=21,
            output_dim=32,
            mask_zero=True,
            name="embedding_1",
        )(sequence_input)
        x = keras.layers.Bidirectional(
            keras.layers.LSTM(
                64,
                return_sequences=True,
                use_cudnn=False,
                name="lstm_2",
            ),
            name="bidirectional_2",
        )(x)
        x = keras.layers.Bidirectional(
            keras.layers.LSTM(
                64,
                return_sequences=False,
                use_cudnn=False,
                name="lstm_3",
            ),
            name="bidirectional_3",
        )(x)

        frequency_input = keras.Input(shape=(20,), dtype="float32", name="input_4")
        x = keras.layers.Concatenate(name="concatenate_1")([x, frequency_input])
        x = keras.layers.LayerNormalization(
            axis=1, epsilon=0.001, name="layer_normalization_3"
        )(x)
        x = keras.layers.Dense(64, activation="relu", name="dense_3")(x)
        x = keras.layers.LayerNormalization(
            axis=1, epsilon=0.001, name="layer_normalization_4"
        )(x)
        x = keras.layers.Dense(16, activation="relu", name="dense_4")(x)
        x = keras.layers.LayerNormalization(
            axis=1, epsilon=0.001, name="layer_normalization_5"
        )(x)
        output = keras.layers.Dense(1, activation="sigmoid", name="dense_5")(x)

        model = keras.Model(
            inputs=[sequence_input, frequency_input],
            outputs=output,
            name="sol-rnn-infer",
        )
        try:
            model.load_weights(weights_path)
        except Exception as exc:  # pragma: no cover - depends on Keras internals
            raise SolRNNAssetsError(
                f"Could not load official Sol-RNN weights from {weights_path}."
            ) from exc
    model.trainable = False
    return model, tf


class SolRNNPredictor:
    """Batch MahLooL/Sol-RNN predictor using the official frozen weights.

    The strict applicability domain follows the observed upstream training
    length range (19--198 residues).  Predictions outside that range are still
    returned but are marked ``in_domain=False`` and should not be trusted as a
    VAE-update signal.
    """

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        *,
        batch_size: int = 256,
        verify_checksums: bool = True,
        min_domain_length: int = 19,
        max_domain_length: int = 198,
        device: str = "/CPU:0",
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if min_domain_length <= 0 or max_domain_length < min_domain_length:
            raise ValueError("Invalid Sol-RNN applicability-domain length bounds.")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty TensorFlow device string.")

        self.model_dir = validate_model_assets(model_dir, verify_checksums)
        self.batch_size = int(batch_size)
        self.min_domain_length = int(min_domain_length)
        self.max_domain_length = int(max_domain_length)
        self.device = device
        self.cache_signature = {
            "adapter_source_sha256": _file_sha256(Path(__file__).resolve()),
            "upstream_commit": UPSTREAM_COMMIT,
            "model_weights_sha256": _file_sha256(
                self.model_dir / "model_weights.h5"
            ),
            "preprocessing_vocabulary": AA_ORDER,
            "min_domain_length": self.min_domain_length,
            "max_domain_length": self.max_domain_length,
            "device": self.device,
        }
        self.model, self._tf = _build_model(
            self.model_dir / "model_weights.h5", self.device
        )
        self.cache_signature["runtime_versions"] = {
            "tensorflow": str(self._tf.__version__),
            "keras": str(self._tf.keras.__version__),
            "numpy": str(np.__version__),
        }

    def _domain_status(
        self, sequences: tuple[str, ...]
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        in_domain = np.asarray(
            [
                self.min_domain_length <= len(sequence) <= self.max_domain_length
                for sequence in sequences
            ],
            dtype=bool,
        )
        reasons = []
        for sequence in sequences:
            if len(sequence) < self.min_domain_length:
                reasons.append(f"length_below_{self.min_domain_length}")
            elif len(sequence) > self.max_domain_length:
                reasons.append(f"length_above_{self.max_domain_length}")
            else:
                reasons.append("in_domain")
        return in_domain, tuple(reasons)

    def predict(self, sequences: Sequence[str] | str) -> SolRNNPrediction:
        """Return ``P(soluble)``, applicability flags, and ``F3=1-P`` arrays."""

        normalized, tokens, frequencies = encode_sequences(sequences)
        if not normalized:
            empty_float = np.empty(0, dtype=np.float32)
            return {
                "p_soluble": empty_float,
                "in_domain": np.empty(0, dtype=bool),
                "f3": empty_float.copy(),
                "sequences": normalized,
                "domain_reason": (),
            }

        outputs: list[np.ndarray] = []
        for start in range(0, len(normalized), self.batch_size):
            stop = min(start + self.batch_size, len(normalized))
            with self._tf.device(self.device):
                values = self.model(
                    [tokens[start:stop], frequencies[start:stop]], training=False
                )
            outputs.append(np.asarray(values, dtype=np.float32).reshape(-1))

        p_soluble = np.concatenate(outputs).astype(np.float32, copy=False)
        if not np.all(np.isfinite(p_soluble)):
            raise RuntimeError("Sol-RNN produced a non-finite solubility probability.")
        if np.any((p_soluble < 0.0) | (p_soluble > 1.0)):
            raise RuntimeError("Sol-RNN produced a probability outside [0, 1].")

        in_domain, reasons = self._domain_status(normalized)
        return {
            "p_soluble": p_soluble,
            "in_domain": in_domain,
            "f3": np.float32(1.0) - p_soluble,
            "sequences": normalized,
            "domain_reason": reasons,
        }

    __call__ = predict


__all__ = [
    "AA_ORDER",
    "AA_TO_INDEX",
    "DEFAULT_MODEL_DIR",
    "EXPECTED_SHA256",
    "InvalidPeptideSequenceError",
    "SolRNNAssetsError",
    "SolRNNPrediction",
    "SolRNNPredictor",
    "UPSTREAM_COMMIT",
    "encode_sequences",
    "validate_model_assets",
]
