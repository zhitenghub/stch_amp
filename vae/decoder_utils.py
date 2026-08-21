from __future__ import annotations

import numpy as np

from ..sequence.fasta_utils import PAD_TOKEN, VOCAB_SIZE, decode_tokens


DECODER_LENGTH_MODE = "learned_terminal_padding_v1"


def infer_decoder_lengths(logits: np.ndarray) -> np.ndarray:
    """Infer peptide lengths from the Decoder's first terminal prediction.

    The VAE uses ``PAD_TOKEN`` as the terminal class.  A sequence ends at the
    first position where that class is the most likely token; if no terminal
    position is predicted, the Decoder width is the technical upper bound.
    """

    values = np.asarray(logits)
    if values.ndim != 3 or values.shape[2] != VOCAB_SIZE:
        raise ValueError(
            f"logits must have shape [N, L, {VOCAB_SIZE}]."
        )
    if values.shape[1] < 1:
        raise ValueError("Decoder logits must contain at least one position.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Decoder logits contain a non-finite value.")
    predicted_tokens = np.argmax(values, axis=-1)
    terminal_mask = predicted_tokens == PAD_TOKEN
    has_terminal = np.any(terminal_mask, axis=1)
    first_terminal = np.argmax(terminal_mask, axis=1)
    return np.where(
        has_terminal,
        first_terminal,
        values.shape[1],
    ).astype(np.int32)


def sample_decoder(
    decoder,
    z: np.ndarray,
    lengths: np.ndarray | None = None,
    temperature: float = 1.0,
    seed: int | None = None,
) -> list[str]:
    rng = np.random.default_rng(seed)
    logits = np.asarray(decoder.predict(z, verbose=0))
    if lengths is None:
        decoded_lengths = infer_decoder_lengths(logits)
    else:
        decoded_lengths = np.asarray(lengths, dtype=np.int32)
        if decoded_lengths.shape != (len(logits),):
            raise ValueError("lengths must align with Decoder logits.")
        if np.any(decoded_lengths < 0) or np.any(
            decoded_lengths > logits.shape[1]
        ):
            raise ValueError("lengths must fit within the Decoder width.")
    logits = logits / max(temperature, 1e-6)
    logits[:, :, PAD_TOKEN] = -1e9
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)

    sequences: list[str] = []
    for row in range(probs.shape[0]):
        row_tokens = []
        for col in range(int(decoded_lengths[row])):
            token = rng.choice(np.arange(VOCAB_SIZE), p=probs[row, col])
            row_tokens.append(token)
        sequences.append(decode_tokens(row_tokens))
    return sequences


__all__ = [
    "DECODER_LENGTH_MODE",
    "infer_decoder_lengths",
    "sample_decoder",
]
