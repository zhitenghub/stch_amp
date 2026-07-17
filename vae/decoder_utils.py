from __future__ import annotations

import numpy as np

from ..sequence.fasta_utils import PAD_TOKEN, VOCAB_SIZE, decode_tokens


def sample_decoder(
    decoder,
    z: np.ndarray,
    lengths: np.ndarray,
    temperature: float = 1.0,
    seed: int | None = None,
) -> list[str]:
    rng = np.random.default_rng(seed)
    logits = decoder.predict(z, verbose=0)
    logits = logits / max(temperature, 1e-6)
    logits[:, :, PAD_TOKEN] = -1e9
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)

    sequences: list[str] = []
    for row in range(probs.shape[0]):
        row_tokens = []
        for col in range(int(lengths[row])):
            token = rng.choice(np.arange(VOCAB_SIZE), p=probs[row, col])
            row_tokens.append(token)
        sequences.append(decode_tokens(row_tokens))
    return sequences
