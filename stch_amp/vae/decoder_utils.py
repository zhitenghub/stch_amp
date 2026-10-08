from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import tensorflow as tf

from ..sequence.fasta_utils import PAD_TOKEN, VOCAB_SIZE, decode_tokens


DECODER_LENGTH_MODE = "learned_terminal_padding_v1"


def hard_decoder_inputs(
    logits: tf.Tensor,
    *,
    temperature: float,
    row_seeds: tf.Tensor,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Sample row-stable amino acids with a straight-through gradient.

    Each row owns its Gumbel noise, independent of batch boundaries and other
    rows' lengths. Forward values are exactly one-hot; gradients are a biased
    soft-probability estimate. Length masking remains the caller's responsibility.
    """
    import tensorflow as tf

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite.")
    values = tf.convert_to_tensor(logits, dtype=tf.float32)
    seeds = tf.convert_to_tensor(row_seeds, dtype=tf.int64)
    tf.debugging.assert_rank(values, 3)
    tf.debugging.assert_equal(tf.shape(values)[-1], VOCAB_SIZE)
    tf.debugging.assert_equal(tf.shape(seeds), tf.shape(values)[:1])
    tf.debugging.assert_greater_equal(seeds, tf.constant(0, tf.int64))
    tf.debugging.assert_less_equal(seeds, tf.constant(2**32 - 1, tf.int64))
    scaled = values / tf.cast(temperature, values.dtype)
    scaled = tf.concat([
        tf.fill(tf.shape(scaled[..., :1]), tf.cast(-1e9, scaled.dtype)),
        scaled[..., 1:],
    ], axis=-1)
    probabilities = tf.nn.softmax(scaled, axis=-1)

    def row_noise(seed: tf.Tensor) -> tf.Tensor:
        seed_pair = tf.cast(tf.stack([
            tf.bitwise.bitwise_and(seed, tf.constant(2**31 - 1, tf.int64)),
            tf.bitwise.right_shift(seed, 31),
        ]), tf.int32)
        uniform = tf.random.stateless_uniform(
            tf.shape(values)[1:], seed=seed_pair,
            minval=1e-6, maxval=1.0 - 1e-6, dtype=values.dtype,
        )
        return -tf.math.log(-tf.math.log(uniform))

    noise = tf.map_fn(
        row_noise, seeds,
        fn_output_signature=tf.TensorSpec((None, VOCAB_SIZE), tf.float32),
    )
    tokens = tf.argmax(scaled + noise, axis=-1, output_type=tf.int32)
    hard = tf.one_hot(tokens, VOCAB_SIZE, dtype=probabilities.dtype)
    return hard + (probabilities - tf.stop_gradient(probabilities)), tokens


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
    row_seeds: np.ndarray | list[int] | tuple[int, ...] | None = None,
    sampling_mode: str = "categorical",
    conditions: np.ndarray | None = None,
) -> list[str]:
    if sampling_mode not in {"categorical", "stateless_gumbel"}:
        raise ValueError("sampling_mode must be categorical or stateless_gumbel.")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite.")
    rng = np.random.default_rng(seed)
    decoder_inputs = z
    if len(getattr(decoder, "inputs", [])) == 2:
        if conditions is None:
            raise ValueError("Conditional decoder requires explicit activity conditions.")
        values = np.asarray(conditions, dtype=np.float32)
        if values.shape != (len(z), 6) or not np.isin(values, (0., 1.)).all() or (values[:, :3] > values[:, 3:]).any():
            raise ValueError("Conditions must be aligned binary low-MIC flags and observation masks.")
        decoder_inputs = [z, values]
    elif conditions is not None:
        raise ValueError("Unconditional decoder cannot consume activity conditions.")
    logits = np.asarray(decoder.predict(decoder_inputs, verbose=0))
    if row_seeds is not None:
        row_seeds_array = np.asarray(row_seeds)
        if row_seeds_array.shape != (len(logits),):
            raise ValueError("row_seeds must align with Decoder logits.")
        if not np.issubdtype(row_seeds_array.dtype, np.integer):
            raise TypeError("row_seeds must contain integers.")
        row_rngs = [np.random.default_rng(int(value)) for value in row_seeds_array]
    else:
        row_rngs = [np.random.default_rng(seed)] * len(logits)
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
    if sampling_mode == "stateless_gumbel":
        if row_seeds is None:
            raise ValueError("stateless_gumbel sampling requires row_seeds.")
        _, tokens = hard_decoder_inputs(
            logits, temperature=temperature,
            row_seeds=np.asarray(row_seeds, dtype=np.int64),
        )
        return [
            decode_tokens(row[:int(length)])
            for row, length in zip(tokens.numpy(), decoded_lengths, strict=True)
        ]
    logits = logits / max(temperature, 1e-6)
    logits[:, :, PAD_TOKEN] = -1e9
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)

    sequences: list[str] = []
    for row in range(probs.shape[0]):
        row_tokens = []
        for col in range(int(decoded_lengths[row])):
            token = row_rngs[row].choice(np.arange(VOCAB_SIZE), p=probs[row, col])
            row_tokens.append(token)
        sequences.append(decode_tokens(row_tokens))
    return sequences


__all__ = [
    "DECODER_LENGTH_MODE",
    "hard_decoder_inputs",
    "infer_decoder_lengths",
    "sample_decoder",
]
