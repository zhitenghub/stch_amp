from __future__ import annotations

import pytest

from amp_iterative_gen.vae.seq_vae import build_sequence_vae, masked_sparse_ce


def test_validation_loss_uses_deterministic_latent_mean():
    tf = pytest.importorskip("tensorflow")
    vae, _, _ = build_sequence_vae(
        max_length=6,
        latent_dim=3,
        model_dim=8,
        num_heads=2,
        feed_forward_dim=12,
        num_encoder_blocks=1,
        num_decoder_blocks=1,
        dropout=0.0,
    )
    tokens = tf.constant([[1, 2, 3, 0, 0, 0], [4, 5, 6, 7, 0, 0]])

    first = vae._compute_losses(tokens, training=False)
    second = vae._compute_losses(tokens, training=False)

    for left, right in zip(first, second, strict=True):
        assert float(left) == pytest.approx(float(right), abs=1e-7)


def test_validation_reconstruction_matches_decoder_of_latent_mean():
    tf = pytest.importorskip("tensorflow")
    vae, encoder, decoder = build_sequence_vae(
        max_length=6,
        latent_dim=3,
        model_dim=8,
        num_heads=2,
        feed_forward_dim=12,
        num_encoder_blocks=1,
        num_decoder_blocks=1,
        dropout=0.0,
    )
    tokens = tf.constant([[1, 2, 3, 0, 0, 0], [4, 5, 6, 7, 0, 0]])

    _, observed_reconstruction, _ = vae._compute_losses(tokens, training=False)
    z_mean, _, _ = encoder(tokens, training=False)
    expected_reconstruction = masked_sparse_ce(
        tokens,
        decoder(z_mean, training=False),
    )

    assert float(observed_reconstruction) == pytest.approx(
        float(expected_reconstruction),
        abs=1e-7,
    )


def test_reconstruction_loss_learns_the_terminal_region():
    tf = pytest.importorskip("tensorflow")
    tokens = tf.constant([[1, 2, 0, 0]], dtype=tf.int32)
    baseline_logits = tf.zeros((1, 4, 21), dtype=tf.float32)
    terminal_logits = tf.tensor_scatter_nd_update(
        baseline_logits,
        indices=tf.constant([[0, 2, 0], [0, 3, 0]]),
        updates=tf.constant([10.0, 10.0]),
    )

    baseline = masked_sparse_ce(tokens, baseline_logits)
    improved = masked_sparse_ce(tokens, terminal_logits)

    assert float(improved) < float(baseline)
