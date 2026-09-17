from __future__ import annotations

import pytest

from stch_amp.vae.seq_vae import build_sequence_vae, masked_sparse_ce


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


def test_four_gpu_gradient_matches_single_gpu_with_uneven_shards(four_gpu_strategy):
    """A global mean must not become four times larger or weight shards equally."""
    import numpy as np
    import tensorflow as tf

    from stch_amp.vae.seq_vae import SequenceVAE

    devices = tf.config.list_logical_devices("GPU")
    if len(devices) < 4:
        pytest.skip("Requires four visible GPUs.")

    class DeterministicVAE(SequenceVAE):
        def _compute_losses(self, data, *, training):
            return super()._compute_losses(data, training=False)

    def make_model():
        _, encoder, decoder = build_sequence_vae(
            max_length=6, latent_dim=2, model_dim=8, num_heads=2,
            feed_forward_dim=12, num_encoder_blocks=1, num_decoder_blocks=1,
            dropout=0.0,
        )
        model = DeterministicVAE(encoder, decoder)
        model.compile(optimizer=tf.keras.optimizers.SGD(0.01))
        model(tf.zeros((1, 6), tf.int32))
        model.optimizer.build(model.trainable_weights)
        return model

    single = make_model()
    strategy = four_gpu_strategy
    with strategy.scope():
        mirrored = make_model()
        mirrored.set_weights(single.get_weights())
    tokens = np.array([[1, 2, 3, 0, 0, 0], [4, 5, 6, 7, 0, 0],
                       [8, 9, 10, 11, 12, 0], [2, 4, 6, 8, 0, 0],
                       [5, 10, 15, 0, 0, 0]], dtype=np.int32)
    shards = np.array_split(tokens, 4)
    values = strategy.experimental_distribute_values_from_function(
        lambda context: tf.constant(shards[context.replica_id_in_sync_group])
    )
    @tf.function
    def distributed_step():
        return strategy.run(mirrored.train_step, args=(values,))

    tf32_enabled = tf.config.experimental.tensor_float_32_execution_enabled()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    try:
        single.train_step(tf.constant(tokens))
        distributed_step()
    finally:
        tf.config.experimental.enable_tensor_float_32_execution(tf32_enabled)
    for expected, actual in zip(single.trainable_weights, mirrored.trainable_weights):
        np.testing.assert_allclose(actual.numpy(), expected.numpy(), rtol=2e-5, atol=2e-6)
    assert float(single.total_loss_tracker.result()) == pytest.approx(
        float(mirrored.total_loss_tracker.result()), rel=2e-5,
    )
