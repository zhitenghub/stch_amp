from __future__ import annotations

import pytest

from stch_amp.vae.seq_vae import build_sequence_vae, masked_sparse_ce


def test_unconditional_decoder_reload_preserves_logits_and_latent_gradients(tmp_path):
    import numpy as np
    import tensorflow as tf
    from stch_amp.vae.seq_vae import load_decoder

    _, _, decoder = build_sequence_vae(
        max_length=6, latent_dim=3, model_dim=8, num_heads=2,
        feed_forward_dim=12, num_encoder_blocks=1, num_decoder_blocks=1, dropout=0.,
    )
    assert len(decoder.inputs) == 1
    latent = tf.Variable([[.1, .2, -.3]], dtype=tf.float32)
    def values(model):
        with tf.GradientTape() as tape:
            logits = model(latent, training=False)
            loss = tf.reduce_sum(tf.square(logits))
        return logits.numpy(), tape.gradient(loss, latent).numpy()
    expected_logits, expected_gradient = values(decoder)
    path = tmp_path / "decoder.keras"
    decoder.save(path)
    actual_logits, actual_gradient = values(load_decoder(str(path)))
    np.testing.assert_array_equal(actual_logits, expected_logits)
    np.testing.assert_array_equal(actual_gradient, expected_gradient)
    assert np.isfinite(actual_gradient).all() and np.any(actual_gradient != 0)


def test_residue_priority_does_not_hide_wrong_amino_acids_behind_correct_terminal():
    import tensorflow as tf
    from stch_amp.vae.seq_vae import reconstruction_terms
    tokens = tf.constant([[1, 2, 0, 0], [1, 2, 3, 4]], tf.int32)
    predicted = tf.constant([[5, 5, 0, 0], [5, 5, 5, 5]], tf.int32)
    logits = 10. * tf.one_hot(predicted, 21)
    residue, terminal, has_terminal, accuracy, terminal_accuracy = reconstruction_terms(tokens, logits)
    assert float(tf.reduce_mean(residue)) > 9.
    assert float(terminal[0]) < .01 and bool(has_terminal[0]) and not bool(has_terminal[1])
    assert float(tf.reduce_sum(accuracy)) == 0. and float(terminal_accuracy[0]) == 1.
    assert float(masked_sparse_ce(tokens, logits, residue_weight=.9)) > float(masked_sparse_ce(tokens, logits))


def test_vae_validation_exposes_content_and_terminal_metrics():
    import tensorflow as tf
    vae,_,_ = build_sequence_vae(max_length=4,latent_dim=2,model_dim=8,num_heads=2,
        feed_forward_dim=12,num_encoder_blocks=1,num_decoder_blocks=1,dropout=0.,residue_weight=.9,beta=.001)
    result = vae.test_step(tf.constant([[1,2,0,0],[3,4,5,6]],tf.int32))
    assert {'residue_loss','terminal_loss','residue_accuracy','terminal_accuracy','kl_loss'} <= set(result)
    assert all(bool(tf.math.is_finite(value)) for value in result.values())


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


def test_empty_replica_has_zero_loss_and_does_not_poison_validation_metrics():
    import tensorflow as tf
    vae, _, _ = build_sequence_vae(
        max_length=6, latent_dim=2, model_dim=8, num_heads=2,
        feed_forward_dim=12, num_encoder_blocks=1, num_decoder_blocks=1,
        dropout=0.,
    )
    tokens = tf.constant([[1, 2, 3, 0, 0, 0], [4, 5, 6, 7, 0, 0]])
    before = {name: float(value) for name, value in vae.test_step(tokens).items()}
    empty = tf.zeros((0, 6), dtype=tf.int32)
    for value in vae._compute_losses(empty, training=False):
        assert float(value) == 0.
    after = vae.test_step(empty)
    for name, value in after.items():
        assert bool(tf.math.is_finite(value))
        assert float(value) == pytest.approx(before[name], abs=1e-7)


def test_four_gpu_validation_preserves_a_tail_smaller_than_replica_count(four_gpu_strategy):
    import numpy as np
    import tensorflow as tf
    if four_gpu_strategy is None:
        pytest.skip("Requires four visible GPUs.")
    options = dict(max_length=6, latent_dim=2, model_dim=8, num_heads=2,
                   feed_forward_dim=12, num_encoder_blocks=1, num_decoder_blocks=1,
                   dropout=0.)
    single, _, _ = build_sequence_vae(**options)
    strategy = four_gpu_strategy
    with strategy.scope():
        mirrored, _, _ = build_sequence_vae(**options)
        mirrored(tf.zeros((1, 6), tf.int32))
        mirrored.set_weights(single.get_weights())
    tokens = np.array([
        [1, 2, 3, 0, 0, 0], [4, 5, 6, 7, 0, 0],
        [8, 9, 10, 11, 12, 0], [2, 4, 6, 8, 0, 0],
        [5, 10, 15, 0, 0, 0], [2, 3, 4, 0, 0, 0],
        [1, 2, 3, 4, 5, 6], [7, 8, 9, 0, 0, 0],
        [10, 11, 12, 0, 0, 0], [13, 14, 15, 0, 0, 0],
        [16, 17, 18, 19, 0, 0],
    ], dtype=np.int32)
    @tf.function
    def evaluate_shards(values):
        return strategy.run(mirrored.test_step, args=(values,))

    tf32_enabled = tf.config.experimental.tensor_float_32_execution_enabled()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    try:
        expected = single.test_step(tf.constant(tokens))
        for batch in (tokens[:8], tokens[8:]):
            shards = np.array_split(batch, 4)
            values = strategy.experimental_distribute_values_from_function(
                lambda context: tf.constant(shards[context.replica_id_in_sync_group]),
            )
            evaluate_shards(values)
    finally:
        tf.config.experimental.enable_tensor_float_32_execution(tf32_enabled)
    for metric in mirrored.metrics:
        assert bool(tf.math.is_finite(metric.result()))
        assert float(metric.result()) == pytest.approx(
            float(expected[metric.name]), rel=2e-5, abs=2e-6,
        )
    assert float(mirrored.total_loss_tracker.count.numpy()) == len(tokens)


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
