from __future__ import annotations

import numpy as np
import pytest

from amp_iterative_gen.vae.tchebycheff import (
    TchebycheffConfig,
    optimize_latents,
    preference_tensor,
    property_loss_from_logits,
    smooth_tchebycheff_loss,
)


def test_preference_vectors_are_normalized_and_repeated():
    config = TchebycheffConfig(
        preference_vectors=((1.0, 3.0), (2.0, 2.0)),
        show_progress=False,
    )
    values = preference_tensor(3, config).numpy()

    assert np.allclose(values.sum(axis=1), 1.0)
    assert np.allclose(values[0], [0.25, 0.75])
    assert np.allclose(values[2], values[0])
    assert config.ideal_point == (0.0, 0.0)


def test_default_configuration_covers_five_tradeoff_directions():
    assert TchebycheffConfig().preference_vectors == (
        (0.20, 0.80),
        (0.35, 0.65),
        (0.50, 0.50),
        (0.65, 0.35),
        (0.80, 0.20),
    )


def test_smooth_tchebycheff_prefers_smaller_objectives():
    tf = pytest.importorskip("tensorflow")
    preferences = tf.constant([[0.5, 0.5]], dtype=tf.float32)
    better = smooth_tchebycheff_loss(
        tf.constant([[-1.0, -1.0]]),
        preferences,
        ideal_point=(-2.0, -2.0),
        temperature=0.1,
    )
    worse = smooth_tchebycheff_loss(
        tf.constant([[1.0, 1.0]]),
        preferences,
        ideal_point=(-2.0, -2.0),
        temperature=0.1,
    )

    assert float(better.numpy()) < float(worse.numpy())


def test_property_loss_masks_padding_like_discrete_sampling():
    tf = pytest.importorskip("tensorflow")

    class Predictor:
        probabilities = None

        def guidance_objectives(self, probabilities, lengths):
            del lengths
            self.probabilities = probabilities
            values = tf.reduce_mean(probabilities[:, :, 1], axis=1)
            return tf.stack([-values, -values], axis=1)

    predictor = Predictor()
    logits = tf.zeros((1, 4, 21), dtype=tf.float32)
    property_loss_from_logits(
        logits,
        tf.constant([4], dtype=tf.int32),
        predictor,
        tf.constant([[0.5, 0.5]], dtype=tf.float32),
        TchebycheffConfig(show_progress=False),
    )

    assert predictor.probabilities is not None
    assert np.allclose(predictor.probabilities.numpy()[:, :, 0], 0.0)


def test_latent_guidance_updates_z_with_bounded_displacement():
    tf = pytest.importorskip("tensorflow")

    class Decoder:
        def __call__(self, latents, training=False):
            del training
            value = latents[:, None, :1]
            one_position = tf.concat(
                [value, tf.zeros((tf.shape(latents)[0], 1, 20))],
                axis=2,
            )
            return tf.tile(one_position, [1, 4, 1])

    class Predictor:
        def guidance_objectives(self, probabilities, lengths):
            del lengths
            score = -tf.reduce_mean(probabilities[:, :, 0], axis=1)
            return tf.stack([score, score], axis=1)

    config = TchebycheffConfig(
        steps=3,
        learning_rate=0.05,
        max_rms_displacement=0.2,
        decoder_temperature=1.0,
        show_progress=False,
    )
    result = optimize_latents(
        Decoder(),
        Predictor(),
        np.zeros((3, 2), dtype=np.float32),
        np.asarray([4, 4, 4], dtype=np.int32),
        config,
    )

    assert result.applied
    assert result.latents.shape == (3, 2)
    assert result.max_rms_displacement <= 0.2 + 1e-6
    assert len(result.history) == 3


def test_latent_guidance_rejects_invalid_gradient_scale():
    with pytest.raises(ValueError, match="gradient_scale"):
        optimize_latents(
            object(),
            object(),
            np.zeros((1, 2), dtype=np.float32),
            np.asarray([4], dtype=np.int32),
            TchebycheffConfig(show_progress=False),
            gradient_scale=0.0,
        )
