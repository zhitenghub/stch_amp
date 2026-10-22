from __future__ import annotations

import numpy as np
import pytest

from stch_amp.vae.tchebycheff import (
    LatentGuidanceKernel,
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
        steps=3, min_steps=3,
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


@pytest.mark.parametrize(
    "flat,minimum,maximum,expected_steps",
    [(True, 10, 50, 10), (False, 10, 12, 12)],
)
def test_adaptive_steps_and_best_state(
    monkeypatch, flat, minimum, maximum, expected_steps,
):
    import tensorflow as tf
    import stch_amp.vae.tchebycheff as module

    def loss_from_latents(logits, lengths, predictor, preferences, config, **kwargs):
        del lengths, predictor, preferences, config
        per_row = tf.reduce_sum(tf.square(logits - 2.0), axis=1)
        if flat:
            per_row = per_row * 0.0 + 1.0
        return tf.reduce_mean(per_row), tf.stack([per_row, per_row], axis=1), tf.zeros((tf.shape(logits)[0], 1), tf.int32)

    monkeypatch.setattr(module, "property_loss_from_logits", loss_from_latents)
    result = optimize_latents(
        lambda z, training=False: z,
        object(),
        np.zeros((2, 2), dtype=np.float32),
        np.ones(2, dtype=np.int32),
        TchebycheffConfig(
            steps=maximum, min_steps=minimum, patience=5,
            distance_weight=0.0, max_rms_displacement=10.0,
            show_progress=False,
        ),
    )
    assert result.actual_steps == expected_steps
    assert len(result.history) == expected_steps
    assert result.stop_reason == ("converged" if flat else "max_steps")
    expected_loss = 1.0 if flat else np.square(result.latents - 2.0).sum(axis=1).mean()
    assert result.best_loss == pytest.approx(expected_loss)
    assert result.best_loss <= result.initial_loss
    assert result.best_step == (0 if flat else expected_steps)


@pytest.mark.parametrize("plateau,expected_steps", [(False, 10), (True, 8)])
def test_early_stopping_accumulates_small_improvements(plateau, expected_steps):
    import tensorflow as tf

    class Kernel:
        config = None

        def evaluate(self, latents, initial, lengths, preferences, seeds):
            del initial, lengths, preferences, seeds
            self.calls += 1
            step = min(self.calls, 3) if plateau else self.calls
            loss = 1.0 - step * 0.0004
            return tf.constant([loss, loss, 0., loss, loss, 0., 0.]), tf.zeros((1, 1), tf.int32)

        def gradient(self, *args):
            return tf.zeros_like(args[0]), tf.constant(True)

    decoder, predictor = object(), object()
    config = TchebycheffConfig(
        steps=10, min_steps=1, patience=5, min_relative_improvement=0.001,
        guidance_input_mode="soft", show_progress=False,
    )
    kernel = Kernel()
    kernel.decoder, kernel.predictor, kernel.config = decoder, predictor, config
    kernel.latent_dim, kernel.calls = 1, -1
    result = optimize_latents(
        decoder, predictor, np.zeros((1, 1), np.float32),
        np.ones(1, np.int32), config, kernel=kernel,
    )
    assert result.actual_steps == expected_steps
    assert result.best_step == (3 if plateau else 10)
    assert result.stop_reason == ("converged" if plateau else "max_steps")


def test_hard_property_scoring_retains_nonzero_gradients():
    import tensorflow as tf

    class Predictor:
        def guidance_objectives(self, probabilities, lengths):
            del lengths
            tf.debugging.assert_equal(probabilities, tf.round(probabilities))
            score = -tf.reduce_mean(probabilities[:, :, 1], axis=1)
            return tf.stack([score, score], axis=1)

    logits = tf.Variable(tf.zeros((2, 4, 21)))
    with tf.GradientTape() as tape:
        loss, _ = property_loss_from_logits(
            logits, tf.constant([4, 4]), Predictor(), tf.constant([[.5, .5], [.5, .5]]),
            TchebycheffConfig(), input_mode="hard_straight_through",
            row_seeds=tf.constant([11, 12], tf.int64),
        )
    gradient = tape.gradient(loss, logits).numpy()
    assert np.isfinite(gradient).all()
    assert np.any(gradient != 0)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("input_mode", ["soft", "hard_straight_through"])
def test_property_loss_skips_empty_rows_without_changing_valid_gradients(compiled, input_mode):
    import tensorflow as tf

    class Predictor:
        def guidance_objectives(self, probabilities, lengths):
            tf.debugging.assert_positive(lengths)
            tf.debugging.assert_positive(tf.shape(lengths)[0])
            mask = tf.sequence_mask(lengths, 4, dtype=tf.float32)
            score = tf.reduce_sum(probabilities[:, :, 1] * mask, axis=1)
            return tf.stack([-score, score * .3], axis=1)

    config = TchebycheffConfig(show_progress=False)
    predictor = Predictor()

    def evaluate(logits, lengths, preferences, seeds):
        with tf.GradientTape() as tape:
            tape.watch(logits)
            loss, objectives, tokens = property_loss_from_logits(
                logits, lengths, predictor, preferences, config,
                input_mode=input_mode, row_seeds=seeds, return_tokens=True,
            )
        return loss, objectives, tokens, tape.gradient(loss, logits)

    if compiled:
        evaluate = tf.function(evaluate, autograph=False)
    logits = tf.constant(np.random.default_rng(53).normal(size=(3, 4, 21)), tf.float32)
    lengths = tf.constant([4, 0, 2])
    preferences = preference_tensor(3, config, offset=4)
    seeds = tf.constant([11, 12, 13], tf.int64)
    indices = tf.constant([0, 2])
    actual = evaluate(logits, lengths, preferences, seeds)
    expected = evaluate(*(tf.gather(value, indices) for value in (logits, lengths, preferences, seeds)))

    # Empty rows remain in the proposal budget, so loss and gradients retain
    # their original per-proposal normalization and preference/seed assignment.
    assert float(actual[0]) == pytest.approx(float(expected[0]) * 2 / 3)
    np.testing.assert_allclose(tf.gather(actual[1], indices), expected[1], atol=1e-6)
    np.testing.assert_allclose(tf.gather(actual[3], indices), expected[3] * 2 / 3, atol=1e-6)
    np.testing.assert_array_equal(actual[3][1], 0.)
    assert bool(tf.reduce_any(actual[3] != 0))
    if input_mode == "hard_straight_through":
        np.testing.assert_array_equal(tf.gather(actual[2], indices), expected[2])


@pytest.mark.parametrize("compiled", [False, True])
def test_all_empty_guidance_never_calls_predictor(compiled):
    import tensorflow as tf

    class Decoder:
        def __call__(self, latents, training=False):
            value = latents[:, None, :1]
            return tf.tile(tf.concat([value, tf.zeros((tf.shape(latents)[0], 1, 20))], axis=2), [1, 4, 1])

    class Predictor:
        def guidance_objectives(self, probabilities, lengths):
            pytest.fail("All-empty guidance must not trace or call the predictor")

    decoder, predictor = Decoder(), Predictor()
    config = TchebycheffConfig(steps=2, min_steps=1, show_progress=False)
    kernel = LatentGuidanceKernel(decoder, predictor, config, 2, compiled=compiled)
    latents = np.ones((2, 2), np.float32)
    seeds = np.asarray([71, 72], np.int64)
    result = optimize_latents(decoder, predictor, latents, np.zeros(2, np.int32), config,
                             kernel=kernel, row_seeds=seeds)

    assert result.applied
    assert result.scored_sequences == ("", "")
    np.testing.assert_array_equal(result.latents, latents)
    np.testing.assert_array_equal(result.row_seeds, seeds)
    np.testing.assert_array_equal(result.best_steps, 0)
    assert np.isfinite(result.initial_loss)
    assert np.isfinite(result.final_mean_objectives).all()


@pytest.mark.parametrize("lengths", [(4, 5), (4, 0), (0, 0)])
def test_compiled_guidance_with_prott5_gradient_bridge(lengths):
    import tensorflow as tf
    from stch_amp.predictors.prott5 import tensorflow_embeddings

    class Client:
        forward_calls = 0
        backward_calls = 0

        def embeddings(self, probabilities, sizes):
            self.forward_calls += 1
            assert np.all(np.asarray(sizes) > 0)
            values = np.asarray(probabilities, dtype=np.float32)
            return np.repeat(values[:, :, 1:2], 1024, axis=2)

        def vjp(self, probabilities, sizes, upstream):
            self.backward_calls += 1
            assert np.all(np.asarray(sizes) > 0)
            gradient = np.zeros_like(np.asarray(probabilities))
            gradient[:, :, 1] = np.asarray(upstream).sum(axis=2)
            return gradient

    client = Client()

    class Predictor:
        def guidance_objectives(self, probabilities, sizes):
            embeddings = tensorflow_embeddings(client, probabilities, sizes)
            mic = tf.reduce_mean(embeddings[:, :, 0], axis=1)
            hc50 = tf.reduce_mean(probabilities[:, :, 2], axis=1)
            return tf.stack([-mic, hc50], axis=1)

    inputs = tf.keras.Input((2,))
    logits = tf.keras.layers.Dense(40 * 21, kernel_initializer=tf.keras.initializers.GlorotUniform(seed=83))(inputs)
    decoder = tf.keras.Model(inputs, tf.keras.layers.Reshape((40, 21))(logits))
    predictor = Predictor()
    config = TchebycheffConfig(steps=2, min_steps=2, show_progress=False)
    kernel = LatentGuidanceKernel(decoder, predictor, config, 2,
        mask_empty_rows=0 in lengths)
    latents = np.asarray([[.1, -.2], [.3, -.4]], np.float32)
    result = optimize_latents(decoder, predictor, latents, np.asarray(lengths), config, kernel=kernel)
    assert result.applied and np.isfinite(result.latents).all()
    empty = np.asarray(lengths) == 0
    np.testing.assert_array_equal(result.latents[empty], latents[empty])
    assert (client.forward_calls > 0) == any(lengths)
    assert (client.backward_calls > 0) == any(lengths)


def test_rollback_preserves_small_improvements_and_final_step(monkeypatch):
    import tensorflow as tf
    import stch_amp.vae.tchebycheff as module

    def quadratic(logits, lengths, predictor, preferences, config, **kwargs):
        del lengths, predictor, preferences, config
        values = tf.reduce_sum(tf.square(logits - 0.1), axis=1)
        return tf.reduce_mean(values), tf.stack([values, values], axis=1), tf.zeros((tf.shape(logits)[0], 1), tf.int32)

    monkeypatch.setattr(module, "property_loss_from_logits", quadratic)
    result = optimize_latents(
        lambda z, training=False: z, object(),
        np.zeros((1, 1), dtype=np.float32), np.ones(1, dtype=np.int32),
        TchebycheffConfig(
            steps=10, min_steps=10, learning_rate=0.1,
            distance_weight=0.0, max_rms_displacement=1.0,
            show_progress=False,
        ),
    )
    losses = [result.initial_loss, *(row.loss for row in result.history)]
    assert result.best_loss == min(losses)
    assert result.best_step == int(np.argmin(losses))
    assert result.best_loss == pytest.approx(float(np.square(result.latents - 0.1).mean()))
    assert result.best_loss < result.final_loss


@pytest.mark.parametrize("kwargs", [
    {"steps": 0}, {"min_steps": 51}, {"patience": 0},
    {"min_relative_improvement": float("nan")},
])
def test_adaptive_configuration_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        TchebycheffConfig(**kwargs)


@pytest.mark.parametrize("failure", ["gradient", "loss"])
def test_numerical_failure_returns_original_latents(monkeypatch, failure):
    import tensorflow as tf
    import stch_amp.vae.tchebycheff as module

    calls = 0

    def unstable_loss(logits, lengths, predictor, preferences, config, **kwargs):
        nonlocal calls
        del lengths, predictor, preferences, config
        calls += 1
        value = tf.reduce_mean(tf.square(logits - 1.0))
        if failure == "loss" and calls == 3:
            value = value * float("nan")
        elif failure == "gradient" and calls == 4:
            value = tf.sqrt(tf.reduce_sum(tf.square(logits - tf.stop_gradient(logits))))
        return value, tf.ones((1, 2)) * value, tf.zeros((tf.shape(logits)[0], 1), tf.int32)

    monkeypatch.setattr(module, "property_loss_from_logits", unstable_loss)
    initial = np.zeros((1, 2), dtype=np.float32)
    result = optimize_latents(
        lambda z, training=False: z, object(), initial,
        np.ones(1, dtype=np.int32), TchebycheffConfig(show_progress=False),
    )
    assert not result.applied
    assert result.reason in ("nonfinite_loss", "nonfinite_or_missing_gradient")
    np.testing.assert_array_equal(result.latents, initial)
    assert result.max_rms_displacement == 0.0


def test_compiled_guidance_matches_eager_and_resets_between_batches():
    import tensorflow as tf

    tf.keras.utils.set_random_seed(37)
    inputs = tf.keras.Input((3,))
    logits = tf.keras.layers.Reshape((4, 21))(
        tf.keras.layers.Dense(84)(inputs)
    )
    decoder = tf.keras.Model(inputs, logits)

    class Predictor:
        def guidance_objectives(self, probabilities, lengths):
            mask = tf.sequence_mask(lengths, 4, dtype=tf.float32)
            score = tf.reduce_sum(probabilities[:, :, 1] * mask, axis=1)
            return tf.stack([-score, score * 0.3], axis=1)

    predictor = Predictor()
    config = TchebycheffConfig(steps=12, show_progress=False)
    kernel = LatentGuidanceKernel(decoder, predictor, config, 3)
    weights_before = [weight.copy() for weight in decoder.get_weights()]
    rng = np.random.default_rng(37)
    for count in (4, 1, 4):
        latents = rng.normal(size=(count, 3)).astype(np.float32)
        lengths = rng.integers(1, 5, size=count, dtype=np.int32)
        expected = optimize_latents(decoder, predictor, latents, lengths, config)
        actual = optimize_latents(
            decoder, predictor, latents, lengths, config, kernel=kernel,
        )
        repeated = optimize_latents(
            decoder, predictor, latents, lengths, config, kernel=kernel,
        )
        np.testing.assert_allclose(actual.latents, expected.latents, atol=2e-6)
        np.testing.assert_array_equal(actual.latents, repeated.latents)
        assert actual.actual_steps == expected.actual_steps
        assert actual.best_step == expected.best_step
        assert actual.stop_reason == expected.stop_reason
        assert actual.best_loss == pytest.approx(expected.best_loss, abs=1e-6)
    assert kernel.gradient.experimental_get_tracing_count() == 1
    assert kernel.evaluate.experimental_get_tracing_count() == 1
    for before, after in zip(weights_before, decoder.get_weights()):
        np.testing.assert_array_equal(before, after)
    decoder.set_weights([weight + 0.1 for weight in weights_before])
    expected = optimize_latents(decoder, predictor, latents, lengths, config)
    actual = optimize_latents(decoder, predictor, latents, lengths, config, kernel=kernel)
    np.testing.assert_allclose(actual.latents, expected.latents, atol=2e-6)


@pytest.mark.parametrize("failure", ["gradient", "loss"])
def test_compiled_numerical_failure_rolls_back(monkeypatch, failure):
    import tensorflow as tf
    import stch_amp.vae.tchebycheff as module

    calls = tf.Variable(0, dtype=tf.int32, trainable=False)

    def unstable_loss(logits, lengths, predictor, preferences, config, **kwargs):
        del lengths, predictor, preferences, config
        call = calls.assign_add(1)
        value = tf.reduce_mean(tf.square(logits - 1.0))
        if failure == "loss":
            value = tf.cond(call == 3, lambda: value * float("nan"), lambda: value)
        else:
            value = tf.cond(
                call == 4,
                lambda: tf.sqrt(tf.reduce_sum(tf.square(logits - tf.stop_gradient(logits)))),
                lambda: value,
            )
        return value, tf.ones((tf.shape(logits)[0], 2)) * value, tf.zeros((tf.shape(logits)[0], 1), tf.int32)

    monkeypatch.setattr(module, "property_loss_from_logits", unstable_loss)
    decoder = lambda z, training=False: z
    predictor = object()
    config = TchebycheffConfig(show_progress=False)
    kernel = LatentGuidanceKernel(decoder, predictor, config, 2)
    initial = np.zeros((1, 2), dtype=np.float32)
    result = optimize_latents(
        decoder, predictor, initial, np.ones(1, dtype=np.int32), config, kernel=kernel,
    )
    assert not result.applied
    assert result.reason == (
        "nonfinite_loss" if failure == "loss" else "nonfinite_or_missing_gradient"
    )
    np.testing.assert_array_equal(result.latents, initial)


def test_discrete_row_sampling_is_exact_one_hot_and_independent_of_shards():
    import tensorflow as tf
    from stch_amp.vae.decoder_utils import hard_decoder_inputs

    logits = tf.Variable(np.random.default_rng(91).normal(size=(5, 7, 21)).astype(np.float32))
    seeds = tf.constant([1, 29, 2**31 + 9, 2**32 - 1, 61], tf.int64)
    with tf.GradientTape() as tape:
        inputs, tokens = hard_decoder_inputs(logits, temperature=.85, row_seeds=seeds)
        loss = tf.reduce_sum(inputs[:, :, 1])
    gradient = tape.gradient(loss, logits)
    assert np.isfinite(gradient.numpy()).all() and np.any(gradient.numpy() != 0.)
    np.testing.assert_array_equal(inputs.numpy(), tf.one_hot(tokens, 21).numpy())
    assert np.all(tokens.numpy() > 0)
    chunks = [hard_decoder_inputs(logits[start:stop], temperature=.85, row_seeds=seeds[start:stop])[1]
              for start, stop in ((0, 2), (2, 5))]
    np.testing.assert_array_equal(tokens.numpy(), tf.concat(chunks, axis=0).numpy())
    permutation = [4, 0, 2, 1, 3]
    reordered = hard_decoder_inputs(tf.gather(logits, permutation), temperature=.85,
                                    row_seeds=tf.gather(seeds, permutation))[1]
    np.testing.assert_array_equal(reordered.numpy(), tokens.numpy()[permutation])


@pytest.mark.parametrize("temperature", [0., -1., float("nan")])
def test_discrete_sampling_rejects_invalid_temperature(temperature):
    import tensorflow as tf
    from stch_amp.vae.decoder_utils import hard_decoder_inputs

    with pytest.raises(ValueError, match="temperature"):
        hard_decoder_inputs(tf.zeros((1, 4, 21)), temperature=temperature,
                            row_seeds=tf.constant([91], tf.int64))


def test_best_loss_is_bound_to_retained_sequences_and_lengths():
    import tensorflow as tf
    from stch_amp.predictors.property_model import one_hot_inputs

    tf.keras.utils.set_random_seed(19)
    inputs = tf.keras.Input((3,))
    decoder = tf.keras.Model(inputs, tf.keras.layers.Reshape((4, 21))(tf.keras.layers.Dense(84)(inputs)))

    class Predictor:
        def guidance_objectives(self, probabilities, lengths):
            mask = tf.sequence_mask(lengths, 4, dtype=tf.float32)
            score = tf.reduce_sum(probabilities[:, :, 1] * mask, axis=1)
            return tf.stack([tf.square(score - 2.), tf.square(score)], axis=1)

    predictor = Predictor()
    config = TchebycheffConfig(steps=3, min_steps=3, show_progress=False)
    latents = np.random.default_rng(9).normal(size=(3, 3)).astype(np.float32)
    lengths = np.asarray([2, 3, 4], np.int32)
    result = optimize_latents(decoder, predictor, latents, lengths, config, row_seeds=np.asarray([91, 52, 78]))
    assert [len(sequence) for sequence in result.scored_sequences] == lengths.tolist()
    hard, hard_lengths = one_hot_inputs(result.scored_sequences, 4)
    property_loss = smooth_tchebycheff_loss(
        predictor.guidance_objectives(tf.constant(hard), tf.constant(hard_lengths)),
        preference_tensor(3, config), ideal_point=config.ideal_point,
        temperature=config.smooth_temperature,
    )
    actual_loss = float(property_loss) + config.distance_weight * np.mean(np.square(result.latents - latents))
    assert result.best_loss == pytest.approx(actual_loss, abs=1e-6)
    assert result.best_loss <= result.initial_loss
    np.testing.assert_array_equal(result.best_steps, result.best_step)
    repeated = optimize_latents(decoder, predictor, latents, lengths, config, row_seeds=result.row_seeds)
    assert repeated.scored_sequences == result.scored_sequences
