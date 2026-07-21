from __future__ import annotations

import numpy as np
import pytest

from amp_iterative_gen.vae.latent_hypervolume import (
    LatentHypervolumeConfig,
    load_property_surrogate,
    optimize_latents,
    random_direction_hypervolume,
    sample_positive_directions,
)


def _linear_surrogate(latent_dim: int = 2):
    from tensorflow import keras

    inputs = keras.Input(shape=(latent_dim,))
    outputs = keras.layers.Dense(
        3,
        kernel_initializer="ones",
        bias_initializer="zeros",
    )(inputs)
    return keras.Model(inputs, outputs)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("steps", 0),
        ("learning_rate", 0.0),
        ("direction_samples", 0),
        ("distance_weight", -0.1),
        ("max_rms_displacement", 0.0),
        ("reference_point", (0.0, 0.0)),
    ],
)
def test_config_rejects_invalid_values(field, value):
    values = {field: value}
    with pytest.raises((TypeError, ValueError)):
        LatentHypervolumeConfig(**values)


def test_positive_directions_are_repeatable_and_normalized():
    first = sample_positive_directions(128, seed=17)
    repeated = sample_positive_directions(128, seed=17)

    np.testing.assert_array_equal(first, repeated)
    assert np.all(first >= 0.0)
    np.testing.assert_allclose(
        np.linalg.norm(first, axis=1),
        np.ones(128),
        atol=1e-6,
    )


def test_hypervolume_is_order_invariant_and_increases_with_better_objectives():
    directions = sample_positive_directions(256, seed=23)
    objectives = np.asarray(
        [[-0.5, 0.2, 0.0], [0.4, -0.2, 0.3]],
        dtype=np.float32,
    )
    reference = (3.0, 3.0, 3.0)

    baseline = float(
        random_direction_hypervolume(objectives, directions, reference)
    )
    reordered = float(
        random_direction_hypervolume(objectives[::-1], directions, reference)
    )
    improved = float(
        random_direction_hypervolume(objectives - 0.5, directions, reference)
    )

    assert reordered == pytest.approx(baseline, rel=1e-6)
    assert improved > baseline


def test_hypervolume_matches_a_unit_cube_with_many_directions():
    directions = sample_positive_directions(50_000, seed=29)
    estimate = float(
        random_direction_hypervolume(
            np.zeros((1, 3), dtype=np.float32),
            directions,
            (1.0, 1.0, 1.0),
        )
    )

    assert estimate == pytest.approx(1.0, abs=0.02)


def test_latent_optimization_improves_hypervolume_without_changing_surrogate():
    surrogate = _linear_surrogate()
    initial = np.asarray(
        [[0.0, 0.0], [0.1, -0.1], [-0.2, 0.1]],
        dtype=np.float32,
    )
    original_weights = [weight.copy() for weight in surrogate.get_weights()]
    config = LatentHypervolumeConfig(
        steps=8,
        learning_rate=0.05,
        direction_samples=64,
        distance_weight=0.01,
        max_rms_displacement=0.25,
        seed=31,
    )

    result = optimize_latents(surrogate, initial, config)
    repeated = optimize_latents(surrogate, initial, config)

    assert result.applied is True
    assert result.final_hypervolume > result.initial_hypervolume
    assert not np.array_equal(result.latents, initial)
    displacement = np.sqrt(np.mean((result.latents - initial) ** 2, axis=1))
    assert np.max(displacement) <= config.max_rms_displacement + 1e-6
    for before, after in zip(original_weights, surrogate.get_weights(), strict=True):
        np.testing.assert_array_equal(before, after)
    np.testing.assert_allclose(result.latents, repeated.latents, atol=1e-7)
    assert result.final_hypervolume == pytest.approx(
        repeated.final_hypervolume,
        rel=1e-7,
    )


def test_latent_optimization_keeps_originals_when_reference_is_not_dominated():
    from tensorflow import keras

    inputs = keras.Input(shape=(2,))
    outputs = keras.layers.Dense(
        3,
        kernel_initializer="zeros",
        bias_initializer=keras.initializers.Constant(-5.0),
    )(inputs)
    surrogate = keras.Model(inputs, outputs)
    initial = np.zeros((4, 2), dtype=np.float32)

    result = optimize_latents(
        surrogate,
        initial,
        LatentHypervolumeConfig(steps=2, direction_samples=8),
    )

    assert result.applied is False
    assert result.reason == "reference_point_not_dominated"
    np.testing.assert_array_equal(result.latents, initial)


def test_latent_optimization_keeps_originals_for_zero_gradient():
    from tensorflow import keras

    inputs = keras.Input(shape=(2,))
    outputs = keras.layers.Dense(
        3,
        kernel_initializer="zeros",
        bias_initializer="zeros",
    )(inputs)
    surrogate = keras.Model(inputs, outputs)
    initial = np.zeros((4, 2), dtype=np.float32)

    result = optimize_latents(
        surrogate,
        initial,
        LatentHypervolumeConfig(steps=2, direction_samples=8),
    )

    assert result.applied is False
    assert result.reason == "zero_gradient"
    np.testing.assert_array_equal(result.latents, initial)


def test_surrogate_loader_validates_input_and_output_widths(tmp_path):
    from tensorflow import keras

    inputs = keras.Input(shape=(2,))
    valid_path = tmp_path / "valid.keras"
    keras.Model(inputs, keras.layers.Dense(3)(inputs)).save(valid_path)

    loaded = load_property_surrogate(valid_path, latent_dim=2)
    assert loaded.input_shape == (None, 2)
    assert loaded.output_shape == (None, 3)
    with pytest.raises(ValueError, match="latent width"):
        load_property_surrogate(valid_path, latent_dim=4)

    invalid_path = tmp_path / "two_outputs.keras"
    keras.Model(inputs, keras.layers.Dense(2)(inputs)).save(invalid_path)
    with pytest.raises(ValueError, match="exactly three"):
        load_property_surrogate(invalid_path, latent_dim=2)
