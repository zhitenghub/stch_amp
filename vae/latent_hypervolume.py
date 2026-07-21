"""Directional latent search using a random hypervolume scalarization."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class LatentHypervolumeConfig:
    """Settings for optimizing a batch of latent vectors before decoding."""

    enabled: bool = True
    steps: int = 20
    learning_rate: float = 0.03
    direction_samples: int = 256
    reference_point: tuple[float, float, float] = (3.0, 3.0, 3.0)
    distance_weight: float = 0.10
    max_rms_displacement: float = 0.50
    seed: int = 53
    show_progress: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool) or not isinstance(
            self.show_progress, bool
        ):
            raise TypeError("enabled and show_progress must be bool values.")
        for name in ("steps", "direction_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 1:
                raise ValueError(f"{name} must be positive.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer.")
        if self.seed < 0:
            raise ValueError("seed cannot be negative.")
        for name in ("learning_rate", "max_rms_displacement"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite.")
        if (
            not math.isfinite(float(self.distance_weight))
            or self.distance_weight < 0.0
        ):
            raise ValueError("distance_weight must be finite and non-negative.")
        reference = tuple(float(value) for value in self.reference_point)
        if len(reference) != 3 or not all(
            math.isfinite(value) for value in reference
        ):
            raise ValueError("reference_point must contain three finite values.")
        object.__setattr__(self, "reference_point", reference)


@dataclass(frozen=True)
class LatentOptimizationStep:
    """One recorded latent optimization step."""

    step: int
    loss: float
    approximate_hypervolume: float
    mean_rms_displacement: float
    max_rms_displacement: float


@dataclass(frozen=True)
class LatentHypervolumeResult:
    """Optimized latents plus diagnostics for one sampled latent batch."""

    latents: np.ndarray
    applied: bool
    reason: str | None
    initial_hypervolume: float
    final_hypervolume: float
    mean_rms_displacement: float
    max_rms_displacement: float
    effective_seed: int
    history: tuple[LatentOptimizationStep, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        latents = np.asarray(self.latents, dtype=np.float32).copy()
        if latents.ndim != 2 or not len(latents):
            raise ValueError("latents must be a non-empty two-dimensional array.")
        if not np.all(np.isfinite(latents)):
            raise ValueError("latents contain non-finite values.")
        latents.setflags(write=False)
        object.__setattr__(self, "latents", latents)


def load_property_surrogate(
    model_path: str | Path,
    *,
    latent_dim: int,
) -> Any:
    """Load a three-output g(z) model and validate its latent dimensions."""

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Property surrogate does not exist: {path}")
    try:
        from tensorflow import keras
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency failure
        raise ModuleNotFoundError(
            "TensorFlow is required for latent hypervolume optimization."
        ) from exc
    model = keras.models.load_model(path, compile=False)
    if int(model.input_shape[-1]) != int(latent_dim):
        raise ValueError(
            "Property surrogate input width does not match the VAE latent width."
        )
    if int(model.output_shape[-1]) != 3:
        raise ValueError("Property surrogate must predict exactly three properties.")
    return model


def sample_positive_directions(
    sample_count: int,
    *,
    seed: int,
) -> np.ndarray:
    """Sample deterministic directions uniformly on the positive unit sphere."""

    if isinstance(sample_count, bool) or not isinstance(sample_count, int):
        raise TypeError("sample_count must be an integer.")
    if sample_count < 1:
        raise ValueError("sample_count must be positive.")
    rng = np.random.default_rng(seed)
    directions = np.abs(rng.normal(size=(sample_count, 3))).astype(np.float32)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True).clip(1e-7)
    return directions


def random_direction_hypervolume(
    objective_values: Any,
    directions: Any,
    reference_point: Sequence[float],
) -> Any:
    """Return a differentiable random-direction hypervolume estimate.

    ``objective_values`` has shape ``[B, 3]`` and contains standardized
    objectives that are all minimized. ``directions`` has shape ``[K, 3]``
    and contains positive unit vectors.
    """

    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency failure
        raise ModuleNotFoundError(
            "TensorFlow is required for latent hypervolume optimization."
        ) from exc
    objectives = tf.convert_to_tensor(objective_values, dtype=tf.float32)
    direction_tensor = tf.convert_to_tensor(directions, dtype=tf.float32)
    reference = tf.convert_to_tensor(reference_point, dtype=tf.float32)
    if objectives.shape.rank != 2 or objectives.shape[-1] != 3:
        raise ValueError("objective_values must have shape [B, 3].")
    if direction_tensor.shape.rank != 2 or direction_tensor.shape[-1] != 3:
        raise ValueError("directions must have shape [K, 3].")
    if reference.shape != (3,):
        raise ValueError("reference_point must have shape [3].")
    improvements = tf.nn.relu(
        reference[tf.newaxis, tf.newaxis, :]
        - objectives[:, tf.newaxis, :]
    )
    scaled = improvements / tf.maximum(
        direction_tensor[tf.newaxis, :, :],
        tf.constant(1e-7, dtype=tf.float32),
    )
    radial_distance = tf.reduce_min(scaled, axis=-1)
    directional_volume = tf.reduce_max(radial_distance**3, axis=0)
    positive_orthant_volume = math.pi / 6.0
    return positive_orthant_volume * tf.reduce_mean(directional_volume)


def _rms_displacement(latents: Any, initial_latents: Any) -> Any:
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency failure
        raise ModuleNotFoundError(
            "TensorFlow is required for latent hypervolume optimization."
        ) from exc
    return tf.sqrt(
        tf.reduce_mean(tf.square(latents - initial_latents), axis=1) + 1e-12
    )


def _project_displacement(latents: Any, initial_latents: Any, limit: float) -> None:
    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency failure
        raise ModuleNotFoundError(
            "TensorFlow is required for latent hypervolume optimization."
        ) from exc
    delta = latents - initial_latents
    rms = _rms_displacement(latents, initial_latents)[:, tf.newaxis]
    scale = tf.minimum(1.0, limit / tf.maximum(rms, 1e-12))
    latents.assign(initial_latents + delta * scale)


def optimize_latents(
    surrogate: Any,
    initial_latents: np.ndarray,
    config: LatentHypervolumeConfig | None = None,
    *,
    seed: int | None = None,
) -> LatentHypervolumeResult:
    """Optimize only ``z`` while keeping g(z), Encoder, and Decoder frozen."""

    config = config or LatentHypervolumeConfig()
    initial_array = np.asarray(initial_latents, dtype=np.float32)
    if initial_array.ndim != 2 or not len(initial_array):
        raise ValueError("initial_latents must be a non-empty [B, D] array.")
    if not np.all(np.isfinite(initial_array)):
        raise ValueError("initial_latents contain non-finite values.")
    if int(surrogate.input_shape[-1]) != int(initial_array.shape[1]):
        raise ValueError("Surrogate input width does not match initial_latents.")
    if int(surrogate.output_shape[-1]) != 3:
        raise ValueError("Surrogate must predict exactly three properties.")
    effective_seed = config.seed if seed is None else int(seed)
    if effective_seed < 0:
        raise ValueError("seed cannot be negative.")

    try:
        import tensorflow as tf
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency failure
        raise ModuleNotFoundError(
            "TensorFlow is required for latent hypervolume optimization."
        ) from exc
    directions = tf.constant(
        sample_positive_directions(
            config.direction_samples,
            seed=effective_seed,
        )
    )
    initial_tensor = tf.constant(initial_array)
    latents = tf.Variable(initial_array, trainable=True)
    optimizer = tf.keras.optimizers.Adam(config.learning_rate)

    def measure() -> tuple[Any, Any, Any]:
        predictions = surrogate(latents, training=False)
        objectives = -predictions
        hypervolume = random_direction_hypervolume(
            objectives,
            directions,
            config.reference_point,
        )
        rms = _rms_displacement(latents, initial_tensor)
        return hypervolume, tf.reduce_mean(rms), tf.reduce_max(rms)

    initial_hv, initial_mean, initial_max = measure()
    initial_values = np.asarray(
        [float(initial_hv), float(initial_mean), float(initial_max)],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(initial_values)):
        return LatentHypervolumeResult(
            latents=initial_array,
            applied=False,
            reason="nonfinite_initial_hypervolume",
            initial_hypervolume=0.0,
            final_hypervolume=0.0,
            mean_rms_displacement=0.0,
            max_rms_displacement=0.0,
            effective_seed=effective_seed,
        )
    initial_hv_value = float(initial_hv)
    if initial_hv_value <= 1e-12:
        return LatentHypervolumeResult(
            latents=initial_array,
            applied=False,
            reason="reference_point_not_dominated",
            initial_hypervolume=initial_hv_value,
            final_hypervolume=initial_hv_value,
            mean_rms_displacement=0.0,
            max_rms_displacement=0.0,
            effective_seed=effective_seed,
        )
    hypervolume_scale = tf.stop_gradient(initial_hv)
    initial_loss = -initial_hv / hypervolume_scale
    best_hv = initial_hv_value
    best_latents = initial_array.copy()
    best_mean = 0.0
    best_max = 0.0
    history: list[LatentOptimizationStep] = [
        LatentOptimizationStep(
            step=0,
            loss=float(initial_loss),
            approximate_hypervolume=initial_hv_value,
            mean_rms_displacement=0.0,
            max_rms_displacement=0.0,
        )
    ]

    steps = range(1, config.steps + 1)
    if config.show_progress:
        try:
            from tqdm.auto import tqdm
        except ModuleNotFoundError as exc:  # pragma: no cover - optional display
            raise ModuleNotFoundError(
                "tqdm is required when latent_hypervolume.show_progress is enabled."
            ) from exc
        steps = tqdm(
            steps,
            total=config.steps,
            desc="Latent hypervolume",
            unit="step",
            leave=False,
        )

    failure_reason: str | None = None
    for step in steps:
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(latents)
            hypervolume, _, _ = measure()
            distance = tf.reduce_mean(tf.square(latents - initial_tensor))
            loss = (
                -hypervolume / hypervolume_scale
                + config.distance_weight * distance
            )
        gradient = tape.gradient(loss, latents)
        if gradient is None or not bool(tf.reduce_all(tf.math.is_finite(gradient))):
            failure_reason = "nonfinite_or_missing_gradient"
            break
        if float(tf.linalg.global_norm((gradient,))) <= 1e-12:
            failure_reason = "zero_gradient"
            break
        optimizer.apply_gradients(((gradient, latents),))
        _project_displacement(
            latents,
            initial_tensor,
            config.max_rms_displacement,
        )
        hypervolume, mean_rms, max_rms = measure()
        distance = tf.reduce_mean(tf.square(latents - initial_tensor))
        loss = (
            -hypervolume / hypervolume_scale
            + config.distance_weight * distance
        )
        values = np.asarray(
            [
                float(loss),
                float(hypervolume),
                float(mean_rms),
                float(max_rms),
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)):
            failure_reason = "nonfinite_optimization_metrics"
            break
        hypervolume_value = float(hypervolume)
        history.append(
            LatentOptimizationStep(
                step=int(step),
                loss=float(loss),
                approximate_hypervolume=hypervolume_value,
                mean_rms_displacement=float(mean_rms),
                max_rms_displacement=float(max_rms),
            )
        )
        if hypervolume_value > best_hv + 1e-9:
            best_hv = hypervolume_value
            best_latents = np.asarray(latents.numpy(), dtype=np.float32)
            best_mean = float(mean_rms)
            best_max = float(max_rms)

    applied = bool(best_hv > initial_hv_value + 1e-9)
    if not applied:
        reason = failure_reason or "no_hypervolume_improvement"
        best_latents = initial_array
        best_hv = initial_hv_value
        best_mean = 0.0
        best_max = 0.0
    else:
        reason = failure_reason
    return LatentHypervolumeResult(
        latents=best_latents,
        applied=applied,
        reason=reason,
        initial_hypervolume=initial_hv_value,
        final_hypervolume=best_hv,
        mean_rms_displacement=best_mean,
        max_rms_displacement=best_max,
        effective_seed=effective_seed,
        history=tuple(history),
    )


__all__ = [
    "LatentHypervolumeConfig",
    "LatentHypervolumeResult",
    "LatentOptimizationStep",
    "load_property_surrogate",
    "optimize_latents",
    "random_direction_hypervolume",
    "sample_positive_directions",
]
