"""Preference-guided smooth Tchebycheff optimization for two AMP properties."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import tensorflow as tf

from ..sequence.fasta_utils import PAD_TOKEN


@dataclass(frozen=True)
class TchebycheffConfig:
    """Settings shared by latent guidance and the VAE property loss."""

    enabled: bool = True
    steps: int = 50
    min_steps: int = 10
    patience: int = 5
    min_relative_improvement: float = 0.001
    learning_rate: float = 0.03
    smooth_temperature: float = 0.10
    preference_vectors: tuple[tuple[float, float], ...] = field(
        default_factory=lambda: (
            (0.20, 0.80),
            (0.35, 0.65),
            (0.50, 0.50),
            (0.65, 0.35),
            (0.80, 0.20),
        )
    )
    ideal_point: tuple[float, float] = (0.0, 0.0)
    distance_weight: float = 0.10
    max_rms_displacement: float = 0.50
    decoder_temperature: float = 0.85
    seed: int = 53
    show_progress: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool) or not isinstance(self.show_progress, bool):
            raise TypeError("enabled and show_progress must be Boolean values.")
        for name in ("steps", "min_steps", "patience"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.min_steps > self.steps:
            raise ValueError("min_steps must not exceed steps (the maximum).")
        if not math.isfinite(self.min_relative_improvement) or not 0 <= self.min_relative_improvement < 1:
            raise ValueError("min_relative_improvement must be in [0, 1).")
        for name in (
            "learning_rate",
            "smooth_temperature",
            "max_rms_displacement",
            "decoder_temperature",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite.")
        if not math.isfinite(self.distance_weight) or self.distance_weight < 0.0:
            raise ValueError("distance_weight must be finite and non-negative.")
        preferences = tuple(
            tuple(float(value) for value in pair)
            for pair in self.preference_vectors
        )
        if not preferences or any(len(pair) != 2 for pair in preferences):
            raise ValueError("preference_vectors must contain two-element vectors.")
        normalized: list[tuple[float, float]] = []
        for pair in preferences:
            values = np.asarray(pair, dtype=np.float64)
            if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
                raise ValueError("Preference weights must be positive and finite.")
            values /= values.sum()
            normalized.append((float(values[0]), float(values[1])))
        ideal = tuple(float(value) for value in self.ideal_point)
        if len(ideal) != 2 or not all(math.isfinite(value) for value in ideal):
            raise ValueError("ideal_point must contain two finite values.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        object.__setattr__(self, "preference_vectors", tuple(normalized))
        object.__setattr__(self, "ideal_point", ideal)


@dataclass(frozen=True)
class TchebycheffStep:
    step: int
    loss: float
    property_loss: float
    distance_loss: float
    mean_f1: float
    mean_f2: float
    mean_rms_displacement: float
    max_rms_displacement: float


@dataclass(frozen=True)
class LatentGuidanceResult:
    latents: np.ndarray
    applied: bool
    reason: str | None
    initial_mean_objectives: tuple[float, float]
    final_mean_objectives: tuple[float, float]
    mean_rms_displacement: float
    max_rms_displacement: float
    history: tuple[TchebycheffStep, ...]
    actual_steps: int = 0
    best_step: int = 0
    stop_reason: str | None = None
    initial_loss: float | None = None
    final_loss: float | None = None
    best_loss: float | None = None


def preference_tensor(
    count: int,
    config: TchebycheffConfig,
    *,
    offset: int = 0,
) -> tf.Tensor:
    """Repeat configured preference vectors across one batch."""

    if count < 1:
        raise ValueError("count must be positive.")
    vectors = np.asarray(config.preference_vectors, dtype=np.float32)
    indices = (np.arange(count, dtype=np.int32) + int(offset)) % len(vectors)
    return tf.convert_to_tensor(vectors[indices], dtype=tf.float32)


def smooth_tchebycheff_loss(
    objectives: tf.Tensor,
    preferences: tf.Tensor,
    *,
    ideal_point: Sequence[float],
    temperature: float,
) -> tf.Tensor:
    """Return the mean smooth maximum weighted distance from the ideal point."""

    objectives = tf.convert_to_tensor(objectives, dtype=tf.float32)
    preferences = tf.convert_to_tensor(preferences, dtype=tf.float32)
    if objectives.shape.rank != 2 or objectives.shape[-1] != 2:
        raise ValueError("objectives must have shape [N, 2].")
    if preferences.shape != objectives.shape:
        raise ValueError("preferences must have the same shape as objectives.")
    ideal = tf.convert_to_tensor(ideal_point, dtype=objectives.dtype)
    scaled = preferences * (objectives - ideal)
    tau = tf.cast(temperature, objectives.dtype)
    per_example = tau * tf.reduce_logsumexp(scaled / tau, axis=1)
    return tf.reduce_mean(per_example)


def property_loss_from_logits(
    logits: tf.Tensor,
    lengths: tf.Tensor,
    predictor: object,
    preferences: tf.Tensor,
    config: TchebycheffConfig,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Evaluate the differentiable two-property loss from Decoder logits."""

    scaled_logits = logits / tf.cast(config.decoder_temperature, logits.dtype)
    padding_floor = tf.fill(
        tf.shape(scaled_logits[..., PAD_TOKEN : PAD_TOKEN + 1]),
        tf.cast(-1e9, scaled_logits.dtype),
    )
    sampling_logits = tf.concat(
        [padding_floor, scaled_logits[..., PAD_TOKEN + 1 :]],
        axis=-1,
    )
    probabilities = tf.nn.softmax(
        sampling_logits,
        axis=-1,
    )
    objectives = predictor.guidance_objectives(probabilities, lengths)
    loss = smooth_tchebycheff_loss(
        objectives,
        preferences,
        ideal_point=config.ideal_point,
        temperature=config.smooth_temperature,
    )
    return loss, objectives


def _displacement_values(
    latents: tf.Tensor,
    initial: tf.Tensor,
) -> tf.Tensor:
    return tf.sqrt(tf.reduce_mean(tf.square(latents - initial), axis=1) + 1e-12)


def _limit_displacement(
    latents: tf.Variable,
    initial: tf.Tensor,
    maximum: float,
) -> None:
    difference = latents - initial
    rms = _displacement_values(latents, initial)
    scale = tf.minimum(1.0, tf.cast(maximum, rms.dtype) / rms)
    latents.assign(initial + difference * scale[:, None])


class LatentGuidanceKernel:
    """Reusable tensor graphs owned by one device worker and model pair.

    Graphs contain no optimizer state. Each batch still gets a fresh Adam;
    model weights are read at execution time. Batch size can vary without
    retracing. Eager execution is retained for reference tests and direct calls.
    """

    def __init__(
        self, decoder: object, predictor: object, config: TchebycheffConfig,
        latent_dim: int, *, compiled: bool = True,
    ) -> None:
        self.decoder = decoder
        self.predictor = predictor
        self.config = config
        self.latent_dim = latent_dim
        signature = [
            tf.TensorSpec([None, latent_dim], tf.float32),
            tf.TensorSpec([None, latent_dim], tf.float32),
            tf.TensorSpec([None], tf.int32),
            tf.TensorSpec([None, 2], tf.float32),
        ]
        self.evaluate = self._evaluate
        self.gradient = self._gradient
        if compiled:
            self.evaluate = tf.function(
                self._evaluate, input_signature=signature, autograph=False,
            )
            self.gradient = tf.function(
                self._gradient,
                input_signature=[*signature, tf.TensorSpec([], tf.float32)],
                autograph=False,
            )

    def _loss(
        self, latents: tf.Tensor, initial: tf.Tensor, lengths: tf.Tensor,
        preferences: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        property_loss, objectives = property_loss_from_logits(
            self.decoder(latents, training=False), lengths,
            self.predictor, preferences, self.config,
        )
        distance = tf.reduce_mean(tf.square(latents - initial))
        loss = property_loss + self.config.distance_weight * distance
        return loss, property_loss, distance, objectives

    def _evaluate(
        self, latents: tf.Tensor, initial: tf.Tensor, lengths: tf.Tensor,
        preferences: tf.Tensor,
    ) -> tf.Tensor:
        loss, property_loss, distance, objectives = self._loss(
            latents, initial, lengths, preferences,
        )
        displacement = _displacement_values(latents, initial)
        means = tf.reduce_mean(objectives, axis=0)
        # Transfer the seven diagnostics together rather than synchronizing
        # the host separately for every scalar at every optimization step.
        return tf.stack([
            loss, property_loss, distance, means[0], means[1],
            tf.reduce_mean(displacement), tf.reduce_max(displacement),
        ])

    def _gradient(
        self, latents: tf.Tensor, initial: tf.Tensor, lengths: tf.Tensor,
        preferences: tf.Tensor, gradient_scale: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor]:
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(latents)
            loss, _, _, _ = self._loss(latents, initial, lengths, preferences)
            scaled_loss = loss * gradient_scale
        gradient = tape.gradient(scaled_loss, latents)
        if gradient is None:
            return tf.zeros_like(latents), tf.constant(False)
        return gradient, tf.reduce_all(tf.math.is_finite(gradient))


def optimize_latents(
    decoder: object,
    predictor: object,
    latents: np.ndarray,
    lengths: np.ndarray,
    config: TchebycheffConfig,
    *,
    preference_offset: int = 0,
    gradient_scale: float = 1.0,
    kernel: LatentGuidanceKernel | None = None,
) -> LatentGuidanceResult:
    """Optimize only latent coordinates; Decoder and predictor stay frozen."""

    gradient_scale = float(gradient_scale)
    if not math.isfinite(gradient_scale) or gradient_scale <= 0.0:
        raise ValueError("gradient_scale must be positive and finite.")
    values = np.asarray(latents, dtype=np.float32)
    sequence_lengths = np.asarray(lengths, dtype=np.int32)
    if values.ndim != 2 or not len(values):
        raise ValueError("latents must be a non-empty [N, latent_dim] array.")
    if sequence_lengths.shape != (len(values),):
        raise ValueError("lengths must align with latents.")
    if not np.all(np.isfinite(values)):
        raise ValueError("latents contain non-finite values.")
    initial = tf.convert_to_tensor(values, dtype=tf.float32)
    lengths_tensor = tf.convert_to_tensor(sequence_lengths, dtype=tf.int32)
    preferences = preference_tensor(
        len(values),
        config,
        offset=preference_offset,
    )

    if kernel is None:
        kernel = LatentGuidanceKernel(
            decoder, predictor, config, values.shape[1], compiled=False,
        )
    elif (
        kernel.decoder is not decoder or kernel.predictor is not predictor
        or kernel.config != config or kernel.latent_dim != values.shape[1]
    ):
        raise ValueError(
            "Guidance kernel must match the models, config and latent dimension."
        )
    initial_metrics = kernel.evaluate(
        initial, initial, lengths_tensor, preferences,
    ).numpy()
    initial_mean = tuple(float(value) for value in initial_metrics[3:5])
    if not config.enabled:
        return LatentGuidanceResult(
            values.copy(),
            False,
            "disabled",
            initial_mean,
            initial_mean,
            0.0,
            0.0,
            (),
        )

    variable = tf.Variable(values)
    initial_loss = float(initial_metrics[0])
    if not math.isfinite(initial_loss):
        raise ValueError("Initial latent guidance loss must be finite.")
    best_loss = initial_loss
    best_values = tf.identity(initial)
    best_step = 0
    stagnant_count = 0
    final_loss = initial_loss
    stop_reason = "max_steps"
    actual_steps = 0
    optimizer = tf.keras.optimizers.Adam(config.learning_rate)
    history: list[TchebycheffStep] = []
    steps: Sequence[int] = range(1, config.steps + 1)
    if config.show_progress:
        try:
            from tqdm.auto import tqdm
        except ModuleNotFoundError as exc:  # pragma: no cover
            raise ModuleNotFoundError(
                "tqdm is required when Tchebycheff progress is enabled."
            ) from exc
        steps = tqdm(
            steps,
            total=config.steps,
            desc="Latent Tchebycheff guidance",
            unit="step",
            leave=False,
        )
    for step in steps:
        gradient, finite_gradient = kernel.gradient(
            variable.read_value(), initial, lengths_tensor, preferences,
            tf.convert_to_tensor(gradient_scale, dtype=tf.float32),
        )
        if not bool(finite_gradient):
            stop_reason = "nonfinite_or_missing_gradient"
            break
        optimizer.apply_gradients([(gradient, variable)])
        actual_steps = step
        _limit_displacement(variable, initial, config.max_rms_displacement)
        # Evaluate the projected, updated point so scores and saved z agree.
        metrics = kernel.evaluate(
            variable.read_value(), initial, lengths_tensor, preferences,
        ).numpy()
        final_loss = float(metrics[0])
        if not math.isfinite(final_loss):
            stop_reason = "nonfinite_loss"
            break
        relative_improvement = (best_loss - final_loss) / max(abs(best_loss), 1e-8)
        significant = final_loss < best_loss and relative_improvement >= config.min_relative_improvement
        stagnant_count = 0 if significant else stagnant_count + 1
        if final_loss < best_loss:
            best_loss = final_loss
            best_values = tf.identity(variable)
            best_step = step
        history.append(
            TchebycheffStep(
                step=int(step),
                loss=final_loss,
                property_loss=float(metrics[1]),
                distance_loss=float(metrics[2]),
                mean_f1=float(metrics[3]),
                mean_f2=float(metrics[4]),
                mean_rms_displacement=float(metrics[5]),
                max_rms_displacement=float(metrics[6]),
            )
        )

        if step >= config.min_steps and stagnant_count >= config.patience:
            stop_reason = "converged"
            break

    if stop_reason in ("nonfinite_or_missing_gradient", "nonfinite_loss"):
        return LatentGuidanceResult(
            values.copy(), False, stop_reason, initial_mean, initial_mean,
            0.0, 0.0, tuple(history),
            actual_steps=int(actual_steps), best_step=int(best_step),
            stop_reason=stop_reason, initial_loss=initial_loss,
            final_loss=final_loss if math.isfinite(final_loss) else None,
            best_loss=best_loss,
        )

    variable.assign(best_values)
    final_metrics = kernel.evaluate(
        variable.read_value(), initial, lengths_tensor, preferences,
    ).numpy()
    final_values = np.asarray(variable.numpy(), dtype=np.float32)
    if not np.all(np.isfinite(final_values)):
        return LatentGuidanceResult(
            values.copy(),
            False,
            "nonfinite_optimized_latents",
            initial_mean,
            initial_mean,
            0.0,
            0.0,
            tuple(history),
        )
    displacement = np.sqrt(np.mean(np.square(final_values - values), axis=1))
    final_mean = tuple(
        float(value) for value in final_metrics[3:5]
    )
    return LatentGuidanceResult(
        final_values,
        True,
        None,
        initial_mean,
        final_mean,
        float(displacement.mean()),
        float(displacement.max()),
        tuple(history),
        actual_steps=int(actual_steps),
        best_step=int(best_step),
        stop_reason=stop_reason,
        initial_loss=initial_loss,
        final_loss=final_loss if math.isfinite(final_loss) else None,
        best_loss=best_loss,
    )


__all__ = [
    "LatentGuidanceKernel",
    "LatentGuidanceResult",
    "TchebycheffConfig",
    "TchebycheffStep",
    "optimize_latents",
    "preference_tensor",
    "property_loss_from_logits",
    "smooth_tchebycheff_loss",
]
