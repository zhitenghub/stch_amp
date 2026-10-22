"""Preference-guided smooth Tchebycheff optimization for two AMP properties."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import tensorflow as tf

from ..sequence.fasta_utils import PAD_TOKEN, decode_tokens
from .decoder_utils import hard_decoder_inputs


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
    augmentation_weight: float = 0.0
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
    guidance_input_mode: str = "hard_straight_through"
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
        if self.guidance_input_mode not in {
            "soft",
            "hard_straight_through",
        }:
            raise ValueError(
                "guidance_input_mode must be 'soft' or "
                "'hard_straight_through'."
            )
        if not math.isfinite(self.distance_weight) or self.distance_weight < 0.0:
            raise ValueError("distance_weight must be finite and non-negative.")
        if not math.isfinite(self.augmentation_weight) or self.augmentation_weight < 0.:
            raise ValueError("augmentation_weight must be finite and non-negative.")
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
    checkpoint_latents: tuple[tuple[int, np.ndarray], ...] = ()
    scored_sequences: tuple[str, ...] = ()
    initial_sequences: tuple[str, ...] = ()
    scored_lengths: np.ndarray | None = None
    row_seeds: np.ndarray | None = None
    best_steps: np.ndarray | None = None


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
    augmentation_weight: float = 0.0,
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
    per_example += tf.cast(augmentation_weight, scaled.dtype) * tf.reduce_sum(scaled, axis=1)
    return tf.reduce_mean(per_example)


def property_loss_from_logits(
    logits: tf.Tensor,
    lengths: tf.Tensor,
    predictor: object,
    preferences: tf.Tensor,
    config: TchebycheffConfig,
    *,
    input_mode: str = "soft",
    row_seeds: tf.Tensor | None = None,
    return_tokens: bool = False,
    mask_empty_rows: bool = True,
) -> tuple[tf.Tensor, tf.Tensor] | tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Evaluate property loss from soft or discrete Decoder sequences.

    In ``hard_straight_through`` mode, the predictor sees a sampled one-hot
    amino-acid sequence in its forward pass. The backward pass uses the soft
    probabilities as a straight-through gradient estimate. Empty sequences
    stay in the batch but are unscored and contribute no property gradient.
    Compiled callers must skip all-empty batches before entering this graph.
    ``mask_empty_rows=False`` preserves the original nonempty-batch graph.
    """

    if input_mode not in {"soft", "hard_straight_through"}:
        raise ValueError(
            "input_mode must be 'soft' or 'hard_straight_through'."
        )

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
    token_ids = tf.zeros((tf.shape(logits)[0], 0), dtype=tf.int32)
    if input_mode == "hard_straight_through":
        if row_seeds is None:
            raise ValueError("Hard sequence scoring requires row_seeds.")
        tf.debugging.assert_less_equal(lengths, tf.shape(logits)[1])
        probabilities, token_ids = hard_decoder_inputs(
            logits, temperature=config.decoder_temperature, row_seeds=row_seeds,
        )
    tf.debugging.assert_greater_equal(lengths, 0)
    if not mask_empty_rows:
        tf.debugging.assert_positive(lengths)
        objectives = predictor.guidance_objectives(probabilities, lengths)
        loss = smooth_tchebycheff_loss(
            objectives, preferences, ideal_point=config.ideal_point,
            temperature=config.smooth_temperature,
            augmentation_weight=config.augmentation_weight,
        )
    else:
        # No tf.cond around the predictor: its py_function custom gradient
        # captures inputs that TensorFlow cannot safely lift across branches.
        nonempty = lengths > 0
        tf.debugging.assert_positive(tf.reduce_sum(tf.cast(nonempty, tf.int32)))
        valid_objectives = predictor.guidance_objectives(
            tf.boolean_mask(probabilities, nonempty),
            tf.boolean_mask(lengths, nonempty),
        )
        loss = smooth_tchebycheff_loss(
            valid_objectives, tf.boolean_mask(preferences, nonempty),
            ideal_point=config.ideal_point,
            temperature=config.smooth_temperature,
            augmentation_weight=config.augmentation_weight,
        )
        # Preserve the original proposal denominator and row assignments.
        fraction = tf.reduce_mean(tf.cast(nonempty, loss.dtype))
        objectives = tf.scatter_nd(
            tf.where(nonempty), valid_objectives,
            tf.cast(tf.stack([tf.shape(logits)[0], 2]), tf.int64),
        )
        loss *= fraction
    if return_tokens:
        return loss, objectives, token_ids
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
        latent_dim: int, *, compiled: bool = True, mask_empty_rows: bool = True,
    ) -> None:
        self.decoder = decoder
        self.predictor = predictor
        self.config = config
        self.latent_dim = latent_dim
        self.mask_empty_rows = mask_empty_rows
        signature = [
            tf.TensorSpec([None, latent_dim], tf.float32),
            tf.TensorSpec([None, latent_dim], tf.float32),
            tf.TensorSpec([None], tf.int32),
            tf.TensorSpec([None, 2], tf.float32),
            tf.TensorSpec([None], tf.int64),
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
        row_seeds: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        property_loss, objectives, tokens = property_loss_from_logits(
            self.decoder(latents, training=False), lengths,
            self.predictor, preferences, self.config,
            input_mode=self.config.guidance_input_mode,
            row_seeds=row_seeds, return_tokens=True,
            mask_empty_rows=self.mask_empty_rows,
        )
        distance = tf.reduce_mean(tf.square(latents - initial))
        loss = property_loss + self.config.distance_weight * distance
        return loss, property_loss, distance, objectives, tokens

    def _evaluate(
        self, latents: tf.Tensor, initial: tf.Tensor, lengths: tf.Tensor,
        preferences: tf.Tensor,
        row_seeds: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor]:
        loss, property_loss, distance, objectives, tokens = self._loss(
            latents, initial, lengths, preferences, row_seeds,
        )
        displacement = _displacement_values(latents, initial)
        # Zero placeholders for unscored empty rows are not predictions.
        valid_count = tf.reduce_sum(tf.cast(lengths > 0, objectives.dtype))
        means = tf.math.divide_no_nan(tf.reduce_sum(objectives, axis=0), valid_count)
        # Transfer the seven diagnostics together rather than synchronizing
        # the host separately for every scalar at every optimization step.
        return tf.stack([
            loss, property_loss, distance, means[0], means[1],
            tf.reduce_mean(displacement), tf.reduce_max(displacement),
        ]), tokens

    def _gradient(
        self, latents: tf.Tensor, initial: tf.Tensor, lengths: tf.Tensor,
        preferences: tf.Tensor, row_seeds: tf.Tensor, gradient_scale: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor]:
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(latents)
            loss, _, _, _, _ = self._loss(
                latents, initial, lengths, preferences, row_seeds,
            )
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
    checkpoint_steps: Sequence[int] = (),
    row_seeds: np.ndarray | None = None,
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
    if np.any(sequence_lengths < 0):
        raise ValueError("lengths must be non-negative.")
    if row_seeds is None:
        seed_values = np.asarray([
            np.random.SeedSequence([config.seed, preference_offset + row]).generate_state(1)[0]
            for row in range(len(values))
        ], dtype=np.int64)
    else:
        seed_values = np.asarray(row_seeds)
        if seed_values.shape != (len(values),) or not np.issubdtype(seed_values.dtype, np.integer):
            raise ValueError("row_seeds must contain one integer per latent row.")
        if np.any(seed_values < 0) or np.any(seed_values > 2**32 - 1):
            raise ValueError("row_seeds must fit the unsigned 32-bit range.")
        seed_values = seed_values.astype(np.int64)
    seeds_tensor = tf.convert_to_tensor(seed_values, dtype=tf.int64)
    if not np.all(np.isfinite(values)):
        raise ValueError("latents contain non-finite values.")
    checkpoints = tuple(sorted(set(int(step) for step in checkpoint_steps)))
    if any(step < 0 or step > config.steps for step in checkpoints):
        raise ValueError("checkpoint_steps must be between zero and config.steps.")
    # This decision uses the already known NumPy lengths, outside tf.function
    # and its gradient tape. No predictor or decoder call is needed here.
    if not np.any(sequence_lengths > 0):
        hard_mode = config.guidance_input_mode == "hard_straight_through"
        empty_sequences = tuple("" for _ in values) if hard_mode else ()
        return LatentGuidanceResult(
            values.copy(), config.enabled, None if config.enabled else "disabled",
            (0., 0.), (0., 0.), 0., 0., (),
            stop_reason="no_nonempty_sequences", initial_loss=0., final_loss=0., best_loss=0.,
            checkpoint_latents=tuple((step, values.copy()) for step in checkpoints),
            initial_sequences=empty_sequences, scored_sequences=empty_sequences,
            scored_lengths=sequence_lengths.copy() if hard_mode else None,
            row_seeds=seed_values.copy() if hard_mode else None,
            best_steps=np.zeros(len(values), np.int32) if hard_mode else None,
        )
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
            mask_empty_rows=bool(np.any(sequence_lengths == 0)),
        )
    elif (
        kernel.decoder is not decoder or kernel.predictor is not predictor
        or kernel.config != config or kernel.latent_dim != values.shape[1]
    ):
        raise ValueError(
            "Guidance kernel must match the models, config and latent dimension."
        )
    metric_tensor, token_tensor = kernel.evaluate(
        initial, initial, lengths_tensor, preferences, seeds_tensor,
    )
    initial_metrics = metric_tensor.numpy()
    initial_tokens = token_tensor.numpy()
    hard_mode = config.guidance_input_mode == "hard_straight_through"
    initial_sequences = tuple(
        decode_tokens(tokens[:int(length)])
        for tokens, length in zip(initial_tokens, sequence_lengths, strict=True)
    ) if hard_mode else ()
    initial_audit = dict(
        initial_sequences=initial_sequences, scored_sequences=initial_sequences,
        scored_lengths=sequence_lengths.copy() if hard_mode else None,
        row_seeds=seed_values.copy() if hard_mode else None,
        best_steps=np.zeros(len(values), dtype=np.int32) if hard_mode else None,
    )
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
            checkpoint_latents=tuple(
                (step, values.copy()) for step in checkpoints if step == 0
            ),
            **initial_audit,
        )

    variable = tf.Variable(values)
    initial_loss = float(initial_metrics[0])
    if not math.isfinite(initial_loss):
        raise ValueError("Initial latent guidance loss must be finite.")
    best_loss = initial_loss
    early_stop_reference_loss = initial_loss
    best_values = tf.identity(initial)
    best_tokens = initial_tokens
    best_metrics = initial_metrics
    best_step = 0
    stagnant_count = 0
    final_loss = initial_loss
    stop_reason = "max_steps"
    actual_steps = 0
    optimizer = tf.keras.optimizers.Adam(config.learning_rate)
    history: list[TchebycheffStep] = []
    captured_latents: dict[int, np.ndarray] = {}
    if 0 in checkpoints:
        captured_latents[0] = values.copy()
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
            variable.read_value(), initial, lengths_tensor, preferences, seeds_tensor,
            tf.convert_to_tensor(gradient_scale, dtype=tf.float32),
        )
        if not bool(finite_gradient):
            stop_reason = "nonfinite_or_missing_gradient"
            break
        optimizer.apply_gradients([(gradient, variable)])
        actual_steps = step
        _limit_displacement(variable, initial, config.max_rms_displacement)
        # Evaluate the projected, updated point so scores and saved z agree.
        metric_tensor, token_tensor = kernel.evaluate(
            variable.read_value(), initial, lengths_tensor, preferences, seeds_tensor,
        )
        metrics = metric_tensor.numpy()
        final_loss = float(metrics[0])
        if not math.isfinite(final_loss):
            stop_reason = "nonfinite_loss"
            break
        if step in checkpoints:
            captured_latents[step] = np.asarray(variable.numpy(), dtype=np.float32)
        if final_loss < best_loss:
            best_loss = final_loss
            best_values = tf.identity(variable)
            best_tokens = token_tensor.numpy()
            best_metrics = metrics
            best_step = step
        # Preserve every improvement, but accumulate small gains until the
        # early-stopping reference has improved by the configured threshold.
        relative_improvement = (early_stop_reference_loss - best_loss) / max(
            abs(early_stop_reference_loss), 1e-8,
        )
        significant = (
            best_loss < early_stop_reference_loss
            and relative_improvement >= config.min_relative_improvement
        )
        if significant:
            early_stop_reference_loss = best_loss
            stagnant_count = 0
        else:
            stagnant_count += 1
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
            checkpoint_latents=tuple(sorted(captured_latents.items())),
            **initial_audit,
        )

    variable.assign(best_values)
    final_metrics = best_metrics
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
            checkpoint_latents=tuple(sorted(captured_latents.items())),
            **initial_audit,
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
        checkpoint_latents=tuple(sorted(captured_latents.items())),
        initial_sequences=initial_sequences,
        scored_sequences=tuple(
            decode_tokens(tokens[:int(length)])
            for tokens, length in zip(best_tokens, sequence_lengths, strict=True)
        ) if hard_mode else (),
        scored_lengths=sequence_lengths.copy() if hard_mode else None,
        row_seeds=seed_values.copy() if hard_mode else None,
        best_steps=np.where(sequence_lengths > 0, best_step, 0).astype(np.int32) if hard_mode else None,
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
