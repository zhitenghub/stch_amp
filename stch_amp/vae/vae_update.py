"""Update the VAE with current, historical and replay short peptides."""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import asdict, dataclass, field, replace
from numbers import Integral
from pathlib import Path
from time import perf_counter
from typing import Mapping, Sequence

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..reproducibility import set_global_determinism
from ..sequence.fasta_utils import (
    encode_sequences,
    is_standard_sequence,
    normalize_sequence,
)
from ..sequence.peptide_features import low_complexity_penalty
from .decoder_utils import DECODER_LENGTH_MODE, sample_decoder
from .tchebycheff import (
    TchebycheffConfig,
    property_loss_from_logits,
)


@dataclass(frozen=True)
class VAEUpdateConfig:
    """Small update using reconstruction, KL and Tchebycheff property loss."""

    max_length: int = 40
    feedback_max_length: int = 40
    feedback_cluster_cap_fraction: float = 1.0
    feedback_rank_by_stch: bool = False
    feedback_max_run_length: int = 3
    # Empty bands select across the full legal range without length quotas.
    feedback_length_bands: tuple[tuple[int, int, float], ...] = ()
    beta: float = 0.05
    property_loss_weight: float = 0.10
    learning_rate: float = 3e-5
    epochs: int = 3
    batch_size: int = 128
    current_candidate_fraction: float = 0.25
    historical_candidate_fraction: float = 0.25
    no_history_current_candidate_fraction: float = 0.50
    # When set, use this many distinct current and replay sequences, no history.
    fixed_feedback_count: int | None = None
    # In this mode fixed_feedback_count is the complete generated training set.
    generated_feedback_only: bool = False
    min_training_size: int = 1024
    validation_fraction: float = 0.10
    seed: int = 23
    gradient_clip_norm: float = 1.0
    temperature: float = 0.85
    diagnostic_samples: int = 256
    min_kl_per_dimension: float = 1e-4
    show_progress: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.generated_feedback_only, bool):
            raise TypeError("generated_feedback_only must be boolean.")
        if self.generated_feedback_only and self.fixed_feedback_count is None:
            raise ValueError("Generated-only feedback requires a fixed total count.")
        if self.fixed_feedback_count is not None and (
            isinstance(self.fixed_feedback_count, bool)
            or not isinstance(self.fixed_feedback_count, Integral)
            or self.fixed_feedback_count < 1
        ):
            raise ValueError("fixed_feedback_count must be a positive integer.")
        for name in (
            "max_length",
            "feedback_max_length",
            "feedback_max_run_length",
            "epochs",
            "batch_size",
            "min_training_size",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive.")
        if self.feedback_max_length > self.max_length:
            raise ValueError(
                "feedback_max_length must not exceed the Decoder max_length."
            )
        cluster_cap_fraction = float(self.feedback_cluster_cap_fraction)
        if (
            not math.isfinite(cluster_cap_fraction)
            or not 0.0 < cluster_cap_fraction <= 1.0
        ):
            raise ValueError(
                "feedback_cluster_cap_fraction must be finite and in (0, 1]."
            )
        normalized_bands: list[tuple[int, int, float]] = []
        previous_maximum = 0
        total_fraction = 0.0
        for value in self.feedback_length_bands:
            if len(value) != 3:
                raise ValueError(
                    "Each feedback length band must contain minimum, maximum, "
                    "and target fraction."
                )
            minimum, maximum, fraction = value
            if (
                isinstance(minimum, bool)
                or not isinstance(minimum, Integral)
                or isinstance(maximum, bool)
                or not isinstance(maximum, Integral)
            ):
                raise TypeError("Feedback length limits must be integers.")
            minimum = int(minimum)
            maximum = int(maximum)
            fraction = float(fraction)
            if minimum <= previous_maximum or maximum < minimum:
                raise ValueError(
                    "Feedback length bands must be ordered, non-overlapping, "
                    "and non-empty."
                )
            if maximum > self.feedback_max_length:
                raise ValueError(
                    "Feedback length bands must not exceed feedback_max_length."
                )
            if not math.isfinite(fraction) or fraction <= 0.0:
                raise ValueError(
                    "Feedback length-band fractions must be positive and finite."
                )
            normalized_bands.append((minimum, maximum, fraction))
            previous_maximum = maximum
            total_fraction += fraction
        if normalized_bands and not math.isclose(
            total_fraction, 1.0, rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError("Feedback length-band fractions must sum to one.")
        object.__setattr__(self, "feedback_length_bands", tuple(normalized_bands))
        if self.diagnostic_samples < 1:
            raise ValueError("diagnostic_samples must be positive.")
        for name in ("beta", "property_loss_weight", "min_kl_per_dimension"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        for name in ("learning_rate", "gradient_clip_norm", "temperature"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite.")
        current_fraction = float(self.current_candidate_fraction)
        historical_fraction = float(self.historical_candidate_fraction)
        no_history_fraction = float(
            self.no_history_current_candidate_fraction
        )
        if (
            not math.isfinite(current_fraction)
            or not 0.0 < current_fraction < 1.0
        ):
            raise ValueError(
                "current_candidate_fraction must be finite and in (0, 1)."
            )
        if not math.isfinite(historical_fraction) or historical_fraction < 0.0:
            raise ValueError(
                "historical_candidate_fraction must be finite and non-negative."
            )
        if not self.generated_feedback_only and current_fraction + historical_fraction >= 1.0:
            raise ValueError(
                "Current and historical candidate fractions must leave room "
                "for short-peptide replay."
            )
        if (
            not math.isfinite(no_history_fraction)
            or not 0.0 < no_history_fraction < 1.0
        ):
            raise ValueError(
                "no_history_current_candidate_fraction must be finite and in "
                "(0, 1)."
            )
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be strictly between zero and one.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer.")


@dataclass(frozen=True)
class VAEUpdateResult:
    accepted: bool
    encoder_path: str
    decoder_path: str
    output_dir: str
    metrics: dict[str, object]
    reasons: tuple[str, ...] = field(default_factory=tuple)


def _normalized_edit_distance(left: str, right: str) -> float:
    """Exact unit-cost edit distance divided by the longer sequence length."""
    if left == right:
        return 0.0
    return Levenshtein.distance(left, right) / max(len(left), len(right))


def _cluster_count(sequences: Sequence[str], identity_threshold: float) -> int:
    representatives: list[str] = []
    for sequence in dict.fromkeys(sequences):
        if any(
            1.0 - _normalized_edit_distance(sequence, representative)
            >= identity_threshold
            for representative in representatives
        ):
            continue
        representatives.append(sequence)
    return len(representatives)


def sequence_set_metrics(
    sequences: Sequence[str],
    *,
    identity_threshold: float = 0.80,
    known_sequences: Sequence[str] = (),
) -> dict[str, float | int]:
    unique = list(dict.fromkeys(sequences))
    distances = [
        _normalized_edit_distance(unique[left], unique[right])
        for left in range(len(unique))
        for right in range(left + 1, len(unique))
    ]
    median_distance = float(np.median(distances)) if distances else 0.0
    cluster_count = _cluster_count(unique, identity_threshold)
    known = list(dict.fromkeys(known_sequences))
    novelty = 1.0
    if unique and known:
        novelty = float(
            np.median(
                [
                    min(_normalized_edit_distance(sequence, prior) for prior in known)
                    for sequence in unique
                ]
            )
        )
    return {
        "sequence_count": len(sequences),
        "unique_count": len(unique),
        "unique_fraction": len(unique) / max(len(sequences), 1),
        "median_pairwise_edit_distance": median_distance,
        "cluster_count": cluster_count,
        "cluster_fraction": cluster_count / max(len(unique), 1),
        "median_novelty_from_reference": novelty,
    }


def sample_replay_sequences(
    csv_path: str | Path,
    count: int,
    *,
    sequence_column: str = "sequence",
    max_length: int = 60,
    seed: int = 23,
) -> list[str]:
    """Reservoir-sample canonical replay peptides without loading the full CSV."""

    if count <= 0:
        return []
    rng = np.random.default_rng(seed)
    reservoir: list[str] = []
    eligible = 0
    with Path(csv_path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if sequence_column not in (reader.fieldnames or []):
            raise ValueError(f"Column {sequence_column!r} was not found in {csv_path}.")
        for row in reader:
            sequence = normalize_sequence(row[sequence_column])
            if not is_standard_sequence(sequence) or len(sequence) > max_length:
                continue
            eligible += 1
            if len(reservoir) < count:
                reservoir.append(sequence)
                continue
            index = int(rng.integers(0, eligible))
            if index < count:
                reservoir[index] = sequence
    if len(reservoir) < count:
        raise RuntimeError(
            f"Only {len(reservoir)} eligible replay sequences were available; "
            f"{count} were requested."
        )
    return reservoir


def _reconstruction_loss(encoder: object, decoder: object, tokens: np.ndarray) -> float:
    from .seq_vae import masked_sparse_ce

    z_mean, _, _ = encoder(tokens, training=False)
    logits = decoder(z_mean, training=False)
    return float(masked_sparse_ce(tokens, logits).numpy())


def _mean_kl(encoder: object, tokens: np.ndarray) -> float:
    z_mean, z_log_var, _ = encoder.predict(tokens, verbose=0)
    values = -0.5 * np.sum(
        1.0 + z_log_var - np.square(z_mean) - np.exp(z_log_var),
        axis=1,
    )
    return float(np.mean(values))


def _generation_metrics(
    decoder: object,
    *,
    latent_dim: int,
    sample_count: int,
    temperature: float,
    seed: int,
    reference_sequences: Sequence[str],
) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    latents = rng.normal(size=(sample_count, latent_dim)).astype(np.float32)
    sequences = sample_decoder(
        decoder,
        latents,
        temperature=temperature,
        seed=seed,
    )
    metrics = sequence_set_metrics(
        sequences,
        known_sequences=reference_sequences,
    )
    lengths = np.asarray([len(sequence) for sequence in sequences], dtype=np.int32)
    metrics.update(
        {
            "low_complexity_fraction": float(
                np.mean(
                    [
                        low_complexity_penalty(sequence) > 0.65
                        for sequence in sequences
                    ]
                )
            ),
            "minimum_length": int(np.min(lengths)),
            "median_length": float(np.median(lengths)),
            "mean_length": float(np.mean(lengths)),
            "maximum_length": int(np.max(lengths)),
            "empty_fraction": float(np.mean(lengths == 0)),
        }
    )
    return metrics


def _json_safe(value: object) -> object:
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


@dataclass(frozen=True)
class _TrainingSourceCounts:
    total: int
    current: int
    historical_target: int
    historical: int
    replay: int
    history_fallback_applied: bool


def _prepare_candidate_pool(
    sequences: Sequence[str],
    preference_indices: Sequence[int] | np.ndarray | None,
    *,
    max_length: int,
    preference_count: int,
    source_name: str,
) -> tuple[list[str], np.ndarray]:
    if preference_indices is None:
        if sequences:
            raise ValueError(
                f"{source_name} preference indices are required."
            )
        preferences = np.empty(0, dtype=np.int32)
    else:
        raw_preferences = np.asarray(preference_indices)
        if raw_preferences.shape != (len(sequences),):
            raise ValueError(
                f"{source_name} preference indices must align with sequences."
            )
        if not np.issubdtype(raw_preferences.dtype, np.integer):
            raise TypeError(
                f"{source_name} preference indices must be integers."
            )
        if np.any(raw_preferences < 0) or np.any(
            raw_preferences >= preference_count
        ):
            raise ValueError(
                f"{source_name} preference index is outside configured vectors."
            )
        preferences = raw_preferences.astype(np.int32, copy=False)

    unique: dict[str, int] = {}
    for sequence, preference in zip(sequences, preferences):
        normalized = normalize_sequence(sequence)
        if not is_standard_sequence(normalized) or len(normalized) > max_length:
            continue
        unique.setdefault(normalized, int(preference))
    return list(unique), np.asarray(list(unique.values()), dtype=np.int32)


def _sample_candidate_pool(
    sequences: Sequence[str],
    preference_indices: np.ndarray,
    count: int,
    rng: np.random.Generator,
    *,
    include_all: bool = False,
) -> tuple[list[str], np.ndarray]:
    if count == 0:
        return [], np.empty(0, dtype=np.int32)
    if not sequences:
        raise ValueError("A non-empty candidate pool is required for sampling.")
    preferences = np.asarray(preference_indices, dtype=np.int32)
    if preferences.shape != (len(sequences),):
        raise ValueError("Candidate preferences must align with sequences.")
    active_preferences = np.unique(preferences)
    if not include_all and count <= len(sequences):
        per_preference, remainder = divmod(count, len(active_preferences))
        indices_list: list[int] = []
        selected: set[int] = set()
        for offset, preference in enumerate(active_preferences):
            source = np.flatnonzero(preferences == preference)
            quota = per_preference + (offset < remainder)
            for index in source[:quota]:
                value = int(index)
                indices_list.append(value)
                selected.add(value)
        while len(indices_list) < count:
            progressed = False
            for preference in active_preferences:
                source = np.flatnonzero(preferences == preference)
                for index in source:
                    value = int(index)
                    if value in selected:
                        continue
                    indices_list.append(value)
                    selected.add(value)
                    progressed = True
                    break
                if len(indices_list) >= count:
                    break
            if not progressed:
                raise RuntimeError("Unable to fill the candidate sample.")
        indices = np.asarray(indices_list, dtype=np.int32)
        indices = indices[rng.permutation(len(indices))]
        sampled_sequences = [sequences[int(index)] for index in indices]
        return sampled_sequences, preferences[indices]

    initial_indices = (
        np.arange(len(sequences), dtype=np.int32)
        if include_all
        else np.empty(0, dtype=np.int32)
    )
    remaining_count = count - len(initial_indices)
    if remaining_count < 0:
        raise ValueError("count cannot omit candidates when include_all is true.")
    per_preference, remainder = divmod(
        remaining_count,
        len(active_preferences),
    )
    extra_preferences = set(
        int(value)
        for value in rng.choice(
            active_preferences,
            size=remainder,
            replace=False,
        )
    )
    sampled_indices = initial_indices.tolist()
    for preference in active_preferences:
        source_indices = np.flatnonzero(preferences == preference)
        preference_count = per_preference + (
            int(preference) in extra_preferences
        )
        if preference_count == 0:
            continue
        sampled_indices.extend(
            int(index)
            for index in rng.choice(
                source_indices,
                size=preference_count,
                replace=preference_count > len(source_indices),
            )
        )
    indices = np.asarray(sampled_indices, dtype=np.int32)
    indices = indices[rng.permutation(len(indices))]
    sampled_sequences = [sequences[int(index)] for index in indices]
    return sampled_sequences, preferences[indices]


def _training_source_counts(
    current_unique_count: int,
    historical_unique_count: int,
    config: VAEUpdateConfig,
) -> _TrainingSourceCounts:
    if current_unique_count < 1:
        raise ValueError("current_unique_count must be positive.")
    if historical_unique_count < 0:
        raise ValueError("historical_unique_count must be non-negative.")
    if config.generated_feedback_only:
        total = current_unique_count + historical_unique_count
        if total != config.fixed_feedback_count:
            raise ValueError(f"Generated feedback requires exactly {config.fixed_feedback_count} distinct sequences; received {total}.")
        historical_target = int(round(total * config.historical_candidate_fraction))
        if historical_unique_count > historical_target:
            raise ValueError("Generated feedback exceeds its historical source quota.")
        return _TrainingSourceCounts(
            total=total, current=current_unique_count,
            historical_target=historical_target, historical=historical_unique_count,
            replay=0, history_fallback_applied=historical_unique_count < historical_target,
        )
    if config.fixed_feedback_count is not None:
        count = config.fixed_feedback_count
        if current_unique_count != count:
            raise ValueError(
                f"Fixed feedback requires exactly {count} distinct current "
                f"candidates; received {current_unique_count}."
            )
        return _TrainingSourceCounts(
            total=2 * count,
            current=count,
            historical_target=0,
            historical=0,
            replay=count,
            history_fallback_applied=False,
        )
    use_history = bool(
        historical_unique_count > 0
        and config.historical_candidate_fraction > 0.0
    )
    current_fraction = (
        config.current_candidate_fraction
        if use_history
        else config.no_history_current_candidate_fraction
    )
    historical_fraction = (
        config.historical_candidate_fraction if use_history else 0.0
    )
    replay_fraction = 1.0 - current_fraction - historical_fraction
    source_minimum = math.ceil(1.0 / replay_fraction)
    if use_history:
        source_minimum = max(
            source_minimum,
            math.ceil(1.0 / historical_fraction),
        )
    total = max(
        config.min_training_size,
        source_minimum,
        math.ceil(current_unique_count / current_fraction),
    )
    base_current_count = max(
        current_unique_count,
        int(math.floor(total * current_fraction + 1e-12)),
    )
    historical_target = int(
        math.floor(total * historical_fraction + 1e-12)
    )
    historical_count = min(historical_target, historical_unique_count)
    current_count = base_current_count + historical_target - historical_count
    replay_count = total - current_count - historical_count
    if replay_count < 1:
        raise RuntimeError("VAE training fractions left no replay example.")
    return _TrainingSourceCounts(
        total=total,
        current=current_count,
        historical_target=historical_target,
        historical=historical_count,
        replay=replay_count,
        history_fallback_applied=not use_history,
    )


def _build_update_step(
    encoder: object,
    decoder: object,
    optimizer: object,
    strategy: object,
    predictors: Sequence[object],
    config: VAEUpdateConfig,
    guidance: TchebycheffConfig,
    cycle_seed: object,
) -> object:
    """Build one dynamic-batch distributed graph for this trainer."""
    import tensorflow as tf

    from .seq_vae import kl_divergence, masked_sparse_ce

    weights = [*encoder.trainable_weights, *decoder.trainable_weights]
    replica_count = strategy.num_replicas_in_sync
    preference_vectors = tf.constant(guidance.preference_vectors, tf.float32)

    def replica_step(
        tokens: tf.Tensor,
        guided: tf.Tensor,
        batch_preference_indices: tf.Tensor,
        local_count: tf.Tensor,
        global_count: tf.Tensor,
        global_guided_count: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        """Weight by global counts and clip only after summing replica gradients."""

        replica = tf.distribute.get_replica_context()
        replica_index = (
            int(tf.get_static_value(replica.replica_id_in_sync_group))
            if replica is not None else 0
        )
        with tf.GradientTape() as tape:
            z_mean, z_log_var, _ = encoder(tokens, training=True)
            # Runtime seed avoids capturing the first cycle's random seed.
            noise = tf.random.stateless_normal(tf.shape(z_mean), seed=tf.stack([
                cycle_seed,
                tf.cast(optimizer.iterations, tf.int64) * replica_count + replica_index,
            ]))
            z = z_mean + tf.exp(0.5 * z_log_var) * noise
            logits = decoder(z, training=True)
            reconstruction = masked_sparse_ce(tokens, logits)
            kl = kl_divergence(z_mean, z_log_var)
            guided_logits = tf.boolean_mask(logits, guided)
            guided_lengths = tf.boolean_mask(
                tf.reduce_sum(tf.cast(tokens != 0, tf.int32), axis=1),
                guided,
            )
            guided_count = tf.shape(guided_logits)[0]

            def guided_loss() -> tf.Tensor:
                preferences = tf.gather(
                    preference_vectors,
                    tf.boolean_mask(batch_preference_indices, guided),
                )
                value, _ = property_loss_from_logits(
                    guided_logits,
                    guided_lengths,
                    predictors[replica_index],
                    preferences,
                    guidance,
                )
                return value

            property_loss = tf.cond(
                guided_count > 0, guided_loss, lambda: tf.constant(0.0, tf.float32),
            )
            sample_fraction = tf.math.divide_no_nan(local_count, global_count)
            guided_fraction = tf.math.divide_no_nan(
                tf.cast(guided_count, tf.float32), global_guided_count,
            )
            reconstruction *= sample_fraction
            kl *= sample_fraction
            property_loss *= guided_fraction
            loss = (
                reconstruction + config.beta * kl
                + config.property_loss_weight * property_loss
            )
        gradients = tape.gradient(loss, weights)
        if any(gradient is None for gradient in gradients):
            raise RuntimeError("VAE update produced a disconnected trainable weight.")
        gradients = [tf.convert_to_tensor(gradient) for gradient in gradients]
        if replica is not None:
            gradients = replica.all_reduce("sum", gradients)
        clipped, _ = tf.clip_by_global_norm(gradients, config.gradient_clip_norm)
        # Keras sums gradients across replicas again in apply_gradients.
        optimizer.apply_gradients(zip(
            [gradient / replica_count for gradient in clipped], weights,
        ))
        return loss, reconstruction, kl, property_loss

    local_signature = (
        tf.TensorSpec([None, config.max_length], tf.int32),
        tf.TensorSpec([None], tf.bool),
        tf.TensorSpec([None], tf.int32),
        tf.TensorSpec([], tf.float32),
    )
    signature = tuple(local_signature for _ in range(replica_count))

    @tf.function(input_signature=[
        signature, tf.TensorSpec([], tf.float32), tf.TensorSpec([], tf.float32),
    ])
    def distributed_step(inputs, global_count, global_guided_count):
        distributed = strategy.experimental_distribute_values_from_function(
            lambda context: inputs[context.replica_id_in_sync_group],
        )
        return strategy.run(
            replica_step, args=(*distributed, global_count, global_guided_count),
        )

    return distributed_step


class VAEUpdateTrainer:
    """Run-scoped graph cache; weights and Adam state reset for every update."""

    def __init__(self, *, determinism_initialized: bool = False) -> None:
        self.determinism_initialized = determinism_initialized
        self.key = None
        self.encoder = None
        self.decoder = None
        self.optimizer = None
        self.initial_optimizer_values = ()
        self.step = None
        self.cycle_seed = None

    def prepare(
        self,
        encoder_path: str | Path,
        decoder_path: str | Path,
        strategy: object,
        predictors: Sequence[object],
        config: VAEUpdateConfig,
        guidance: TchebycheffConfig,
    ) -> bool:
        """Reload the adopted checkpoint, including non-trainable RNG state."""
        import tensorflow as tf
        from tensorflow import keras

        from .seq_vae import load_decoder, load_encoder

        key = (
            replace(config, seed=0), guidance, id(strategy),
            tuple(id(predictor) for predictor in predictors),
        )
        if self.key is not None and self.key != key:
            raise ValueError("Cached VAE trainer requires unchanged training configuration and models.")
        with strategy.scope():
            source_encoder = load_encoder(str(encoder_path))
            source_decoder = load_decoder(str(decoder_path))
            reused = self.key is not None
            if not reused:
                self.encoder, self.decoder = source_encoder, source_decoder
                self.optimizer = keras.optimizers.Adam(config.learning_rate)
                self.optimizer.build([
                    *self.encoder.trainable_weights, *self.decoder.trainable_weights,
                ])
                self.initial_optimizer_values = tuple(
                    variable.numpy().copy() for variable in self.optimizer.variables
                )
                self.cycle_seed = tf.Variable(config.seed, dtype=tf.int64, trainable=False)
                self.step = _build_update_step(
                    self.encoder, self.decoder, self.optimizer, strategy, predictors,
                    config, guidance, self.cycle_seed,
                )
                self.key = key
            else:
                for target, source in (
                    (self.encoder, source_encoder), (self.decoder, source_decoder),
                ):
                    if (target.to_json() != source.to_json()
                            or len(target.variables) != len(source.variables)):
                        raise ValueError("Cached VAE trainer checkpoint architecture changed.")
                    for variable, incoming in zip(target.variables, source.variables):
                        variable.assign(incoming)
                for variable, initial in zip(self.optimizer.variables, self.initial_optimizer_values):
                    variable.assign(initial)
                self.cycle_seed.assign(config.seed)
        return reused


def update_vae(
    encoder_path: str | Path,
    decoder_path: str | Path,
    current_sequences: Sequence[str],
    replay_sequences: Sequence[str],
    property_predictor: object,
    output_dir: str | Path,
    *,
    current_preference_indices: Sequence[int] | np.ndarray,
    historical_sequences: Sequence[str] = (),
    historical_preference_indices: Sequence[int] | np.ndarray | None = None,
    generated_validation_sequences: Sequence[str] = (),
    config: VAEUpdateConfig | None = None,
    guidance_config: TchebycheffConfig | None = None,
    strategy: object | None = None,
    property_predictors: Sequence[object] | None = None,
    trainer: VAEUpdateTrainer | None = None,
) -> VAEUpdateResult:
    """Fine-tune the VAE with current, historical and replay peptides."""

    update_started = perf_counter()
    import tensorflow as tf
    from tensorflow import keras


    config = config or VAEUpdateConfig()
    guidance = guidance_config or TchebycheffConfig()
    encoder_path = Path(encoder_path)
    decoder_path = Path(decoder_path)
    output_dir = Path(output_dir)
    preference_count = len(guidance.preference_vectors)
    current, current_preferences = _prepare_candidate_pool(
        current_sequences,
        current_preference_indices,
        max_length=config.feedback_max_length,
        preference_count=preference_count,
        source_name="Current candidate",
    )
    historical, historical_preferences = _prepare_candidate_pool(
        historical_sequences if config.fixed_feedback_count is None or config.generated_feedback_only else (),
        historical_preference_indices if config.fixed_feedback_count is None or config.generated_feedback_only else None,
        max_length=config.feedback_max_length,
        preference_count=preference_count,
        source_name="Historical candidate",
    )
    current_set = set(current)
    historical_keep = np.asarray(
        [sequence not in current_set for sequence in historical],
        dtype=bool,
    )
    historical = [
        sequence
        for sequence, keep in zip(historical, historical_keep)
        if keep
    ]
    historical_preferences = historical_preferences[historical_keep]
    replay = list(
        dict.fromkeys(
            normalize_sequence(sequence)
            for sequence in replay_sequences
            if is_standard_sequence(normalize_sequence(sequence))
            and len(normalize_sequence(sequence)) <= config.feedback_max_length
        )
    )
    if not current:
        raise ValueError(
            "No valid current-cycle sequence was supplied for VAE update."
        )
    candidate_set = current_set | set(historical)
    independent_replay = [
        sequence for sequence in replay if sequence not in candidate_set
    ]
    if not config.generated_feedback_only and len(independent_replay) < 2:
        raise ValueError(
            "At least two replay sequences disjoint from current and historical "
            "candidates are required."
        )

    rng = np.random.default_rng(config.seed)
    source_counts = _training_source_counts(
        len(current),
        len(historical),
        config,
    )
    total = source_counts.total
    validation_count = max(1, int(round(total * config.validation_fraction)))
    if not config.generated_feedback_only and len(independent_replay) <= validation_count:
        raise ValueError("The short-peptide replay pool is too small for validation.")
    if (
        config.fixed_feedback_count is not None
        and not config.generated_feedback_only
        and len(independent_replay) < validation_count + source_counts.replay
    ):
        raise ValueError(
            "Fixed feedback requires enough distinct replay sequences for "
            "both training and separate validation."
        )
    order = rng.permutation(len(independent_replay))
    validation_sequences = [
        independent_replay[int(index)] for index in order[:validation_count]
    ]
    replay_pool = [
        independent_replay[int(index)] for index in order[validation_count:]
    ]
    if config.generated_feedback_only:
        if replay_sequences:
            raise ValueError("Generated-only feedback must not receive UniRef replay sequences.")
        validation_sequences = [normalize_sequence(sequence) for sequence in generated_validation_sequences]
        if (
            len(validation_sequences) != validation_count
            or len(set(validation_sequences)) != validation_count
            or candidate_set.intersection(validation_sequences)
            or any(not is_standard_sequence(sequence) or len(sequence) > config.feedback_max_length
                   for sequence in validation_sequences)
        ):
            raise ValueError("Generated validation must have the exact held-out count, valid unique sequences, and no training overlap.")
    sampled_current, sampled_current_preferences = _sample_candidate_pool(
        current,
        current_preferences,
        source_counts.current,
        rng,
        include_all=True,
    )
    sampled_historical, sampled_historical_preferences = _sample_candidate_pool(
        historical,
        historical_preferences,
        source_counts.historical,
        rng,
        include_all=source_counts.historical >= len(historical),
    )
    training_sequences = [
        *sampled_current,
        *sampled_historical,
        *rng.choice(
            replay_pool,
            size=source_counts.replay,
            replace=config.fixed_feedback_count is None,
        ).tolist(),
    ]
    training_preferences = np.concatenate(
        [
            sampled_current_preferences,
            sampled_historical_preferences,
            np.full(source_counts.replay, -1, dtype=np.int32),
        ]
    )
    permutation = rng.permutation(total)
    training_sequences = [training_sequences[int(index)] for index in permutation]
    training_preferences = training_preferences[permutation]
    property_mask = training_preferences >= 0
    training_tokens = encode_sequences(training_sequences, max_length=config.max_length)
    validation_tokens = encode_sequences(
        validation_sequences,
        max_length=config.max_length,
    )

    preparation_seconds = perf_counter() - update_started
    model_setup_started = perf_counter()
    trainer = trainer or VAEUpdateTrainer()
    if not trainer.determinism_initialized:
        set_global_determinism(config.seed, tf)
        trainer.determinism_initialized = True
    else:
        # Reset host RNGs for model loading (including Dropout seed creation),
        # without tf.random.set_seed(), which clears TF's execution cache.
        random.seed(config.seed)
        np.random.seed(config.seed)
    strategy = strategy or tf.distribute.get_strategy()
    predictors = tuple(property_predictors) if property_predictors is not None else (property_predictor,)
    replica_count = strategy.num_replicas_in_sync
    if len(predictors) != replica_count:
        raise ValueError("VAE update needs one property predictor per training replica.")
    trainer_reused = trainer.prepare(
        encoder_path, decoder_path, strategy, predictors, config, guidance,
    )
    encoder, decoder = trainer.encoder, trainer.decoder
    distributed_step = trainer.step
    latent_dim = int(encoder.output_shape[0][-1])
    if int(decoder.output_shape[1]) != config.max_length:
        raise ValueError("VAE Decoder length does not match vae_update.max_length.")
    if int(getattr(property_predictor, "max_length")) != config.max_length:
        raise ValueError("Property predictor and VAE must use the same max_length.")
    model_setup_seconds = perf_counter() - model_setup_started

    history: list[dict[str, float | int]] = []
    step_seconds: list[float] = []
    training_started = perf_counter()
    batches_per_epoch = math.ceil(total / config.batch_size)
    for epoch in range(1, config.epochs + 1):
        epoch_order = rng.permutation(total)
        sums = {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0, "property": 0.0}
        progress = None
        if config.show_progress:
            progress = keras.utils.Progbar(
                batches_per_epoch,
                stateful_metrics=["loss", "property"],
            )
        for batch_number, start in enumerate(
            range(0, total, config.batch_size),
            start=1,
        ):
            indices = epoch_order[start : start + config.batch_size]
            tokens = tf.convert_to_tensor(training_tokens[indices], dtype=tf.int32)
            guided = tf.convert_to_tensor(property_mask[indices], dtype=tf.bool)
            batch_preference_indices = tf.convert_to_tensor(
                training_preferences[indices],
                dtype=tf.int32,
            )
            shards = np.array_split(np.arange(len(indices)), replica_count)

            def replica_inputs(shard):
                count = len(shard)
                # An empty last shard contributes zero without evaluating empty model tensors.
                selected = shard if count else np.asarray([0])
                return (
                    tf.gather(tokens, selected),
                    tf.gather(guided, selected) if count else tf.constant([False]),
                    tf.gather(batch_preference_indices, selected),
                    tf.constant(float(count)),
                )

            distributed = tuple(replica_inputs(shard) for shard in shards)
            step_started = perf_counter()
            result = distributed_step(
                distributed, tf.constant(float(len(indices))),
                tf.cast(tf.reduce_sum(tf.cast(guided, tf.int32)), tf.float32),
            )
            values = {
                name: float(strategy.reduce(tf.distribute.ReduceOp.SUM, value, axis=None).numpy())
                for name, value in zip(("loss", "reconstruction", "kl", "property"), result)
            }
            # Reading reduced tensors above synchronizes the measured GPU work.
            step_seconds.append(perf_counter() - step_started)
            if not all(math.isfinite(value) for value in values.values()):
                raise RuntimeError("VAE update produced a non-finite loss.")
            for name, value in values.items():
                sums[name] += value
            if progress is not None:
                progress.update(
                    batch_number,
                    values=[("loss", values["loss"]), ("property", values["property"])],
                )
        history.append(
            {
                "epoch": epoch,
                **{name: value / batches_per_epoch for name, value in sums.items()},
            }
        )

    training_seconds = perf_counter() - training_started
    validation_started = perf_counter()
    reconstruction = _reconstruction_loss(encoder, decoder, validation_tokens)
    kl = _mean_kl(encoder, validation_tokens)
    validation_seconds = perf_counter() - validation_started
    reasons: list[str] = []
    if not math.isfinite(reconstruction):
        reasons.append("updated_reconstruction_loss_nonfinite")
    if not math.isfinite(kl):
        reasons.append("updated_latent_kl_nonfinite")
    elif kl / max(latent_dim, 1) < config.min_kl_per_dimension:
        reasons.append("latent_kl_below_minimum")
    candidate_references = [*current, *historical]
    diagnostics_started = perf_counter()
    generation = _generation_metrics(
        decoder,
        latent_dim=latent_dim,
        sample_count=config.diagnostic_samples,
        temperature=config.temperature,
        seed=config.seed,
        reference_sequences=candidate_references,
    )
    diagnostics_seconds = perf_counter() - diagnostics_started
    saving_started = perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_encoder = output_dir / "encoder.keras"
    output_decoder = output_dir / "decoder.keras"
    encoder.save(output_encoder)
    decoder.save(output_decoder)
    metrics: dict[str, object] = {
        "timing_seconds": {
            "data_preparation": preparation_seconds,
            "model_and_optimizer_setup": model_setup_seconds,
            "training_total": training_seconds,
            "first_training_step": step_seconds[0] if step_seconds else 0.0,
            "remaining_training_steps_total": sum(step_seconds[1:]),
            "remaining_training_steps_mean": (
                float(np.mean(step_seconds[1:])) if len(step_seconds) > 1 else 0.0
            ),
            "validation": validation_seconds,
            "generation_diagnostics": diagnostics_seconds,
            "model_save": perf_counter() - saving_started,
            "total_before_metadata_write": perf_counter() - update_started,
        },
        "training_step_count": len(step_seconds),
        "training_graph_reused": trainer_reused,
        "training_function_trace_count": distributed_step.experimental_get_tracing_count(),
        "training_replicas": replica_count,
        "accepted": not reasons,
        "training_examples": total,
        "generated_feedback_only": config.generated_feedback_only,
        "training_sequences": training_sequences if config.generated_feedback_only else None,
        "validation_sequences": validation_sequences if config.generated_feedback_only else None,
        "validation_examples": len(validation_sequences),
        "unique_current_candidates_available": len(current),
        "unique_historical_candidates_available": len(historical),
        "unique_current_candidates_used": len(set(sampled_current)),
        "unique_historical_candidates_used": len(set(sampled_historical)),
        "current_candidate_training_examples": source_counts.current,
        "historical_candidate_training_examples": source_counts.historical,
        "historical_candidate_target_examples": (
            source_counts.historical_target
        ),
        "historical_candidate_shortfall_reassigned_to_current": (
            source_counts.historical_target - source_counts.historical
        ),
        "short_peptide_replay_training_examples": source_counts.replay,
        "unique_replay_sequences_used": len(set(
            training_sequences[index] for index, preference in enumerate(training_preferences)
            if preference == -1
        )),
        "current_candidate_training_fraction": source_counts.current / total,
        "historical_candidate_training_fraction": (
            source_counts.historical / total
        ),
        "short_peptide_replay_training_fraction": source_counts.replay / total,
        "guided_training_fraction": float(np.mean(property_mask)),
        "current_candidate_training_examples_by_preference": np.bincount(
            sampled_current_preferences,
            minlength=preference_count,
        ),
        "historical_candidate_training_examples_by_preference": np.bincount(
            sampled_historical_preferences,
            minlength=preference_count,
        ),
        "history_fallback_applied": source_counts.history_fallback_applied,
        "epochs_completed": len(history),
        "updated_reconstruction_loss": reconstruction,
        "updated_kl_loss": kl,
        "updated_generation": generation,
        "training_history": history,
    }
    metadata = {
        "config": asdict(config),
        "tchebycheff": asdict(guidance),
        "decoder_length_mode": DECODER_LENGTH_MODE,
        "source_encoder": str(encoder_path.resolve()),
        "source_decoder": str(decoder_path.resolve()),
        "loss": (
            "reconstruction + beta * KL + property_loss_weight * "
            "smooth_Tchebycheff(fixed_scale_softplus_MIC, fixed_scale_softplus_HC50)"
        ),
        "property_loss_scope": (
            "current-cycle and historical candidates; original preference "
            "labels preserved"
        ),
        "historical_candidate_scope": (
            "qualified, preference-balanced, diverse candidates from earlier "
            "cycles in the same run"
        ),
        "short_peptide_replay_scope": "disabled" if config.generated_feedback_only else "reconstruction and KL only",
        "validation_scope": (
            "held-out generated candidates, excluded from every feedback set in this run"
            if config.generated_feedback_only else
            "held out from this update's replay samples; not independent of "
            "the original VAE pretraining data"
        ),
        "model_adoption": "no old/new performance comparison; numerical and KL checks only",
        "metrics": metrics,
        "reasons": reasons,
    }
    with (output_dir / "update_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(
            _json_safe(metadata),
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    return VAEUpdateResult(
        accepted=not reasons,
        encoder_path=str(output_encoder),
        decoder_path=str(output_decoder),
        output_dir=str(output_dir),
        metrics=_json_safe(metrics),
        reasons=tuple(reasons),
    )


__all__ = [
    "VAEUpdateConfig",
    "VAEUpdateResult",
    "sample_replay_sequences",
    "sequence_set_metrics",
    "update_vae",
]
