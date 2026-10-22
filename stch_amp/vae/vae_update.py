"""Update the VAE with current and historical generated peptides."""

from __future__ import annotations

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

from ..config_io import to_jsonable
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
    """Update from a fixed set of current and historical generated peptides."""

    max_length: int = 40
    feedback_max_length: int = 40
    feedback_cluster_cap_fraction: float = 1.0
    feedback_max_run_length: int = 3
    beta: float = 0.05
    property_loss_weight: float = 0.10
    learning_rate: float = 3e-5
    epochs: int = 3
    batch_size: int = 128
    gradient_accumulation_steps: int = 1
    fixed_feedback_count: int = 2000
    historical_candidate_fraction: float = 0.50
    validation_fraction: float = 0.10
    seed: int = 23
    gradient_clip_norm: float = 1.0
    temperature: float = 0.85
    diagnostic_samples: int = 256
    min_kl_per_dimension: float = 1e-4
    show_progress: bool = True

    @classmethod
    def from_config(cls, values: Mapping[str, object]) -> "VAEUpdateConfig":
        """Read current generated-feedback snapshots, including their retired knobs."""
        if values.get("generated_feedback_only", True) is not True or values.get("empirical_replay_fraction", 0.0) != 0.0:
            raise ValueError("Only generated-feedback VAE updates are supported.")
        if values.get("feedback_rank_by_stch", True) is not True or values.get("feedback_length_bands", ()):
            raise ValueError("Only STCH feedback without length quotas is supported.")
        retired = {
            "feedback_rank_by_stch", "feedback_length_bands",
            "generated_feedback_only", "current_candidate_fraction",
            "no_history_current_candidate_fraction", "min_training_size",
            "empirical_replay_manifest_path", "empirical_replay_fraction",
            "empirical_replay_mic_max_um", "empirical_replay_validation_fraction",
            "empirical_replay_kmer_size", "empirical_replay_jaccard_threshold",
            "empirical_replay_species",
        }
        return cls(**{key: value for key, value in values.items() if key not in retired})

    def __post_init__(self) -> None:
        for name in (
            "max_length", "feedback_max_length", "feedback_max_run_length",
            "epochs", "batch_size", "gradient_accumulation_steps",
            "fixed_feedback_count", "diagnostic_samples",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.feedback_max_length > self.max_length:
            raise ValueError("feedback_max_length must not exceed the Decoder max_length.")
        cluster_cap_fraction = float(self.feedback_cluster_cap_fraction)
        if (
            not math.isfinite(cluster_cap_fraction)
            or not 0.0 < cluster_cap_fraction <= 1.0
        ):
            raise ValueError(
                "feedback_cluster_cap_fraction must be finite and in (0, 1]."
            )
        for name in ("beta", "property_loss_weight", "min_kl_per_dimension"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative.")
        for name in ("learning_rate", "gradient_clip_norm", "temperature"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite.")
        fraction = float(self.historical_candidate_fraction)
        if not math.isfinite(fraction) or not 0.0 <= fraction < 1.0:
            raise ValueError("historical_candidate_fraction must be finite and in [0, 1).")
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


def sample_empirical_activity_sequences(
    training_by_species: Mapping[str, Sequence[tuple[str, int]]],
    *,
    count: int,
    excluded_sequences: Sequence[str],
    seed: int,
) -> list[str]:
    """Sample measured active sequences equally by species and homology group."""

    if count < 0:
        raise ValueError("count must be non-negative.")
    if count == 0:
        return []
    excluded = set(excluded_sequences)
    species = tuple(sorted(training_by_species))
    if not species:
        raise ValueError("training_by_species must not be empty.")
    rng = np.random.default_rng(seed)
    quotas = np.full(len(species), count // len(species), dtype=np.int32)
    quotas[: count % len(species)] += 1
    sampled: list[str] = []
    for name, quota in zip(species, quotas):
        groups: dict[int, list[str]] = {}
        for sequence, group_id in training_by_species[name]:
            if sequence not in excluded:
                groups.setdefault(int(group_id), []).append(sequence)
        if not groups:
            raise ValueError(
                f"No eligible empirical activity replay remains for {name!r}."
            )
        group_ids = np.asarray(sorted(groups), dtype=np.int32)
        selected_groups = rng.choice(group_ids, size=int(quota), replace=True)
        for group_id in selected_groups:
            candidates = groups[int(group_id)]
            sampled.append(candidates[int(rng.integers(len(candidates)))])
    return sampled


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
    return to_jsonable(value, convert_dataclasses=False)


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


def _shuffle_candidate_pool(
    sequences: Sequence[str], preference_indices: np.ndarray, rng: np.random.Generator,
) -> tuple[list[str], np.ndarray]:
    """Keep every selected candidate once, preserving its preference label."""
    preferences = np.asarray(preference_indices, dtype=np.int32)
    if preferences.shape != (len(sequences),):
        raise ValueError("Candidate preferences must align with sequences.")
    indices = rng.permutation(len(sequences))
    return [sequences[int(index)] for index in indices], preferences[indices]


def _training_source_counts(
    current_unique_count: int,
    historical_unique_count: int,
    config: VAEUpdateConfig,
) -> _TrainingSourceCounts:
    if current_unique_count < 1:
        raise ValueError("current_unique_count must be positive.")
    if historical_unique_count < 0:
        raise ValueError("historical_unique_count must be non-negative.")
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
    """Accumulate microbatch gradients, then clip and update once per batch."""
    import tensorflow as tf

    from .seq_vae import kl_divergence, masked_sparse_ce

    weights = [*encoder.trainable_weights, *decoder.trainable_weights]
    replica_count = strategy.num_replicas_in_sync
    preference_vectors = tf.constant(guidance.preference_vectors, tf.float32)
    latent_dim = int(encoder.output_shape[0][-1])

    def replica_step(
        tokens: tf.Tensor,
        guided: tf.Tensor,
        batch_preference_indices: tf.Tensor,
        local_count: tf.Tensor,
        global_count: tf.Tensor,
        global_guided_count: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        """Weight by full-batch counts before accumulation and replica reduction."""

        replica = tf.distribute.get_replica_context()
        replica_index = (
            int(tf.get_static_value(replica.replica_id_in_sync_group))
            if replica is not None else 0
        )
        step_seed = tf.stack([
            cycle_seed,
            tf.cast(optimizer.iterations, tf.int64) * replica_count + replica_index,
        ])
        # Generate small random tensors once per logical batch. Slicing them
        # preserves row assignments instead of restarting the RNG per microbatch.
        noise = tf.random.stateless_normal(
            [tf.shape(tokens)[0], latent_dim], seed=step_seed,
        )
        sampling_seed = tf.random.experimental.stateless_fold_in(
            step_seed, tf.constant(1, tf.int64),
        )
        guided_seeds = tf.random.stateless_uniform(
            [tf.reduce_sum(tf.cast(guided, tf.int32))], seed=sampling_seed,
            minval=0, maxval=2**31 - 1, dtype=tf.int64,
        )
        row_seeds = tf.scatter_nd(
            tf.where(guided), guided_seeds, tf.cast(tf.shape(guided), tf.int64),
        )
        count = tf.cast(local_count, tf.int32)

        def microbatch_gradients(
            start: tf.Tensor, stop: tf.Tensor,
        ) -> tuple[tuple[tf.Tensor, ...], tuple[tf.Tensor, ...]]:
            # A zero-row replica/microbatch uses one dummy row with zero weight.
            # This keeps model tensors nonempty and collective calls aligned.
            indices = tf.range(start, tf.maximum(stop, start + 1))
            micro_tokens = tf.gather(tokens, indices)
            micro_guided = tf.logical_and(tf.gather(guided, indices), stop > start)
            with tf.GradientTape() as tape:
                z_mean, z_log_var, _ = encoder(micro_tokens, training=True)
                z = z_mean + tf.exp(0.5 * z_log_var) * tf.gather(noise, indices)
                logits = decoder(z, training=True)
                reconstruction = masked_sparse_ce(micro_tokens, logits)
                kl = kl_divergence(z_mean, z_log_var)
                guided_logits = tf.boolean_mask(logits, micro_guided)
                guided_lengths = tf.boolean_mask(
                    tf.reduce_sum(tf.cast(micro_tokens != 0, tf.int32), axis=1),
                    micro_guided,
                )
                guided_count = tf.shape(guided_logits)[0]

                def guided_loss() -> tf.Tensor:
                    micro_preferences = tf.boolean_mask(
                        tf.gather(batch_preference_indices, indices), micro_guided,
                    )
                    micro_seeds = tf.boolean_mask(
                        tf.gather(row_seeds, indices), micro_guided,
                    )
                    preferences = tf.gather(preference_vectors, micro_preferences)
                    value, _ = property_loss_from_logits(
                        guided_logits, guided_lengths, predictors[replica_index],
                        preferences, guidance, input_mode="hard_straight_through",
                        row_seeds=micro_seeds, mask_empty_rows=False,
                    )
                    return value

                property_loss = tf.cond(
                    guided_count > 0, guided_loss, lambda: tf.constant(0.0, tf.float32),
                )
                sample_fraction = tf.math.divide_no_nan(
                    tf.cast(stop - start, tf.float32), global_count,
                )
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
            return (loss, reconstruction, kl, property_loss), tuple(
                tf.convert_to_tensor(gradient) for gradient in gradients
            )

        if config.gradient_accumulation_steps == 1:
            values, gradients = microbatch_gradients(tf.constant(0), count)
        else:
            # All replicas use the same loop count, including uneven final batches.
            microbatch_count = tf.minimum(
                int(config.gradient_accumulation_steps),
                tf.cast(tf.math.ceil(global_count / replica_count), tf.int32),
            )

            def accumulate(
                index: tf.Tensor, values: tuple[tf.Tensor, ...],
                gradients: tuple[tf.Tensor, ...],
            ) -> tuple[tf.Tensor, tuple[tf.Tensor, ...], tuple[tf.Tensor, ...]]:
                incoming_values, incoming_gradients = microbatch_gradients(
                    index * count // microbatch_count,
                    (index + 1) * count // microbatch_count,
                )
                return (
                    index + 1,
                    tuple(total + incoming for total, incoming in zip(
                        values, incoming_values,
                    )),
                    tuple(total + incoming for total, incoming in zip(
                        gradients, incoming_gradients,
                    )),
                )

            _, values, gradients = tf.while_loop(
                lambda index, *_: index < microbatch_count,
                accumulate,
                (tf.constant(0), (tf.constant(0.0),) * 4,
                 tuple(tf.zeros_like(weight) for weight in weights)),
                parallel_iterations=1,
            )
        if replica is not None:
            gradients = replica.all_reduce("sum", gradients)
        clipped, _ = tf.clip_by_global_norm(gradients, config.gradient_clip_norm)
        # Keras sums gradients across replicas again in apply_gradients.
        optimizer.apply_gradients(zip(
            [gradient / replica_count for gradient in clipped], weights,
        ))
        return values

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
    save_metadata: bool = True,
) -> VAEUpdateResult:
    """Fine-tune on generated feedback with separate generated validation."""

    update_started = perf_counter()
    if not save_metadata and any((Path(output_dir) / name).exists() for name in ("encoder.keras", "decoder.keras")):
        raise FileExistsError(f"Refusing to overwrite VAE weights in {output_dir}")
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
        historical_sequences,
        historical_preference_indices,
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
    if not current:
        raise ValueError("No valid current-cycle sequence was supplied for VAE update.")
    candidate_set = current_set | set(historical)

    rng = np.random.default_rng(config.seed)
    source_counts = _training_source_counts(
        len(current),
        len(historical),
        config,
    )
    total = source_counts.total
    validation_count = max(1, int(round(total * config.validation_fraction)))
    validation_sequences = [normalize_sequence(sequence) for sequence in generated_validation_sequences]
    if (
        len(validation_sequences) != validation_count
        or len(set(validation_sequences)) != validation_count
        or candidate_set.intersection(validation_sequences)
        or any(not is_standard_sequence(sequence) or len(sequence) > config.feedback_max_length
               for sequence in validation_sequences)
    ):
        raise ValueError("Generated validation must have the exact held-out count, valid unique sequences, and no training overlap.")
    sampled_current, sampled_current_preferences = _shuffle_candidate_pool(
        current,
        current_preferences,
        rng,
    )
    sampled_historical, sampled_historical_preferences = _shuffle_candidate_pool(
        historical,
        historical_preferences,
        rng,
    )
    training_sequences = [*sampled_current, *sampled_historical]
    training_preferences = np.concatenate([sampled_current_preferences, sampled_historical_preferences])
    total_training_examples = len(training_sequences)
    permutation = rng.permutation(total_training_examples)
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
    batches_per_epoch = math.ceil(total_training_examples / config.batch_size)
    for epoch in range(1, config.epochs + 1):
        epoch_order = rng.permutation(total_training_examples)
        sums = {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0, "property": 0.0}
        progress = None
        if config.show_progress:
            progress = keras.utils.Progbar(
                batches_per_epoch,
                stateful_metrics=["loss", "property"],
            )
        for batch_number, start in enumerate(
            range(0, total_training_examples, config.batch_size),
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
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "accepted": not reasons,
        "training_examples": total_training_examples,
        "generated_feedback_training_examples": total,
        "generated_feedback_only": True,
        "training_sequences": training_sequences,
        "validation_sequences": validation_sequences,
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
        "property_input_mode": "hard_straight_through",
        "source_encoder": str(encoder_path.resolve()),
        "source_decoder": str(decoder_path.resolve()),
        "loss": (
            "reconstruction + beta * KL + property_loss_weight * "
            "smooth_Tchebycheff(configured robust MIC/HC50 objectives)"
        ),
        "property_loss_scope": (
            "current-cycle and historical candidates; original preference "
            "labels preserved"
        ),
        "historical_candidate_scope": (
            "qualified, preference-balanced, diverse candidates from earlier "
            "cycles in the same run"
        ),
        "short_peptide_replay_scope": "disabled",
        "validation_scope": "held-out generated candidates, excluded from every feedback set in this run",
        "model_adoption": "no old/new performance comparison; numerical and KL checks only",
        "metrics": metrics,
        "reasons": reasons,
    }
    if save_metadata:
        with (output_dir / "update_metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(_json_safe(metadata), handle, indent=2, ensure_ascii=False, allow_nan=False)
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
    "sample_empirical_activity_sequences",
    "sequence_set_metrics",
    "update_vae",
]
