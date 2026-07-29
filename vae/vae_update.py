"""Apply a small property-aware VAE update with short-peptide replay."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..reproducibility import set_global_determinism
from ..sequence.fasta_utils import (
    encode_sequences,
    is_standard_sequence,
    normalize_sequence,
)
from ..sequence.peptide_features import low_complexity_penalty
from .decoder_utils import sample_decoder
from .tchebycheff import (
    TchebycheffConfig,
    preference_tensor,
    property_loss_from_logits,
)


@dataclass(frozen=True)
class VAEUpdateConfig:
    """Small update using reconstruction, KL and Tchebycheff property loss."""

    max_length: int = 60
    beta: float = 0.05
    property_loss_weight: float = 0.10
    learning_rate: float = 3e-5
    epochs: int = 3
    batch_size: int = 128
    generated_fraction: float = 0.40
    min_training_size: int = 1024
    validation_fraction: float = 0.10
    seed: int = 23
    gradient_clip_norm: float = 1.0
    temperature: float = 0.85
    diagnostic_samples: int = 256
    min_kl_per_dimension: float = 1e-4
    show_progress: bool = True

    def __post_init__(self) -> None:
        for name in ("max_length", "epochs", "batch_size", "min_training_size"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive.")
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
        if not 0.0 < self.generated_fraction < 1.0:
            raise ValueError(
                "generated_fraction must be strictly between zero and one."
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
    if left == right:
        return 0.0
    if not left or not right:
        return 1.0
    if len(left) > len(right):
        left, right = right, left
    previous = list(range(len(left) + 1))
    for row, right_residue in enumerate(right, start=1):
        current = [row]
        for column, left_residue in enumerate(left, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_residue != right_residue),
                )
            )
        previous = current
    return previous[-1] / max(len(left), len(right))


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
    import tensorflow as tf

    z_mean, _, _ = encoder(tokens, training=False)
    logits = decoder(z_mean, training=False)
    mask = tf.cast(tf.not_equal(tokens, 0), tf.float32)
    per_token = tf.keras.losses.sparse_categorical_crossentropy(
        tokens,
        logits,
        from_logits=True,
    )
    return float((tf.reduce_sum(per_token * mask) / (tf.reduce_sum(mask) + 1e-6)).numpy())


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
    lengths: np.ndarray,
    sample_count: int,
    temperature: float,
    seed: int,
    reference_sequences: Sequence[str],
) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    latents = rng.normal(size=(sample_count, latent_dim)).astype(np.float32)
    sampled_lengths = rng.choice(lengths, size=sample_count, replace=True)
    sequences = sample_decoder(
        decoder,
        latents,
        sampled_lengths,
        temperature=temperature,
        seed=seed,
    )
    metrics = sequence_set_metrics(
        sequences,
        known_sequences=reference_sequences,
    )
    metrics.update(
        {
            "low_complexity_fraction": float(
                np.mean([low_complexity_penalty(sequence) > 0.65 for sequence in sequences])
            ),
            "mean_length": float(np.mean([len(sequence) for sequence in sequences])),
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


def _balanced_generated_sample(
    sequences: Sequence[str],
    count: int,
    rng: np.random.Generator,
) -> list[str]:
    values = list(dict.fromkeys(sequences))
    if not values:
        return []
    return rng.choice(values, size=count, replace=count > len(values)).tolist()


def update_vae(
    encoder_path: str | Path,
    decoder_path: str | Path,
    generated_sequences: Sequence[str],
    replay_sequences: Sequence[str],
    property_predictor: object,
    output_dir: str | Path,
    *,
    config: VAEUpdateConfig | None = None,
    guidance_config: TchebycheffConfig | None = None,
) -> VAEUpdateResult:
    """Update the current VAE without comparing it with the previous checkpoint."""

    import tensorflow as tf
    from tensorflow import keras

    from .seq_vae import kl_divergence, load_decoder, load_encoder, masked_sparse_ce

    config = config or VAEUpdateConfig()
    guidance = guidance_config or TchebycheffConfig()
    encoder_path = Path(encoder_path)
    decoder_path = Path(decoder_path)
    output_dir = Path(output_dir)
    generated = list(
        dict.fromkeys(
            normalize_sequence(sequence)
            for sequence in generated_sequences
            if is_standard_sequence(normalize_sequence(sequence))
            and len(normalize_sequence(sequence)) <= config.max_length
        )
    )
    replay = list(
        dict.fromkeys(
            normalize_sequence(sequence)
            for sequence in replay_sequences
            if is_standard_sequence(normalize_sequence(sequence))
            and len(normalize_sequence(sequence)) <= config.max_length
        )
    )
    if not generated:
        raise ValueError("No valid generated sequence was supplied for VAE update.")
    independent_replay = [
        sequence for sequence in replay if sequence not in set(generated)
    ]
    if len(independent_replay) < 2:
        raise ValueError(
            "At least two replay sequences disjoint from generated candidates "
            "are required."
        )

    rng = np.random.default_rng(config.seed)
    total = max(
        config.min_training_size,
        math.ceil(len(generated) / config.generated_fraction),
    )
    validation_count = max(1, int(round(total * config.validation_fraction)))
    if len(independent_replay) <= validation_count:
        raise ValueError("The short-peptide replay pool is too small for validation.")
    order = rng.permutation(len(independent_replay))
    validation_sequences = [
        independent_replay[int(index)] for index in order[:validation_count]
    ]
    replay_pool = [
        independent_replay[int(index)] for index in order[validation_count:]
    ]
    generated_count = max(
        1,
        min(total - 1, int(round(total * config.generated_fraction))),
    )
    replay_count = total - generated_count
    training_sequences = [
        *_balanced_generated_sample(generated, generated_count, rng),
        *rng.choice(replay_pool, size=replay_count, replace=True).tolist(),
    ]
    property_mask = np.asarray(
        [True] * generated_count + [False] * replay_count,
        dtype=bool,
    )
    permutation = rng.permutation(total)
    training_sequences = [training_sequences[int(index)] for index in permutation]
    property_mask = property_mask[permutation]
    training_tokens = encode_sequences(training_sequences, max_length=config.max_length)
    validation_tokens = encode_sequences(
        validation_sequences,
        max_length=config.max_length,
    )

    set_global_determinism(config.seed, tf)
    encoder = load_encoder(str(encoder_path))
    decoder = load_decoder(str(decoder_path))
    latent_dim = int(encoder.output_shape[0][-1])
    if int(decoder.output_shape[1]) != config.max_length:
        raise ValueError("VAE Decoder length does not match vae_update.max_length.")
    if int(getattr(property_predictor, "max_length")) != config.max_length:
        raise ValueError("Property predictor and VAE must use the same max_length.")
    optimizer = keras.optimizers.Adam(config.learning_rate)
    history: list[dict[str, float | int]] = []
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
            with tf.GradientTape() as tape:
                z_mean, z_log_var, z = encoder(tokens, training=True)
                logits = decoder(z, training=True)
                reconstruction = masked_sparse_ce(tokens, logits)
                kl = kl_divergence(z_mean, z_log_var)
                guided_logits = tf.boolean_mask(logits, guided)
                guided_lengths = tf.boolean_mask(
                    tf.reduce_sum(tf.cast(tokens != 0, tf.int32), axis=1),
                    guided,
                )
                guided_count = int(tf.shape(guided_logits)[0].numpy())
                if guided_count:
                    preferences = preference_tensor(
                        guided_count,
                        guidance,
                        offset=(epoch - 1) * total + start,
                    )
                    property_loss, _ = property_loss_from_logits(
                        guided_logits,
                        guided_lengths,
                        property_predictor,
                        preferences,
                        guidance,
                    )
                else:
                    property_loss = tf.constant(0.0, dtype=tf.float32)
                loss = (
                    reconstruction
                    + config.beta * kl
                    + config.property_loss_weight * property_loss
                )
            weights = [*encoder.trainable_weights, *decoder.trainable_weights]
            gradients = tape.gradient(loss, weights)
            pairs = [
                (gradient, weight)
                for gradient, weight in zip(gradients, weights)
                if gradient is not None
            ]
            if not pairs:
                raise RuntimeError("VAE update produced no trainable gradient.")
            clipped, _ = tf.clip_by_global_norm(
                [gradient for gradient, _ in pairs],
                config.gradient_clip_norm,
            )
            optimizer.apply_gradients(zip(clipped, [weight for _, weight in pairs]))
            values = {
                "loss": float(loss.numpy()),
                "reconstruction": float(reconstruction.numpy()),
                "kl": float(kl.numpy()),
                "property": float(property_loss.numpy()),
            }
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

    reconstruction = _reconstruction_loss(encoder, decoder, validation_tokens)
    kl = _mean_kl(encoder, validation_tokens)
    reasons: list[str] = []
    if not math.isfinite(reconstruction):
        reasons.append("updated_reconstruction_loss_nonfinite")
    if not math.isfinite(kl):
        reasons.append("updated_latent_kl_nonfinite")
    elif kl / max(latent_dim, 1) < config.min_kl_per_dimension:
        reasons.append("latent_kl_below_minimum")
    length_pool = np.asarray(
        [len(sequence) for sequence in [*generated, *replay]],
        dtype=np.int32,
    )
    generation = _generation_metrics(
        decoder,
        latent_dim=latent_dim,
        lengths=length_pool,
        sample_count=config.diagnostic_samples,
        temperature=config.temperature,
        seed=config.seed,
        reference_sequences=generated,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_encoder = output_dir / "encoder.keras"
    output_decoder = output_dir / "decoder.keras"
    encoder.save(output_encoder)
    decoder.save(output_decoder)
    metrics: dict[str, object] = {
        "accepted": not reasons,
        "training_examples": total,
        "validation_examples": len(validation_sequences),
        "unique_generated_candidates": len(generated),
        "generated_training_fraction": generated_count / total,
        "short_peptide_replay_training_fraction": replay_count / total,
        "epochs_completed": len(history),
        "updated_reconstruction_loss": reconstruction,
        "updated_kl_loss": kl,
        "updated_generation": generation,
        "training_history": history,
    }
    metadata = {
        "config": asdict(config),
        "tchebycheff": asdict(guidance),
        "source_encoder": str(encoder_path.resolve()),
        "source_decoder": str(decoder_path.resolve()),
        "loss": (
            "reconstruction + beta * KL + property_loss_weight * "
            "smooth_Tchebycheff(robust_saturated_MIC, robust_saturated_HC50)"
        ),
        "property_loss_scope": "selected generated candidates only",
        "short_peptide_replay_scope": "reconstruction and KL only",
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
