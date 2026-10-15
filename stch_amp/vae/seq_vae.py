from __future__ import annotations

import math
from typing import Any

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from ..sequence.fasta_utils import PAD_TOKEN, VOCAB_SIZE


@keras.utils.register_keras_serializable(package="amp_iterative_gen")
class Sampling(layers.Layer):
    """Reparameterized Gaussian sampling used by the VAE encoder."""

    def __init__(self, seed: int = 0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.seed = int(seed)

    def call(self, inputs: tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean), seed=self.seed)
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "seed": self.seed}


@keras.utils.register_keras_serializable(package="amp_iterative_gen")
class TokenAndPositionEmbedding(layers.Layer):
    """Add learned amino-acid and positional embeddings."""

    def __init__(
        self,
        max_length: int,
        model_dim: int,
        vocab_size: int = VOCAB_SIZE,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.max_length = int(max_length)
        self.model_dim = int(model_dim)
        self.vocab_size = int(vocab_size)
        self.supports_masking = True
        self.token_embedding = layers.Embedding(
            self.vocab_size,
            self.model_dim,
            name="token_embedding",
        )
        self.position_embedding = layers.Embedding(
            self.max_length,
            self.model_dim,
            name="position_embedding",
        )

    def build(self, input_shape: tf.TensorShape) -> None:
        self.token_embedding.build(input_shape)
        self.position_embedding.build((input_shape[1],))
        super().build(input_shape)

    def call(self, tokens: tf.Tensor) -> tf.Tensor:
        positions = tf.range(tf.shape(tokens)[1])
        return self.token_embedding(tokens) + self.position_embedding(positions)

    def compute_mask(
        self,
        inputs: tf.Tensor,
        mask: tf.Tensor | None = None,
    ) -> tf.Tensor:
        del mask
        return keras.ops.not_equal(inputs, PAD_TOKEN)

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "max_length": self.max_length,
            "model_dim": self.model_dim,
            "vocab_size": self.vocab_size,
        }


@keras.utils.register_keras_serializable(package="amp_iterative_gen")
class PositionEmbedding(layers.Layer):
    """Add learned positions to dense decoder states."""

    def __init__(self, max_length: int, model_dim: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.max_length = int(max_length)
        self.model_dim = int(model_dim)
        self.position_embedding = layers.Embedding(
            self.max_length,
            self.model_dim,
            name="position_embedding",
        )

    def build(self, input_shape: tf.TensorShape) -> None:
        self.position_embedding.build((input_shape[1],))
        super().build(input_shape)

    def call(self, states: tf.Tensor) -> tf.Tensor:
        positions = tf.range(tf.shape(states)[1])
        return states + self.position_embedding(positions)

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "max_length": self.max_length,
            "model_dim": self.model_dim,
        }


@keras.utils.register_keras_serializable(package="amp_iterative_gen")
class TransformerBlock(layers.Layer):
    """Small pre-normalized Transformer block for peptide sequences."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        feed_forward_dim: int,
        dropout: float,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads.")
        self.model_dim = int(model_dim)
        self.num_heads = int(num_heads)
        self.feed_forward_dim = int(feed_forward_dim)
        self.dropout_rate = float(dropout)
        self.attention_norm = layers.LayerNormalization(epsilon=1e-6)
        self.attention = layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.model_dim // self.num_heads,
            dropout=self.dropout_rate,
        )
        self.attention_dropout = layers.Dropout(self.dropout_rate)
        self.feed_forward_norm = layers.LayerNormalization(epsilon=1e-6)
        self.feed_forward = keras.Sequential(
            [
                layers.Dense(self.feed_forward_dim, activation="gelu"),
                layers.Dropout(self.dropout_rate),
                layers.Dense(self.model_dim),
            ],
            name="feed_forward",
        )
        self.output_dropout = layers.Dropout(self.dropout_rate)
        self.supports_masking = True

    def build(self, input_shape: tf.TensorShape) -> None:
        self.attention_norm.build(input_shape)
        self.attention.build(input_shape, input_shape)
        self.attention_dropout.build(input_shape)
        self.feed_forward_norm.build(input_shape)
        self.feed_forward.build(input_shape)
        self.output_dropout.build(input_shape)
        super().build(input_shape)

    def call(
        self,
        inputs: tf.Tensor,
        training: bool | None = None,
        mask: tf.Tensor | None = None,
    ) -> tf.Tensor:
        normalized = self.attention_norm(inputs)
        attention_mask = None
        if mask is not None:
            attention_mask = tf.logical_and(mask[:, :, None], mask[:, None, :])
        attended = self.attention(
            normalized,
            normalized,
            attention_mask=attention_mask,
            training=training,
        )
        states = inputs + self.attention_dropout(attended, training=training)
        forwarded = self.feed_forward(
            self.feed_forward_norm(states),
            training=training,
        )
        outputs = states + self.output_dropout(forwarded, training=training)
        if mask is not None:
            outputs *= tf.cast(mask[:, :, None], outputs.dtype)
        return outputs

    def compute_mask(
        self,
        inputs: tf.Tensor,
        mask: tf.Tensor | None = None,
    ) -> tf.Tensor | None:
        del inputs
        return mask

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "model_dim": self.model_dim,
            "num_heads": self.num_heads,
            "feed_forward_dim": self.feed_forward_dim,
            "dropout": self.dropout_rate,
        }


@keras.utils.register_keras_serializable(package="amp_iterative_gen")
class MaskedMeanPooling(layers.Layer):
    """Mean-pool non-padding Transformer states."""

    def call(
        self,
        inputs: tf.Tensor,
        mask: tf.Tensor | None = None,
    ) -> tf.Tensor:
        if mask is None:
            return tf.reduce_mean(inputs, axis=1)
        weights = tf.cast(mask[:, :, None], inputs.dtype)
        return tf.reduce_sum(inputs * weights, axis=1) / tf.maximum(
            tf.reduce_sum(weights, axis=1),
            tf.constant(1.0, dtype=inputs.dtype),
        )

    def compute_mask(
        self,
        inputs: tf.Tensor,
        mask: tf.Tensor | None = None,
    ) -> None:
        del inputs, mask
        return None


class SequenceVAE(keras.Model):
    """Transformer-VAE trained with reconstruction and KL losses."""

    def __init__(
        self,
        encoder: keras.Model,
        decoder: keras.Model,
        beta: float = 0.02,
        residue_weight: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.beta = float(beta)
        self.residue_weight = float(residue_weight)
        if not math.isfinite(self.beta) or self.beta < 0.:
            raise ValueError("beta must be finite and non-negative.")
        if not math.isfinite(self.residue_weight) or not 0. < self.residue_weight < 1.:
            raise ValueError("residue_weight must lie strictly between zero and one.")
        self.total_loss_tracker = keras.metrics.Mean(name="loss")
        self.reconstruction_loss_tracker = keras.metrics.Mean(
            name="reconstruction_loss"
        )
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")
        self.content_trackers = {
            name: keras.metrics.Mean(name=name)
            for name in ("residue_loss", "terminal_loss", "residue_accuracy", "terminal_accuracy")
        }

    def call(self, tokens: tf.Tensor | dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        """Build and evaluate reconstruction logits, including under distribution."""

        conditions = tokens.get("conditions") if isinstance(tokens, dict) else None
        tokens = tokens["tokens"] if isinstance(tokens, dict) else tokens
        z_mean, _, z = self.encoder(tokens, training=training)
        latent = z if training else z_mean
        inputs = [latent, conditions] if len(self.decoder.inputs) == 2 else latent
        if len(self.decoder.inputs) == 2 and conditions is None:
            raise ValueError("Conditional VAE requires explicit conditions.")
        return self.decoder(inputs, training=training)

    @property
    def metrics(self) -> list[keras.metrics.Metric]:
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
            *self.content_trackers.values(),
        ]

    def _compute_losses(
        self,
        data: tf.Tensor,
        *,
        training: bool,
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        conditions = data.get("conditions") if isinstance(data, dict) else None
        data = data["tokens"] if isinstance(data, dict) else data
        z_mean, z_log_var, z = self.encoder(data, training=training)
        decoder_latent = z if training else z_mean
        inputs = [decoder_latent, conditions] if len(self.decoder.inputs) == 2 else decoder_latent
        if len(self.decoder.inputs) == 2 and conditions is None:
            raise ValueError("Conditional VAE requires explicit conditions.")
        logits = self.decoder(inputs, training=training)
        residue_loss, terminal_loss, terminal_present, residue_accuracy, terminal_accuracy = reconstruction_terms(data, logits)
        per_sequence_reconstruction = tf.where(
            terminal_present,
            self.residue_weight * residue_loss + (1. - self.residue_weight) * terminal_loss,
            residue_loss,
        )
        # A final distributed batch can leave a replica empty. Its contribution
        # must be zero: NaN * zero would poison the weighted metric accumulator.
        reconstruction_loss = tf.math.divide_no_nan(
            tf.reduce_sum(per_sequence_reconstruction),
            tf.cast(tf.shape(data)[0], per_sequence_reconstruction.dtype),
        )
        self.content_trackers["residue_loss"].update_state(residue_loss)
        self.content_trackers["terminal_loss"].update_state(terminal_loss, sample_weight=tf.cast(terminal_present, tf.float32))
        self.content_trackers["residue_accuracy"].update_state(residue_accuracy)
        self.content_trackers["terminal_accuracy"].update_state(terminal_accuracy, sample_weight=tf.cast(terminal_present, tf.float32))
        kl_loss = kl_divergence(z_mean, z_log_var)
        total_loss = reconstruction_loss + self.beta * kl_loss
        return total_loss, reconstruction_loss, kl_loss

    def train_step(self, data: tf.Tensor) -> dict[str, tf.Tensor]:
        if isinstance(data, tuple):
            data = data[0]
        with tf.GradientTape() as tape:
            total_loss, reconstruction_loss, kl_loss = self._compute_losses(
                data,
                training=True,
            )
            tokens = data["tokens"] if isinstance(data, dict) else data
            local_count = tf.cast(tf.shape(tokens)[0], tf.float32)
            replica = tf.distribute.get_replica_context()
            global_count = (
                replica.all_reduce("sum", local_count)
                if replica is not None else local_count
            )
            gradient_loss = total_loss * tf.math.divide_no_nan(
                local_count, global_count,
            )
        gradients = tape.gradient(gradient_loss, self.trainable_weights)
        self.optimizer.apply_gradients(
            (gradient, weight)
            for gradient, weight in zip(gradients, self.trainable_weights)
            if gradient is not None
        )
        self.total_loss_tracker.update_state(total_loss, sample_weight=local_count)
        self.reconstruction_loss_tracker.update_state(
            reconstruction_loss, sample_weight=local_count,
        )
        self.kl_loss_tracker.update_state(kl_loss, sample_weight=local_count)
        return {metric.name: metric.result() for metric in self.metrics}

    def test_step(self, data: tf.Tensor) -> dict[str, tf.Tensor]:
        if isinstance(data, tuple):
            data = data[0]
        total_loss, reconstruction_loss, kl_loss = self._compute_losses(
            data,
            training=False,
        )
        tokens = data["tokens"] if isinstance(data, dict) else data
        count = tf.cast(tf.shape(tokens)[0], tf.float32)
        self.total_loss_tracker.update_state(total_loss, sample_weight=count)
        self.reconstruction_loss_tracker.update_state(
            reconstruction_loss, sample_weight=count,
        )
        self.kl_loss_tracker.update_state(kl_loss, sample_weight=count)
        return {metric.name: metric.result() for metric in self.metrics}


def reconstruction_terms(tokens: tf.Tensor, logits: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
    """Return separate per-sequence residue/terminal CE and token accuracies."""
    residue_mask = tf.cast(tf.not_equal(tokens, PAD_TOKEN), tf.float32)
    terminal_mask = 1. - residue_mask
    per_token = keras.losses.sparse_categorical_crossentropy(tokens, logits, from_logits=True)
    residue_count = tf.reduce_sum(residue_mask, axis=1)
    terminal_count = tf.reduce_sum(terminal_mask, axis=1)
    correct = tf.cast(tf.equal(tf.argmax(logits, axis=-1, output_type=tf.int32), tf.cast(tokens, tf.int32)), tf.float32)
    return (
        tf.math.divide_no_nan(tf.reduce_sum(per_token * residue_mask, axis=1), residue_count),
        tf.math.divide_no_nan(tf.reduce_sum(per_token * terminal_mask, axis=1), terminal_count),
        terminal_count > 0.,
        tf.math.divide_no_nan(tf.reduce_sum(correct * residue_mask, axis=1), residue_count),
        tf.math.divide_no_nan(tf.reduce_sum(correct * terminal_mask, axis=1), terminal_count),
    )


def masked_sparse_ce(tokens: tf.Tensor, logits: tf.Tensor, *, residue_weight: float = 0.5) -> tf.Tensor:
    """Balanced residue and terminal-region reconstruction loss.

    Padding positions teach the non-autoregressive Decoder where a peptide
    ends.  Residue and padding losses receive equal per-sequence weight so
    short peptides do not make the terminal class dominate training.
    """

    if not math.isfinite(residue_weight) or not 0. < residue_weight < 1.:
        raise ValueError("residue_weight must lie strictly between zero and one.")
    residue_loss, terminal_loss, terminal_present, _, _ = reconstruction_terms(tokens, logits)
    per_sequence = tf.where(
        terminal_present,
        residue_weight * residue_loss + (1. - residue_weight) * terminal_loss,
        residue_loss,
    )
    return tf.math.divide_no_nan(
        tf.reduce_sum(per_sequence), tf.cast(tf.shape(tokens)[0], tf.float32),
    )


def kl_divergence(z_mean: tf.Tensor, z_log_var: tf.Tensor) -> tf.Tensor:
    """Mean KL divergence between q(z|x) and the N(0, I) prior."""

    per_sequence = -0.5 * tf.reduce_sum(
        1.0 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1,
    )
    return tf.math.divide_no_nan(
        tf.reduce_sum(per_sequence), tf.cast(tf.shape(z_mean)[0], tf.float32),
    )


def build_sequence_vae(
    max_length: int,
    latent_dim: int = 64,
    model_dim: int = 64,
    num_heads: int = 4,
    feed_forward_dim: int = 128,
    num_encoder_blocks: int = 2,
    num_decoder_blocks: int = 2,
    beta: float = 0.02,
    dropout: float = 0.1,
    residue_weight: float = 0.5,
    condition_dim: int = 0,
) -> tuple[SequenceVAE, keras.Model, keras.Model]:
    """Build a compact Transformer encoder and non-autoregressive decoder."""

    if max_length < 1 or latent_dim < 1 or model_dim < 1:
        raise ValueError("max_length, latent_dim, and model_dim must be positive.")
    if num_encoder_blocks < 1 or num_decoder_blocks < 1:
        raise ValueError("At least one encoder and decoder block is required.")

    encoder_inputs = keras.Input(
        shape=(max_length,),
        dtype="int32",
        name="tokens",
    )
    states = TokenAndPositionEmbedding(
        max_length,
        model_dim,
        name="encoder_embedding",
    )(encoder_inputs)
    states = layers.Dropout(dropout, name="encoder_embedding_dropout")(states)
    for index in range(num_encoder_blocks):
        states = TransformerBlock(
            model_dim,
            num_heads,
            feed_forward_dim,
            dropout,
            name=f"encoder_transformer_{index + 1}",
        )(states)
    pooled = MaskedMeanPooling(name="encoder_pooling")(states)
    pooled = layers.LayerNormalization(
        epsilon=1e-6,
        name="encoder_output_norm",
    )(pooled)
    z_mean = layers.Dense(latent_dim, name="z_mean")(pooled)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(pooled)
    z = Sampling(name="z")((z_mean, z_log_var))
    encoder = keras.Model(
        encoder_inputs,
        [z_mean, z_log_var, z],
        name="transformer_encoder",
    )

    if condition_dim not in (0, 6):
        raise ValueError("condition_dim must be 0 or 6 (SA/EC/PA flags and masks).")
    latent_inputs = keras.Input(shape=(latent_dim,), name="z_sampling")
    decoder_inputs = latent_inputs
    conditioned_latent = latent_inputs
    if condition_dim:
        condition_inputs = keras.Input(shape=(condition_dim,), name="activity_conditions")
        shift = layers.Dense(latent_dim, use_bias=False, kernel_initializer="zeros",
                             name="condition_shift")(condition_inputs)
        conditioned_latent = layers.Add(name="conditioned_latent")([latent_inputs, shift])
        decoder_inputs = [latent_inputs, condition_inputs]
    states = layers.Dense(
        max_length * model_dim,
        activation="gelu",
        name="decoder_seed",
    )(conditioned_latent)
    states = layers.Reshape((max_length, model_dim), name="decoder_reshape")(
        states
    )
    states = PositionEmbedding(
        max_length,
        model_dim,
        name="decoder_position_embedding",
    )(states)
    states = layers.Dropout(dropout, name="decoder_embedding_dropout")(states)
    for index in range(num_decoder_blocks):
        states = TransformerBlock(
            model_dim,
            num_heads,
            feed_forward_dim,
            dropout,
            name=f"decoder_transformer_{index + 1}",
        )(states)
    states = layers.LayerNormalization(
        epsilon=1e-6,
        name="decoder_output_norm",
    )(states)
    decoder_outputs = layers.Dense(VOCAB_SIZE, name="token_logits")(states)
    decoder = keras.Model(decoder_inputs, decoder_outputs, name="transformer_decoder")

    vae = SequenceVAE(encoder, decoder, beta=beta, residue_weight=residue_weight, name="transformer_sequence_vae")
    return vae, encoder, decoder


def inherit_decoder_weights(target: keras.Model, source: keras.Model) -> None:
    """Copy existing decoder layers; only a new zero-initialized shift may be absent."""
    source_layers = {layer.name: layer for layer in source.layers}
    for layer in target.layers:
        if not layer.weights:
            continue
        original = source_layers.get(layer.name)
        if original is None:
            if layer.name != "condition_shift":
                raise ValueError(f"Missing pretrained decoder layer: {layer.name}")
            continue
        layer.set_weights(original.get_weights())


def load_encoder(path: str) -> keras.Model:
    """Load an encoder checkpoint containing the registered custom layers."""

    return keras.models.load_model(path, compile=False)


def load_decoder(path: str) -> keras.Model:
    """Load a decoder checkpoint containing the registered custom layers."""

    return keras.models.load_model(path, compile=False)


__all__ = [
    "Sampling",
    "SequenceVAE",
    "build_sequence_vae",
    "kl_divergence",
    "load_decoder",
    "load_encoder",
    "masked_sparse_ce",
    "reconstruction_terms",
]
