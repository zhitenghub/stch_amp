from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from ..sequence.fasta_utils import PAD_TOKEN, VOCAB_SIZE
from .decoder_utils import sample_decoder


class Sampling(layers.Layer):
    def __init__(self, seed: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.seed = int(seed)

    def call(self, inputs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean), seed=self.seed)
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

    def get_config(self):
        return {**super().get_config(), "seed": self.seed}


class SequenceVAE(keras.Model):
    def __init__(self, encoder: keras.Model, decoder: keras.Model, beta: float = 0.02, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.beta = beta
        self.total_loss_tracker = keras.metrics.Mean(name="loss")
        self.reconstruction_loss_tracker = keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]

    def train_step(self, data):
        if isinstance(data, tuple):
            data = data[0]
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data, training=True)
            logits = self.decoder(z, training=True)
            reconstruction_loss = masked_sparse_ce(data, logits)
            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(1.0 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
            )
            total_loss = reconstruction_loss + self.beta * kl_loss
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {metric.name: metric.result() for metric in self.metrics}

    def test_step(self, data):
        if isinstance(data, tuple):
            data = data[0]
        z_mean, z_log_var, z = self.encoder(data, training=False)
        logits = self.decoder(z, training=False)
        reconstruction_loss = masked_sparse_ce(data, logits)
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1.0 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
        )
        total_loss = reconstruction_loss + self.beta * kl_loss
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {metric.name: metric.result() for metric in self.metrics}


def masked_sparse_ce(tokens, logits):
    mask = tf.cast(tf.not_equal(tokens, PAD_TOKEN), tf.float32)
    per_token = tf.keras.losses.sparse_categorical_crossentropy(tokens, logits, from_logits=True)
    return tf.reduce_sum(per_token * mask) / (tf.reduce_sum(mask) + 1e-6)


def build_sequence_vae(
    max_length: int,
    latent_dim: int = 64,
    embedding_dim: int = 32,
    encoder_units: int = 96,
    decoder_units: int = 128,
    beta: float = 0.02,
    dropout: float = 0.1,
) -> tuple[SequenceVAE, keras.Model, keras.Model]:
    encoder_inputs = keras.Input(shape=(max_length,), dtype="int32", name="tokens")
    x = layers.Embedding(VOCAB_SIZE, embedding_dim, mask_zero=True, name="aa_embedding")(encoder_inputs)
    x = layers.Bidirectional(layers.GRU(encoder_units, dropout=dropout), name="encoder_bigru")(x)
    x = layers.Dense(encoder_units, activation="gelu", name="encoder_dense")(x)
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = Sampling(name="z")([z_mean, z_log_var])
    encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

    latent_inputs = keras.Input(shape=(latent_dim,), name="z_sampling")
    y = layers.Dense(decoder_units, activation="gelu", name="decoder_seed")(latent_inputs)
    y = layers.RepeatVector(max_length, name="repeat_latent")(y)
    y = layers.GRU(decoder_units, return_sequences=True, dropout=dropout, name="decoder_gru")(y)
    y = layers.Dense(decoder_units, activation="gelu", name="decoder_dense")(y)
    decoder_outputs = layers.Dense(VOCAB_SIZE, name="token_logits")(y)
    decoder = keras.Model(latent_inputs, decoder_outputs, name="decoder")

    vae = SequenceVAE(encoder, decoder, beta=beta, name="sequence_vae")
    return vae, encoder, decoder
