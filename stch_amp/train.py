from __future__ import annotations

import argparse
from collections import Counter
from hashlib import blake2b
import json
import math
from pathlib import Path

from .config_io import load_config, resolve_path
from .reproducibility import configure_visible_gpus, set_global_determinism, training_strategy
from .sequence.fasta_utils import (
    encode_sequences,
    filter_by_length,
    read_sequence_csv,
)


PROJECT_DIR = Path(__file__).resolve().parent


def pretraining_stopping_callbacks(
    *, minimum_epochs: int, epochs: int, patience: int, min_delta: float,
) -> list[object]:
    """Delay stagnation monitoring but restore the best weights from all epochs."""
    from tensorflow import keras

    if epochs < 1 or not 0 <= minimum_epochs <= epochs:
        raise ValueError("training.minimum_epochs must be between zero and epochs.")
    if patience < 0 or not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("Early-stopping patience and finite min_delta must be non-negative.")

    class RestoreGlobalBest(keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            self.best_loss = math.inf
            self.best_weights = None

        def on_epoch_end(self, epoch, logs=None):
            loss = float((logs or {}).get("val_loss", math.inf))
            if math.isfinite(loss) and loss < self.best_loss:
                self.best_loss = loss
                self.best_weights = self.model.get_weights()

        def on_train_end(self, logs=None):
            if self.best_weights is not None:
                self.model.set_weights(self.best_weights)

    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=patience,
            min_delta=min_delta, start_from_epoch=minimum_epochs,
            restore_best_weights=False,
        ),
        RestoreGlobalBest(),
    ]


def exact_sequence_group_split(
    sequences: list[str],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Assign exact duplicates together using a stable sequence hash."""

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("training.validation_fraction must be in (0, 1).")
    if not sequences or not any(sequence != sequences[0] for sequence in sequences[1:]):
        raise ValueError("At least two distinct sequences are required for validation.")

    denominator = float(2**64)

    def score(sequence: str) -> float:
        payload = f"{seed}\0{sequence}".encode("utf-8")
        digest = blake2b(payload, digest_size=8).digest()
        return int.from_bytes(digest, "big") / denominator

    training: list[str] = []
    validation: list[str] = []
    for sequence in sequences:
        destination = validation if score(sequence) < validation_fraction else training
        destination.append(sequence)
    if not validation:
        selected = min(sequences, key=score)
        validation = [sequence for sequence in sequences if sequence == selected]
        training = [sequence for sequence in sequences if sequence != selected]
    elif not training:
        selected = max(sequences, key=score)
        training = [sequence for sequence in sequences if sequence == selected]
        validation = [sequence for sequence in sequences if sequence != selected]
    return training, validation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pretrain the short-peptide proposal VAE."
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_DIR / "configs" / "pretrain_vae.json"),
        help="Path to config JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, base_dir = load_config(args.config)
    data_config = config["data"]
    model_config = config["model"]
    train_config = config["training"]

    seed = int(train_config.get("seed", 7))

    try:
        import tensorflow as tf
        from tensorflow import keras
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "TensorFlow is required to train the VAE. Use a Python environment with "
            "tensorflow installed, then rerun train.py."
        ) from exc

    from .vae.decoder_utils import DECODER_LENGTH_MODE
    from .vae.seq_vae import build_sequence_vae

    configure_visible_gpus(tf)
    strategy = training_strategy(tf)
    set_global_determinism(seed, tf)

    pretrain_path = resolve_path(base_dir, data_config["pretrain_csv"])
    max_length = int(model_config["max_length"])
    minimum_training_length = int(data_config.get("minimum_length", 1))
    maximum_training_length = int(data_config.get("maximum_length", 20))
    if (
        minimum_training_length < 1
        or maximum_training_length < minimum_training_length
        or maximum_training_length > max_length
    ):
        raise ValueError(
            "The configured VAE training length range must be positive and fit "
            "within model.max_length."
        )

    sequence_column = str(data_config.get("sequence_column", "sequence"))
    strict_standard = bool(data_config.get("strict_standard_amino_acids", True))
    max_sequences = data_config.get("max_sequences")
    max_sequences = None if max_sequences in (None, 0) else int(max_sequences)
    sequences = read_sequence_csv(
        pretrain_path,
        column=sequence_column,
        strict_standard=strict_standard,
        max_sequences=max_sequences,
    )

    sequences = filter_by_length(
        sequences,
        min_length=minimum_training_length,
        max_length=maximum_training_length,
    )
    sequences = list(dict.fromkeys(sequences))
    if not sequences:
        raise RuntimeError("No training sequences were loaded.")
    training_length_distribution = Counter(len(sequence) for sequence in sequences)

    val_fraction = float(train_config.get("validation_fraction", 0.1))
    train_sequences, validation_sequences = exact_sequence_group_split(
        sequences,
        validation_fraction=val_fraction,
        seed=seed,
    )
    train_tokens = encode_sequences(train_sequences, max_length=max_length)
    val_tokens = encode_sequences(validation_sequences, max_length=max_length)
    batch_size = int(train_config["batch_size"])
    replicas = strategy.num_replicas_in_sync
    if batch_size % replicas:
        raise ValueError("training.batch_size must be divisible by the GPU replica count.")
    if min(len(train_tokens), len(val_tokens)) < replicas:
        raise ValueError("Training and validation must each contain at least one sequence per GPU.")
    # Keras 3.15 symbolically builds from the first distributed validation batch.
    # Equal first-shard shapes are required; later partial batches remain intact.
    validation_batch_size = min(batch_size, (len(val_tokens) // replicas) * replicas)
    validation_data = tf.data.Dataset.from_tensor_slices(val_tokens).batch(validation_batch_size)

    with strategy.scope():
        vae, encoder, decoder = build_sequence_vae(
            max_length=max_length,
            latent_dim=int(model_config["latent_dim"]),
            model_dim=int(model_config["model_dim"]),
            num_heads=int(model_config["num_heads"]),
            feed_forward_dim=int(model_config["feed_forward_dim"]),
            num_encoder_blocks=int(model_config["num_encoder_blocks"]),
            num_decoder_blocks=int(model_config["num_decoder_blocks"]),
            beta=float(model_config["beta"]),
            dropout=float(model_config.get("dropout", 0.1)),
        )
        vae.compile(optimizer=keras.optimizers.Adam(float(train_config["learning_rate"])))
        vae(tf.zeros((1, max_length), dtype=tf.int32))
        vae.optimizer.build(vae.trainable_weights)

    output_dir = resolve_path(base_dir, train_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    early_stopping_patience = int(train_config["early_stopping_patience"])
    early_stopping_min_delta = float(train_config["early_stopping_min_delta"])
    minimum_epochs = int(train_config.get("minimum_epochs", 0))
    callbacks = [
        *pretraining_stopping_callbacks(
            minimum_epochs=minimum_epochs,
            epochs=int(train_config["epochs"]),
            patience=early_stopping_patience,
            min_delta=early_stopping_min_delta,
        ),
        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.CSVLogger(str(output_dir / "vae_training_log.csv")),
    ]

    history = vae.fit(
        train_tokens,
        validation_data=validation_data,
        epochs=int(train_config["epochs"]),
        batch_size=batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    recorded_losses = {
        name: [float(value) for value in history.history.get(name, [])]
        for name in ("loss", "val_loss", "reconstruction_loss", "kl_loss")
    }
    if not recorded_losses["loss"] or not recorded_losses["val_loss"]:
        raise RuntimeError("VAE training did not produce loss and validation loss values.")
    if any(
        not math.isfinite(value)
        for values in recorded_losses.values()
        for value in values
    ):
        raise RuntimeError("VAE training produced a non-finite loss; models were not saved.")
    restored_validation_metrics = {
        str(name): float(value)
        for name, value in vae.evaluate(
            validation_data,
            verbose=0,
            return_dict=True,
        ).items()
    }
    if any(
        not math.isfinite(value) for value in restored_validation_metrics.values()
    ):
        raise RuntimeError(
            "The restored VAE checkpoint produced a non-finite validation metric; "
            "models were not saved."
        )

    encoder.save(output_dir / "encoder.keras")
    decoder.save(output_dir / "decoder.keras")

    metadata = {
        "training_replicas": strategy.num_replicas_in_sync,
        "pretrain_csv": str(pretrain_path),
        "sequence_column": sequence_column,
        "strict_standard_amino_acids": strict_standard,
        "max_sequences": max_sequences,
        "num_sequences": len(sequences),
        "training_sequence_min_length_limit": minimum_training_length,
        "training_sequence_max_length_limit": maximum_training_length,
        "training_sequence_min_length": min(training_length_distribution),
        "training_sequence_max_length": max(training_length_distribution),
        "training_sequence_length_distribution": {
            str(length): training_length_distribution[length]
            for length in sorted(training_length_distribution)
        },
        "training_sequences": len(train_sequences),
        "validation_sequences": len(validation_sequences),
        "validation_split": "stable exact-sequence hash; duplicates remain together",
        "validation_sequence_overlap": 0,
        "validation_decoder_latent": "z_mean",
        "max_length": max_length,
        "latent_dim": int(model_config["latent_dim"]),
        "model_type": "small_transformer_vae",
        "decoder_length_mode": DECODER_LENGTH_MODE,
        "model_dim": int(model_config["model_dim"]),
        "num_heads": int(model_config["num_heads"]),
        "feed_forward_dim": int(model_config["feed_forward_dim"]),
        "num_encoder_blocks": int(model_config["num_encoder_blocks"]),
        "num_decoder_blocks": int(model_config["num_decoder_blocks"]),
        "beta": float(model_config["beta"]),
        "encoder_parameters": int(encoder.count_params()),
        "decoder_parameters": int(decoder.count_params()),
        "seed": seed,
        "tensorflow_deterministic_ops": True,
        "epochs_requested": int(train_config["epochs"]),
        "minimum_epochs": minimum_epochs,
        "best_checkpoint_scope": "all_epochs_including_warmup; minimum_val_loss",
        "epochs_completed": int(len(history.history["loss"])),
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_delta": early_stopping_min_delta,
        "last_logged_loss": recorded_losses["loss"][-1],
        "last_logged_validation_loss": recorded_losses["val_loss"][-1],
        "best_logged_validation_loss": min(recorded_losses["val_loss"]),
        "saved_model_validation_loss": restored_validation_metrics["loss"],
        "restored_validation_metrics": restored_validation_metrics,
    }
    with (output_dir / "vae_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)

    print(f"Saved encoder to {output_dir / 'encoder.keras'}")
    print(f"Saved decoder to {output_dir / 'decoder.keras'}")


if __name__ == "__main__":
    main()
