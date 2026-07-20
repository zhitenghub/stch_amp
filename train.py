from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config_io import load_config, resolve_path
from .reproducibility import set_global_determinism
from .sequence.fasta_utils import (
    encode_sequences,
    filter_by_length,
    read_sequence_csv,
)


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain the proposal VAE on UniRef sequences.")
    parser.add_argument(
        "--config",
        default=str(PROJECT_DIR / "configs" / "pretrain_uniref.json"),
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

    from .vae.seq_vae import build_sequence_vae

    set_global_determinism(seed, tf)

    pretrain_path = resolve_path(base_dir, data_config["pretrain_csv"])
    max_length = int(model_config["max_length"])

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

    sequences = filter_by_length(sequences, min_length=1, max_length=max_length)
    if not sequences:
        raise RuntimeError("No training sequences were loaded.")

    rng = np.random.default_rng(seed)
    rng.shuffle(sequences)
    tokens = encode_sequences(sequences, max_length=max_length)

    val_fraction = float(train_config.get("validation_fraction", 0.1))
    val_count = max(1, int(len(tokens) * val_fraction))
    val_tokens = tokens[:val_count]
    train_tokens = tokens[val_count:]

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

    output_dir = resolve_path(base_dir, train_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    early_stopping_patience = int(train_config["early_stopping_patience"])
    early_stopping_min_delta = float(train_config["early_stopping_min_delta"])
    if early_stopping_patience < 0:
        raise ValueError("training.early_stopping_patience must be non-negative.")
    if early_stopping_min_delta < 0.0:
        raise ValueError("training.early_stopping_min_delta must be non-negative.")
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=early_stopping_patience,
            min_delta=early_stopping_min_delta,
            restore_best_weights=True,
        ),
        keras.callbacks.CSVLogger(str(output_dir / "vae_training_log.csv")),
    ]

    history = vae.fit(
        train_tokens,
        validation_data=val_tokens,
        epochs=int(train_config["epochs"]),
        batch_size=int(train_config["batch_size"]),
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    encoder.save(output_dir / "encoder.keras")
    decoder.save(output_dir / "decoder.keras")

    metadata = {
        "pretrain_csv": str(pretrain_path),
        "sequence_column": sequence_column,
        "strict_standard_amino_acids": strict_standard,
        "max_sequences": max_sequences,
        "num_sequences": len(sequences),
        "max_length": max_length,
        "latent_dim": int(model_config["latent_dim"]),
        "model_type": "small_transformer_vae",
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
        "epochs_completed": int(len(history.history["loss"])),
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_delta": early_stopping_min_delta,
        "final_loss": float(history.history["loss"][-1]),
        "final_val_loss": float(history.history["val_loss"][-1]),
    }
    with (output_dir / "vae_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Saved encoder to {output_dir / 'encoder.keras'}")
    print(f"Saved decoder to {output_dir / 'decoder.keras'}")


if __name__ == "__main__":
    main()
