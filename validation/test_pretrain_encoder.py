from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from amp_iterative_gen.predictors.pretrain_encoder import (
    build_masked_amino_acid_model,
    build_property_encoder,
    load_short_sequences,
    mask_token_batch,
    train_from_config,
)
from amp_iterative_gen.sequence.fasta_utils import encode_sequences


def test_masking_selects_only_valid_residues_and_is_repeatable():
    tokens = encode_sequences(
        ["ACDEFGHIKLM", "NPQRSTVWYACD"],
        max_length=19,
    )

    first = mask_token_batch(
        tokens,
        mask_fraction=0.15,
        rng=np.random.default_rng(17),
    )
    repeated = mask_token_batch(
        tokens,
        mask_fraction=0.15,
        rng=np.random.default_rng(17),
    )

    for first_value, repeated_value in zip(first, repeated):
        np.testing.assert_array_equal(first_value, repeated_value)
    probabilities, lengths, targets, selected = first
    assert selected.sum(axis=1).min() >= 1
    assert not selected[targets == 0].any()
    assert np.all(probabilities[selected] == 0.0)
    assert np.all(probabilities[targets == 0] == 0.0)
    assert lengths.tolist() == [11, 12]


def test_encoder_accepts_soft_inputs_and_reloads(tmp_path):
    tf = pytest.importorskip("tensorflow")
    encoder = build_property_encoder(
        max_length=19,
        model_dim=8,
        num_heads=2,
        feed_forward_dim=12,
        transformer_blocks=1,
        dropout=0.0,
    )
    mlm = build_masked_amino_acid_model(encoder)
    probabilities = tf.one_hot(
        encode_sequences(["ACDEFGHIKLM"], max_length=19),
        21,
    )
    lengths = tf.constant([11], dtype=tf.int32)

    outputs = encoder([probabilities, lengths], training=False)
    logits = mlm([probabilities, lengths], training=False)

    assert outputs["sequence_states"].shape == (1, 19, 8)
    assert outputs["pooled"].shape == (1, 8)
    assert logits.shape == (1, 19, 21)

    path = tmp_path / "encoder.keras"
    encoder.save(path)
    reloaded = tf.keras.models.load_model(path, compile=False)
    reloaded_outputs = reloaded([probabilities, lengths], training=False)
    np.testing.assert_allclose(
        outputs["pooled"].numpy(),
        reloaded_outputs["pooled"].numpy(),
        rtol=1e-6,
        atol=1e-6,
    )


def test_loader_rejects_sequences_outside_short_peptide_range(tmp_path):
    path = tmp_path / "invalid.csv"
    pd.DataFrame({"sequence": ["ACDEFGHIKL"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="expected 11-19 aa"):
        load_short_sequences(path)


def test_tiny_pretraining_run_saves_reusable_encoder_and_metadata(tmp_path):
    pytest.importorskip("tensorflow")
    sequences = [
        "ACDEFGHIKLM",
        "CDEFGHIKLMNP",
        "DEFGHIKLMNPQR",
        "EFGHIKLMNPQRST",
        "FGHIKLMNPQRSTVW",
        "GHIKLMNPQRSTVWYA",
        "HIKLMNPQRSTVWYACD",
        "IKLMNPQRSTVWYACDEF",
        "KLMNPQRSTVW",
        "LMNPQRSTVWYA",
        "MNPQRSTVWYACD",
        "NPQRSTVWYACDEF",
    ]
    input_path = tmp_path / "ampsphere_short.csv"
    pd.DataFrame({"sequence": sequences}).to_csv(input_path, index=False)
    output_dir = tmp_path / "output"
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "data": {
                    "pretrain_csv": str(input_path),
                    "sequence_column": "sequence",
                    "minimum_length": 11,
                    "maximum_length": 19,
                    "max_sequences": None,
                },
                "model": {
                    "max_length": 19,
                    "model_dim": 8,
                    "num_heads": 2,
                    "feed_forward_dim": 12,
                    "transformer_blocks": 1,
                    "dropout": 0.0,
                },
                "training": {
                    "epochs": 2,
                    "batch_size": 4,
                    "learning_rate": 0.001,
                    "mask_fraction": 0.15,
                    "validation_fraction": 0.25,
                    "early_stopping_patience": 1,
                    "early_stopping_min_delta": 0.0,
                    "gradient_clip_norm": 1.0,
                    "seed": 23,
                    "verbose": 0,
                    "overwrite": False,
                    "output_dir": str(output_dir),
                },
            }
        ),
        encoding="utf-8",
    )

    metadata = train_from_config(config_path)

    assert (output_dir / "property_encoder.keras").is_file()
    assert (output_dir / "property_encoder.weights.h5").is_file()
    assert (output_dir / "masked_amino_acid_model.keras").is_file()
    assert (output_dir / "pretraining_log.csv").is_file()
    assert (output_dir / "property_encoder_metadata.json").is_file()
    assert metadata["training_validation_sequence_overlap"] == 0
    assert metadata["mask_fraction"] == pytest.approx(0.15)
    assert metadata["sequence_data"]["minimum_length"] == 11
    assert metadata["sequence_data"]["unique_sequences"] == len(sequences)
    assert "sequences" not in metadata["sequence_data"]
    assert sum(metadata["sequence_data"]["length_distribution"].values()) == len(
        sequences
    )
    assert isinstance(metadata["best_epoch"], int)
    assert metadata["restored_validation"]["masked_tokens"] >= 1
