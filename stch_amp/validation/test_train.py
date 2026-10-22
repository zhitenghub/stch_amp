from __future__ import annotations

import numpy as np
import pytest

from stch_amp.train import exact_sequence_group_split, pretraining_stopping_callbacks


def test_pretraining_split_keeps_exact_duplicates_together_and_is_repeatable():
    sequences = ["ACDE", "FGHI", "ACDE", "KLMN", "PQRS", "TVWY"]

    first = exact_sequence_group_split(
        sequences,
        validation_fraction=0.3,
        seed=17,
    )
    repeated = exact_sequence_group_split(
        sequences,
        validation_fraction=0.3,
        seed=17,
    )

    assert first == repeated
    training, validation = first
    assert set(training).isdisjoint(validation)
    assert training.count("ACDE") in (0, 2)
    assert validation.count("ACDE") in (0, 2)


def test_stopping_waits_for_warmup_and_restores_early_best():
    from tensorflow import keras

    model = keras.Sequential([keras.Input((1,)), keras.layers.Dense(1, use_bias=False)])
    model.stop_training = False
    callbacks = pretraining_stopping_callbacks(
        minimum_epochs=15, epochs=200, patience=8, min_delta=0.0005,
    )
    for callback in callbacks:
        callback.set_model(model)
        callback.on_train_begin()
    for epoch in range(24):
        model.set_weights([np.array([[epoch]], dtype=np.float32)])
        loss = 0.5 if epoch == 2 else 1.0
        for callback in callbacks:
            callback.on_epoch_end(epoch, {"val_loss": loss})
        assert bool(model.stop_training) == (epoch == 23)
    for callback in callbacks:
        callback.on_train_end()
    assert model.get_weights()[0].item() == 2


def test_stopping_restores_small_improvements_when_epoch_budget_ends():
    from tensorflow import keras

    model = keras.Sequential([keras.Input((1,)), keras.layers.Dense(1, use_bias=False)])
    model.stop_training = False
    callbacks = pretraining_stopping_callbacks(
        minimum_epochs=2, epochs=4, patience=8, min_delta=0.0005,
    )
    for callback in callbacks:
        callback.set_model(model)
        callback.on_train_begin()
    for epoch, loss in enumerate([1.0, 0.9, 0.8, 0.7999]):
        model.set_weights([np.array([[epoch]], dtype=np.float32)])
        for callback in callbacks:
            callback.on_epoch_end(epoch, {"val_loss": loss})
    for callback in callbacks:
        callback.on_train_end()
    assert not model.stop_training
    assert model.get_weights()[0].item() == 3


def test_residue_checkpoint_metric_selects_content_instead_of_total_loss():
    from tensorflow import keras
    model=keras.Sequential([keras.Input((1,)),keras.layers.Dense(1,use_bias=False)])
    callbacks=pretraining_stopping_callbacks(minimum_epochs=3,epochs=3,patience=3,min_delta=0.,monitor='val_residue_loss')
    for callback in callbacks: callback.set_model(model);callback.on_train_begin()
    for epoch,(total,content) in enumerate([(1.,2.),(.8,1.5),(.6,1.8)]):
        model.set_weights([np.array([[epoch]],np.float32)])
        for callback in callbacks:callback.on_epoch_end(epoch,{'val_loss':total,'val_residue_loss':content})
    for callback in callbacks:callback.on_train_end()
    assert model.get_weights()[0].item()==1


@pytest.mark.parametrize("minimum,epochs,patience,delta", [
    (-1, 20, 8, 0.001), (21, 20, 8, 0.001), (0, 0, 8, 0.001),
    (0, 20, -1, 0.001), (0, 20, 8, float("nan")),
])
def test_stopping_rejects_invalid_settings(minimum, epochs, patience, delta):
    with pytest.raises(ValueError):
        pretraining_stopping_callbacks(
            minimum_epochs=minimum, epochs=epochs, patience=patience, min_delta=delta,
        )


@pytest.mark.parametrize("invalid_metric", ["loss", "val_loss", "val_reconstruction_loss"])
def test_snapshot_rejects_nonfinite_metrics_before_creating_files(tmp_path, monkeypatch, invalid_metric):
    import json
    import tensorflow as tf
    import stch_amp.train as training
    from stch_amp.vae.seq_vae import SequenceVAE

    data = tmp_path / "sequences.csv"
    data.write_text("sequence,Split\nACDE,train\nFGHI,train\nKLMN,validation\n", encoding="utf-8")
    output = tmp_path / "models"
    config = {
        "project_root": str(tmp_path),
        "data": {"pretrain_csv": str(data), "sequence_column": "sequence",
                 "minimum_length": 1, "maximum_length": 6, "fixed_split_path": str(data)},
        "model": {"max_length": 6, "latent_dim": 2, "model_dim": 8, "num_heads": 2,
                  "feed_forward_dim": 12, "num_encoder_blocks": 1, "num_decoder_blocks": 1,
                  "beta": .05, "dropout": 0.},
        "training": {"epochs": 1, "batch_size": 2, "learning_rate": .001,
                     "early_stopping_patience": 1, "early_stopping_min_delta": 0.,
                     "output_dir": str(output), "snapshot_epochs": [1]},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(training, "configure_visible_gpus", lambda _: ())
    monkeypatch.setattr(training, "training_strategy", lambda _: tf.distribute.get_strategy())

    def invalid_epoch(self, *args, callbacks, **kwargs):
        snapshot = callbacks[-1]
        snapshot.set_model(self)
        snapshot.on_epoch_end(0, {"loss": 1., "val_loss": 1., invalid_metric: float("nan")})

    monkeypatch.setattr(SequenceVAE, "fit", invalid_epoch)
    with pytest.raises(RuntimeError, match="checkpoint was not written"):
        training.train_from_config(path)
    assert not (output / "checkpoints").exists()


@pytest.mark.parametrize("master_seed", [None, 20261015, 20261016])
def test_measured_preparation_consumes_master_seed_and_is_repeatable(tmp_path, monkeypatch, master_seed):
    import json
    import pandas as pd
    import stch_amp.train as training
    from stch_amp.config_io import derive_generator_seeds
    from stch_amp.vae import vae_update

    source = tmp_path / "experiment"
    root = source / "training/measured_activity"
    reference = root / "reference"
    reference.mkdir(parents=True)
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    sequences = [alphabet[i // 20] + alphabet[i % 20] + "KK" for i in range(200)]
    pd.DataFrame({"Sequence": sequences, "SimilarityGroup": range(200),
                  "is_heldout": False}).to_csv(reference / "measured_references.csv", index=False)
    pd.DataFrame({"Sequence": sequences[:100], "SimilarityGroup": range(100),
                  "eligible_species": "SA|EC|PA"}).to_csv(reference / "activity_centers.csv", index=False)
    properties = source / "training/properties"
    properties.mkdir()
    pd.DataFrame({"Sequence": sequences, "Split": "train"}).to_csv(
        properties / "mic_split_manifest.csv", index=False)
    snapshots = source / "intermediate/reproducibility/input_configs"
    snapshots.mkdir(parents=True)
    (snapshots / "pretrain_vae.json").write_text(json.dumps({"data": {}, "model": {}, "training": {}}))
    monkeypatch.setattr(training, "_generation_source", lambda _: (
        {"vae_update": {"beta": .05, "learning_rate": 3e-5}},
        {"encoder": "iteration_encoder.keras", "decoder": "iteration_decoder.keras"},
    ))
    recorded = []
    sampler = vae_update.sample_empirical_activity_sequences

    def record_sampler(*args, **kwargs):
        recorded.append(kwargs["seed"])
        return sampler(*args, **kwargs)

    monkeypatch.setattr(vae_update, "sample_empirical_activity_sequences", record_sampler)
    experiment = {} if master_seed is None else {"generator_seed": master_seed}
    context = {"root": root, "source_dir": source, "reference_dir": reference,
               "config": {"experiment": experiment}, "activity_fraction": .5}
    result = training._measured_generator_prepare(context)
    cfg = json.loads((root / "configs/activity.json").read_text())
    expected = derive_generator_seeds(master_seed) if master_seed is not None else {
        "activity_training": 7733, "activity_split": 7747,
        "activity_resampling": 7847, "ordinary_resampling": 7848,
    }
    assert recorded == [expected["activity_resampling"], expected["ordinary_resampling"]]
    assert cfg["training"]["seed"] == expected["activity_training"]
    assert cfg["training"]["initial_decoder_path"] == "iteration_decoder.keras"
    assert cfg["training"]["initial_encoder_path"] == "iteration_encoder.keras"
    assert cfg["training"]["epochs"] == 6
    assert cfg["training"]["snapshot_epochs"] == [1, 3, 6]
    assert expected["activity_split"] <= result["family_split_seed"] < expected["activity_split"] + 100
    assert result["generator_master_seed"] == master_seed
    assert result["generator_stage_seeds"] == (expected if master_seed is not None else {})
    data = pd.read_csv(result["data"])
    assert set(data.loc[data.Split.eq("train"), "SimilarityGroup"]).isdisjoint(
        data.loc[data.Split.eq("validation"), "SimilarityGroup"])
    plan = pd.read_csv(root / "activity_resampling.csv")
    assert len(plan) == 4000
    assert set(plan.sequence).issubset(set(data.loc[data.Split.eq("train"), "sequence"]))
    assert training._measured_generator_prepare(context) == result
