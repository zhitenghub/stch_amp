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
