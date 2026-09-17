"""Shared hardware fixtures for optional multi-GPU integration checks."""

import pytest


@pytest.fixture(scope="session")
def four_gpu_strategy():
    """Reuse one collective group, as the production generation process does."""
    import tensorflow as tf

    devices = tf.config.list_logical_devices("GPU")
    if len(devices) < 4:
        return None
    return tf.distribute.MirroredStrategy(devices=[device.name for device in devices[:4]])

