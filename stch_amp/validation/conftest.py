"""Shared hardware fixtures for optional multi-GPU integration checks."""

import pytest


def pytest_configure():
    """Initialize GPUs before collection and use full float32 for gradient checks."""
    import tensorflow as tf
    from stch_amp.reproducibility import configure_visible_gpus

    configure_visible_gpus(tf)
    tf.config.experimental.enable_tensor_float_32_execution(False)


@pytest.fixture(scope="session")
def four_gpu_strategy():
    """Reuse one collective group, as the production generation process does."""
    import tensorflow as tf

    devices = tf.config.list_logical_devices("GPU")
    if len(devices) < 4:
        return None
    return tf.distribute.MirroredStrategy(devices=[device.name for device in devices[:4]])

