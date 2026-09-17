from __future__ import annotations

import random
from typing import Any

import numpy as np


def configure_visible_gpus(tensorflow_module: Any) -> tuple[str, ...]:
    """Enable memory growth and return TensorFlow's visible logical GPUs.

    CUDA_VISIBLE_DEVICES is interpreted by CUDA before this function runs.
    TensorFlow renumbers the selected devices as logical GPU 0, 1, and so on.
    """

    physical_devices = tuple(
        tensorflow_module.config.list_physical_devices("GPU")
    )
    for device in physical_devices:
        try:
            tensorflow_module.config.experimental.set_memory_growth(
                device,
                True,
            )
        except RuntimeError as exc:
            raise RuntimeError(
                "GPU memory growth must be configured before creating "
                "TensorFlow models or tensors."
            ) from exc
    return tuple(
        str(device.name)
        for device in tensorflow_module.config.list_logical_devices("GPU")
    )


def set_global_determinism(seed: int, tensorflow_module: Any) -> None:
    """Seed Python, NumPy and Keras, then require deterministic TensorFlow ops.

    TensorFlow/CUDA environment variables that must take effect before TensorFlow
    is imported are set by the reproduction shell scripts. This function covers
    the in-process state immediately before model construction or training.
    """

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    tensorflow_module.keras.utils.set_random_seed(seed)
    try:
        enable_determinism = (
            tensorflow_module.config.experimental.enable_op_determinism
        )
    except AttributeError as exc:
        raise RuntimeError(
            "This TensorFlow version does not support deterministic operations."
        ) from exc
    enable_determinism()


def training_strategy(tensorflow_module: Any) -> Any:
    """Use all visible GPUs while retaining global batch-size semantics."""

    devices = tuple(
        device.name for device in tensorflow_module.config.list_logical_devices("GPU")
    )
    strategy = (
        tensorflow_module.distribute.MirroredStrategy(devices=devices)
        if len(devices) > 1
        else tensorflow_module.distribute.get_strategy()
    )
    print(f"Training devices: {devices or ('/CPU:0',)}; replicas={strategy.num_replicas_in_sync}")
    return strategy


__all__ = ["configure_visible_gpus", "set_global_determinism", "training_strategy"]
