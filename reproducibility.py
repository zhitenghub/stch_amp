from __future__ import annotations

import random
from typing import Any

import numpy as np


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


__all__ = ["set_global_determinism"]
