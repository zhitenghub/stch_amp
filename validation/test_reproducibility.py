from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np

from amp_iterative_gen.reproducibility import (
    configure_visible_gpus,
    set_global_determinism,
)


class _FakeTensorFlow:
    def __init__(self):
        self.seeds: list[int] = []
        self.determinism_calls = 0
        self.keras = SimpleNamespace(
            utils=SimpleNamespace(set_random_seed=self.seeds.append)
        )
        self.config = SimpleNamespace(
            experimental=SimpleNamespace(
                enable_op_determinism=self._enable_op_determinism
            )
        )

    def _enable_op_determinism(self) -> None:
        self.determinism_calls += 1


def test_global_determinism_resets_python_numpy_and_tensorflow():
    fake_tf = _FakeTensorFlow()

    set_global_determinism(41, fake_tf)
    first_python = [random.random() for _ in range(3)]
    first_numpy = np.random.random(3)
    set_global_determinism(41, fake_tf)
    second_python = [random.random() for _ in range(3)]
    second_numpy = np.random.random(3)

    assert first_python == second_python
    np.testing.assert_array_equal(first_numpy, second_numpy)
    assert fake_tf.seeds == [41, 41]
    assert fake_tf.determinism_calls == 2


def test_visible_gpu_configuration_enables_memory_growth():
    physical = (
        SimpleNamespace(name="physical_0"),
        SimpleNamespace(name="physical_1"),
    )
    logical = (
        SimpleNamespace(name="/device:GPU:0"),
        SimpleNamespace(name="/device:GPU:1"),
    )
    configured = []
    fake_tf = SimpleNamespace(
        config=SimpleNamespace(
            list_physical_devices=lambda kind: physical if kind == "GPU" else (),
            list_logical_devices=lambda kind: logical if kind == "GPU" else (),
            experimental=SimpleNamespace(
                set_memory_growth=lambda device, enabled: configured.append(
                    (device, enabled)
                )
            ),
        )
    )

    devices = configure_visible_gpus(fake_tf)

    assert devices == ("/device:GPU:0", "/device:GPU:1")
    assert configured == [
        (physical[0], True),
        (physical[1], True),
    ]
