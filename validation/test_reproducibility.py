from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np

from amp_iterative_gen.reproducibility import set_global_determinism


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
