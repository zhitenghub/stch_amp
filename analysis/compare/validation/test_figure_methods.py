"""Regression tests for representing every configured comparison method."""

from __future__ import annotations

import json
from pathlib import Path

from versions.baseline.analysis.compare.evaluation.figures import _PALETTE


def test_palette_covers_every_configured_method() -> None:
    config_path = Path(__file__).parents[1] / "config.json"
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    methods = [row["method"] for row in config["methods"]]
    assert methods == [
        "OurMethod",
        "Random",
        "LSTM",
        "PepGAN",
        "HydrAMP",
        "PepCVAE",
        "BasicCVAE",
        "SoftPrompt-MCLAMP",
        "HMAMP",
    ]
    assert len(_PALETTE) >= len(methods)
