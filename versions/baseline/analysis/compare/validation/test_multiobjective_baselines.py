"""Tests for MOFormer/PepZOO comparison selection rules."""

from __future__ import annotations

import json
import random
from pathlib import Path

from ..methods.moformer.generator.pipeline import (
    _UPSTREAM_EMBED_SHA256,
    _ensure_embed_module,
    _raw_sequences,
    crowding_distances,
    native_selection_order,
    pareto_ranks_2d,
)
from ..methods.pepzoo.generator.pipeline import select_balanced_endpoints


def _brute_ranks(points: list[tuple[float, float]]) -> list[int]:
    ranks = [0] * len(points)
    remaining = set(range(len(points)))
    rank = 1
    while remaining:
        front = []
        for index in remaining:
            x_value, y_value = points[index]
            dominated = any(
                other != index
                and points[other][0] <= x_value
                and points[other][1] <= y_value
                and points[other] != points[index]
                for other in remaining
            )
            if not dominated:
                front.append(index)
        assert front
        for index in front:
            ranks[index] = rank
            remaining.remove(index)
        rank += 1
    return ranks


def test_fast_pareto_ranks_match_brute_force_with_ties() -> None:
    rng = random.Random(17)
    points = [
        (float(rng.randrange(8)), float(rng.randrange(8)))
        for _ in range(200)
    ]
    assert pareto_ranks_2d(points) == _brute_ranks(points)


def test_missing_moformer_embed_module_is_restored_from_pinned_source(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "MOFormer"
    model_dir = source_root / "model"
    model_dir.mkdir(parents=True)

    _ensure_embed_module(source_root)

    embed_path = model_dir / "Embed.py"
    assert embed_path.is_file()
    import hashlib

    assert hashlib.sha256(embed_path.read_bytes()).hexdigest() == _UPSTREAM_EMBED_SHA256
    _ensure_embed_module(source_root)


def test_crowding_distance_and_order_preserve_front_priority() -> None:
    points = [(0.0, 2.0), (1.0, 1.0), (2.0, 0.0), (2.0, 2.0)]
    ranks = pareto_ranks_2d(points)
    distances = crowding_distances(points, ranks)
    order = native_selection_order(points, ranks, distances)
    assert ranks == [1, 1, 1, 2]
    assert set(order[:3]) == {0, 1, 2}
    assert order[-1] == 3
    assert distances[0] == float("inf")
    assert distances[2] == float("inf")


def test_moformer_raw_candidates_enforce_shared_length_domain(
    tmp_path: Path,
) -> None:
    generated_dir = tmp_path / "generated"
    generated_dir.mkdir()
    (generated_dir / "seed_42.txt").write_text(
        "\nACD\nACD\nAXD\n" + "A" * 41 + "\nWYK\n",
        encoding="utf-8",
    )

    rows, counts = _raw_sequences(
        tmp_path,
        minimum_length=3,
        maximum_length=40,
    )

    assert [row["sequence"] for row in rows] == ["ACD", "WYK"]
    assert counts == {
        "raw_count": 6,
        "excluded_empty": 1,
        "excluded_invalid_residue": 1,
        "excluded_under_minimum_length": 0,
        "excluded_over_maximum_length": 1,
        "excluded_duplicate": 1,
        "retained_count": 2,
        "minimum_length": 3,
        "maximum_length": 40,
    }


def test_pepzoo_balanced_selection_is_unique_and_deterministic() -> None:
    rows = [
        {"case": case, "sequence": f"A{suffix}"}
        for case, suffixes in (
            ("case1", ("A", "C", "D")),
            ("case2", ("A", "E", "F")),
            ("case3", ("G", "H", "I")),
        )
        for suffix in suffixes
    ]
    quotas = {"case1": 2, "case2": 2, "case3": 2}
    first, counts = select_balanced_endpoints(rows, quotas, seed=42)
    second, _ = select_balanced_endpoints(rows, quotas, seed=42)
    assert first == second
    assert counts == quotas
    assert len({row["sequence"] for row in first}) == 6


def test_multiobjective_config_wires_exact_2000_row_contract() -> None:
    compare_root = Path(__file__).parents[1]
    config = json.loads((compare_root / "config.json").read_text(encoding="utf-8"))
    baselines = config["multiobjective_baselines"]
    moformer = baselines["moformer"]
    pepzoo = baselines["pepzoo"]
    project_root = (compare_root / config["project_root"]).resolve()
    environment_path = project_root / moformer["environment_file"]

    assert baselines["comparison_count"] == 2000
    assert moformer["native_scoring"]["minimum_length"] == 3
    assert moformer["native_scoring"]["maximum_length"] == 40
    assert sum(pepzoo["case_quotas"].values()) == 2000
    assert environment_path.is_file()
    environment_text = environment_path.read_text(encoding="utf-8")
    assert "name: moformer" in environment_text
    assert "matplotlib=3.7.3" in environment_text
    assert "seaborn=0.13.2" in environment_text
    assert "torchtext==0.6.0" in environment_text
    assert "transformers==4.35.0" in environment_text
