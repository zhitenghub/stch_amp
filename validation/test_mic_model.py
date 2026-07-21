from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amp_iterative_gen.predictors.mic_model import (
    DEFAULT_SPECIES,
    MICPredictor,
    SpeciesConditionedMICPredictor,
    aggregate_broad_spectrum,
    build_species_conditioned_mic_cnn,
    compute_species_statistics,
    encode_mic_frame,
    grouped_sequence_split,
    load_mic_dataset,
    species_sample_weights,
)
from amp_iterative_gen.train_mic import regression_metrics


def _write_tables(directory: Path) -> None:
    sequences = ["ACDEFG", "KLMNPQ", "RSTVWY", "AAAAAK", "VVVVVR", "GIGKFL"]
    for species_index, species in enumerate(DEFAULT_SPECIES):
        rows = [
            {
                "ID": f"{species}_{index}",
                "Sequence": sequence,
                "Activity": float(index + species_index / 10),
            }
            for index, sequence in enumerate(sequences)
        ]
        if species == "EC":
            rows.extend(
                [
                    {"ID": "duplicate_a", "Sequence": sequences[0], "Activity": 8.0},
                    {"ID": "duplicate_b", "Sequence": sequences[0], "Activity": 10.0},
                ]
            )
        pd.DataFrame(rows).to_csv(directory / f"{species}.csv", index=False)


def test_regression_metrics_reject_nonfinite_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        regression_metrics(
            np.asarray([1.0, 2.0]),
            np.asarray([1.0, np.nan]),
        )


def test_load_aggregates_duplicates_and_grouped_split_has_no_leakage(tmp_path: Path) -> None:
    _write_tables(tmp_path)
    frame = load_mic_dataset(tmp_path)
    ec_first = frame.loc[
        (frame["Species"] == "EC") & (frame["Sequence"] == "ACDEFG"), "Activity"
    ]
    assert len(ec_first) == 1
    assert ec_first.iloc[0] == pytest.approx(8.0)  # median of 0, 8, 10

    splits = grouped_sequence_split(
        frame, train_fraction=0.5, validation_fraction=0.25, test_fraction=0.25, seed=3
    )
    sequence_sets = {name: set(value["Sequence"]) for name, value in splits.items()}
    assert sequence_sets["train"].isdisjoint(sequence_sets["validation"])
    assert sequence_sets["train"].isdisjoint(sequence_sets["test"])
    assert sequence_sets["validation"].isdisjoint(sequence_sets["test"])
    assert set.union(*sequence_sets.values()) == set(frame["Sequence"])
    group_sets = {
        name: set(value["SimilarityGroup"]) for name, value in splits.items()
    }
    assert group_sets["train"].isdisjoint(group_sets["validation"])
    assert group_sets["train"].isdisjoint(group_sets["test"])
    assert group_sets["validation"].isdisjoint(group_sets["test"])


def test_similarity_families_are_distributed_across_all_splits():
    pairs = [
        ("AAAA", "AAAAC"),
        ("CCCC", "CCCCD"),
        ("EEEE", "EEEEF"),
        ("GGGG", "GGGGH"),
        ("IIII", "IIIIK"),
        ("LLLL", "LLLLM"),
    ]
    frame = pd.DataFrame(
        [
            {"Sequence": sequence, "Species": species, "Activity": 0.0}
            for pair in pairs
            for sequence in pair
            for species in DEFAULT_SPECIES
        ]
    )

    splits = grouped_sequence_split(
        frame,
        train_fraction=0.5,
        validation_fraction=0.25,
        test_fraction=0.25,
        seed=7,
        similarity_kmer_size=2,
        similarity_jaccard_threshold=0.5,
    )

    for split in splits.values():
        sequence_groups = split[["Sequence", "SimilarityGroup"]].drop_duplicates()
        assert int(sequence_groups.groupby("SimilarityGroup").size().max()) > 1
        assert split.groupby("Sequence")["Split"].nunique().max() == 1


def test_species_weights_are_balanced() -> None:
    values = ["EC", "EC", "EC", "EF", "ES", "KP", "PA", "SA"]
    weights = species_sample_weights(values)
    weighted_totals = {
        species: float(weights[np.asarray(values) == species].sum()) for species in DEFAULT_SPECIES
    }
    assert np.mean(weights) == pytest.approx(1.0)
    assert len(set(round(value, 6) for value in weighted_totals.values())) == 1


def test_broad_spectrum_uses_mean_and_weakest_species() -> None:
    predictions = np.asarray([[1, 1, 1, 1, 1, 1], [2, 2, -1, 2, 2, 2]], dtype=np.float32)
    z_scores, score, f1 = aggregate_broad_spectrum(
        predictions, species_means=np.zeros(6), species_standard_deviations=np.ones(6)
    )
    np.testing.assert_allclose(z_scores, predictions)
    assert score[0] == pytest.approx(1.0)
    assert score[1] == pytest.approx(0.7 * 1.5 + 0.3 * -1.0)
    np.testing.assert_allclose(f1, -score)


def test_cnn_outputs_one_value_and_predictor_batches_all_species(tmp_path: Path) -> None:
    pytest.importorskip("tensorflow")
    frame = pd.DataFrame(
        {
            "Sequence": ["ACDEFG", "KLMNPQ", "RSTVWY", "AAAAAK", "VVVVVR", "GIGKFL"],
            "Species": list(DEFAULT_SPECIES),
            "Activity": np.linspace(-1.0, 1.0, 6),
        }
    )
    model = build_species_conditioned_mic_cnn(
        max_length=12,
        num_species=6,
        aa_embedding_dim=4,
        species_embedding_dim=2,
        conv_filters=4,
        kernel_sizes=(3,),
        dense_units=8,
        dropout=0.0,
    )
    inputs, targets = encode_mic_frame(
        frame,
        max_length=12,
        species_to_id={name: index for index, name in enumerate(DEFAULT_SPECIES)},
    )
    output = model(inputs, training=False).numpy()
    assert output.shape == (6, 1)
    model.compile(optimizer="adam", loss="huber")
    loss = model.train_on_batch(inputs, targets)
    assert np.isfinite(loss)

    model.save(tmp_path / "mic_cnn.keras")
    means, scales = compute_species_statistics(frame)
    metadata = {
        "species": list(DEFAULT_SPECIES),
        "max_length": 12,
        "species_statistics": {
            name: {"mean": float(means[index]), "std": float(scales[index])}
            for index, name in enumerate(DEFAULT_SPECIES)
        },
        "broad_spectrum_aggregation": {"mean_weight": 0.7, "weakest_weight": 0.3},
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    predictor = MICPredictor.from_directory(tmp_path)
    prediction = predictor.predict(["ACDEFG", "VVVVVR"], batch_size=4)
    assert prediction.pmic.shape == (2, 6)
    assert prediction.z_pmic.shape == (2, 6)
    assert prediction.broad_spectrum_score.shape == (2,)
    np.testing.assert_allclose(prediction.f1_mic, -prediction.broad_spectrum_score)

    adapter = SpeciesConditionedMICPredictor(
        tmp_path / "mic_cnn.keras", tmp_path / "metadata.json"
    )
    adapted = adapter.predict(["ACDEFG"], batch_size=4)
    assert adapted["species_order"] == DEFAULT_SPECIES
    assert adapted["pMIC_by_species"].shape == (1, 6)
    assert adapted["broad_score"].shape == (1,)
    np.testing.assert_allclose(adapted["F1"], -adapted["broad_score"])
