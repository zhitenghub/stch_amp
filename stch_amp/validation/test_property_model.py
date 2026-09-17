from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stch_amp.predictors.property_model import (
    DEFAULT_SPECIES,
    DifferentiablePropertyPredictor,
    RobustObjectiveConfig,
    SoftPhysicochemicalFeatures,
    one_hot_inputs,
    build_hc50_audit_model,
    build_hc50_model,
    build_mic_audit_model,
    build_mic_model,
    load_hc50_rows,
    load_mic_rows,
    load_pretrained_property_encoder,
    pairwise_ranking_loss,
    regression_metrics,
)
from stch_amp.predictors.pretrain_encoder import build_property_encoder
from stch_amp.train_properties import (
    _benchmark_aware_splits,
    _mic_physicochemical_statistics,
    _select_hc50_source_targets,
    _bootstrap_similarity_groups,
    _build_support_artifact,
    _soften_model_inputs,
    _stratified_regression_metrics,
    train_regressor,
)


def _model_parameters() -> dict[str, int | float]:
    return {
        "model_dim": 8,
        "num_heads": 2,
        "feed_forward_dim": 12,
        "transformer_blocks": 1,
        "dense_units": 8,
        "dropout": 0.0,
    }


def test_hc50_source_selection_uses_qmap_only_for_qmap_test_roles():
    rows = pd.DataFrame(
        {
            "Sequence": ["AAAAA", "CCCCC", "KKKKK"],
            "HC50_uM": [10.0, 20.0, 30.0],
            "Source": ["HemoPI2", "HemoPI2", "QMAP"],
            "QMAP_HC50_uM": [100.0, 200.0, np.nan],
            "HemoPI2_HC50_uM": [10.0, 20.0, np.nan],
        }
    )
    manifest = pd.DataFrame(
        {
            "Sequence": ["AAAAA", "CCCCC", "KKKKK"],
            "Role": ["test", "development", "test"],
        }
    )

    selected = _select_hc50_source_targets(rows, benchmark_manifest=manifest)

    by_sequence = selected.set_index("Sequence")
    assert by_sequence.loc["AAAAA", "HC50_uM"] == pytest.approx(100.0)
    assert by_sequence.loc["AAAAA", "SelectedSource"] == "QMAP"
    assert by_sequence.loc["CCCCC", "HC50_uM"] == pytest.approx(20.0)
    assert by_sequence.loc["CCCCC", "SelectedSource"] == "HemoPI2"
    assert by_sequence.loc["KKKKK", "HC50_uM"] == pytest.approx(30.0)
    assert by_sequence.loc["KKKKK", "SelectedSource"] == "QMAP"


def test_mic_descriptor_normalization_and_serialization(tmp_path):
    tf = pytest.importorskip("tensorflow")
    rows = pd.DataFrame({"Sequence": ["KKLL", "ACDE", "KKLL", "WWAA"]})
    stats = _mic_physicochemical_statistics(rows, max_length=6)
    unique = _mic_physicochemical_statistics(rows.drop_duplicates(), max_length=6)
    assert stats == unique
    probabilities, lengths = one_hot_inputs(["KKLL", "ACDE", "WWAA"], 6)
    raw = SoftPhysicochemicalFeatures(6)((probabilities, lengths)).numpy()
    np.testing.assert_allclose(stats["mean"], raw.mean(axis=0), atol=1e-6)
    model = build_mic_model(
        max_length=6, species_count=3,
        physicochemical_mean=stats["mean"],
        physicochemical_variance=stats["variance"],
        **_model_parameters(),
    )
    branch = tf.keras.Model(
        model.inputs[:2], model.get_layer("mic_physicochemical_normalization").output
    )
    np.testing.assert_allclose(
        branch([probabilities, lengths]).numpy(),
        (raw - stats["mean"]) / np.sqrt(stats["variance"]), atol=1e-5,
    )
    inputs = [probabilities, lengths, np.arange(3, dtype=np.int32)]
    expected = model(inputs, training=False).numpy()
    path = tmp_path / "mic.keras"
    model.save(path)
    restored = tf.keras.models.load_model(path, compile=False)
    np.testing.assert_allclose(restored(inputs, training=False), expected, atol=1e-6)


def test_mic_loader_reads_unique_explicit_mic_table(tmp_path):
    path = tmp_path / "mic.csv"
    pd.DataFrame(
        {
            "Sequence": ["ACDE", "FGHI", "ACDE", "FGHI"],
            "Species": ["EC", "EC", "PA", "PA"],
            "MIC_uM": [10.0, 100.0, 10.0, 100.0],
            "Source": ["QMAP"] * 4,
        }
    ).to_csv(path, index=False)

    rows = load_mic_rows(path, species=("EC", "PA"), max_length=6)

    assert rows["Log10MIC_uM"].tolist() == [1.0, 2.0, 1.0, 2.0]
    assert rows["MIC_uM"].tolist() == [10.0, 100.0, 10.0, 100.0]


def test_mic_loader_rejects_duplicate_training_keys(tmp_path):
    path = tmp_path / "mic.csv"
    pd.DataFrame(
        {
            "Sequence": ["ACDE", "ACDE"],
            "Species": ["EC", "EC"],
            "MIC_uM": [10.0, 20.0],
        }
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match=r"duplicate Sequence\+Species"):
        load_mic_rows(path, species=("EC",), max_length=6)


def test_training_config_filters_mic_data_to_three_target_species(tmp_path: Path) -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs/property_model.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = (
        "Escherichia coli",
        "Staphylococcus aureus",
        "Pseudomonas aeruginosa",
    )
    assert tuple(config["data"]["species"]) == DEFAULT_SPECIES == expected
    assert tuple(config["aggregation"]["objective_species"]) == expected

    path = tmp_path / "mic.csv"
    pd.DataFrame(
        {
            "Sequence": ["ACDE"] * 4,
            "Species": [*expected, "Klebsiella pneumoniae"],
            "MIC_uM": [1.0, 10.0, 100.0, 0.1],
        }
    ).to_csv(path, index=False)
    rows = load_mic_rows(path, species=config["data"]["species"], max_length=40)
    assert set(rows["Species"]) == set(expected)
    assert len(rows) == 3
    np.testing.assert_allclose(
        rows.set_index("Species").loc[list(expected), "Log10MIC_uM"],
        [0.0, 1.0, 2.0],
    )
    pd.testing.assert_frame_equal(rows, load_mic_rows(path, max_length=40))


def test_property_loaders_exclude_rows_above_model_length(tmp_path):
    mic_path = tmp_path / "mic.csv"
    pd.DataFrame(
        {
            "Sequence": ["ACDE", "ACDEFGH"],
            "Species": ["EC", "EC"],
            "MIC_uM": [10.0, 20.0],
        }
    ).to_csv(mic_path, index=False)
    hc50_path = tmp_path / "hc50.csv"
    pd.DataFrame(
        {
            "Sequence": ["ACDE", "ACDEFGH"],
            "HC50_uM": [100.0, 200.0],
        }
    ).to_csv(hc50_path, index=False)

    mic_rows = load_mic_rows(mic_path, species=("EC",), max_length=6)
    hc50_rows = load_hc50_rows(hc50_path, max_length=6)

    assert mic_rows["Sequence"].tolist() == ["ACDE"]
    assert hc50_rows["Sequence"].tolist() == ["ACDE"]
    assert mic_rows.attrs["excluded_over_max_length"] == 1
    assert hc50_rows.attrs["excluded_over_max_length"] == 1


def test_ranking_loss_can_compare_only_matching_species():
    tf = pytest.importorskip("tensorflow")
    targets = tf.constant([0.0, 1.0, 0.0], dtype=tf.float32)
    predictions = tf.constant([1.0, 0.0, 0.0], dtype=tf.float32)
    groups = tf.constant([0, 0, 1], dtype=tf.int32)

    grouped = pairwise_ranking_loss(
        targets,
        predictions,
        minimum_target_difference=0.1,
        group_ids=groups,
    )
    ungrouped = pairwise_ranking_loss(
        targets,
        predictions,
        minimum_target_difference=0.1,
    )

    assert float(grouped.numpy()) > 0.0
    assert float(ungrouped.numpy()) > 0.0


@pytest.mark.parametrize("species_count", [2, 3, 9])
def test_both_soft_input_models_pass_gradient_and_reload(tmp_path, species_count):
    tf = pytest.importorskip("tensorflow")
    species = ["EC", "PA", *[f"species_{i}" for i in range(2, species_count)]]
    mic = build_mic_model(
        max_length=6,
        species_count=species_count,
        physicochemical_mean=np.zeros(27),
        physicochemical_variance=np.ones(27),
        species_embedding_dim=4,
        **_model_parameters(),
    )
    hc50 = build_hc50_model(max_length=6, **_model_parameters())
    logits = tf.Variable(tf.zeros((2, 6, 21), dtype=tf.float32))
    lengths = tf.constant([4, 6], dtype=tf.int32)
    with tf.GradientTape() as tape:
        probabilities = tf.nn.softmax(logits)
        values = mic(
            [probabilities, lengths, tf.constant([0, species_count - 1], dtype=tf.int32)]
        )
        values += hc50([probabilities, lengths])
        loss = tf.reduce_sum(values)
    gradient = tape.gradient(loss, logits)

    assert gradient is not None
    assert bool(tf.reduce_all(tf.math.is_finite(gradient)))

    mic_path = tmp_path / "mic.keras"
    hc50_path = tmp_path / "hc50.keras"
    mic_metadata_path = tmp_path / "mic.json"
    hc50_metadata_path = tmp_path / "hc50.json"
    mic.save(mic_path)
    hc50.save(hc50_path)
    mic_metadata_path.write_text(
        json.dumps(
            {
                "species_order": species,
                "objective_species": ["PA"],
                "max_length": 6,
                "normalization": {
                    "mean_by_species": [1.0 + i * 0.5 for i in range(species_count)],
                    "std_by_species": [0.5] * species_count,
                },
                "broad_spectrum_aggregation": {
                    "mean_weight": 0.7,
                    "weakest_weight": 0.3,
                },
            }
        ),
        encoding="utf-8",
    )
    hc50_metadata_path.write_text(
        json.dumps(
            {
                "max_length": 6,
                "normalization": {"mean": 2.0, "std": 0.5},
            }
        ),
        encoding="utf-8",
    )
    predictor = DifferentiablePropertyPredictor(
        mic_model_paths=[mic_path],
        mic_metadata_path=mic_metadata_path,
        hc50_model_path=hc50_path,
        hc50_metadata_path=hc50_metadata_path,
    )
    result = predictor.predict(["ACDE"])

    assert result.objectives.shape == (1, 2)
    assert predictor.objective_species == ("PA",)
    assert predictor.species == tuple(species)
    assert result.mic_um_by_species.shape == (1, species_count)
    assert result.log10_mic_uncertainty_by_species.shape == (1, species_count)
    assert np.isfinite(result.hc50_um[0])
    assert result.robust_broad_log10_mic.shape == (1,)
    assert result.log10_hc50_uncertainty.shape == (1,)


def test_pretrained_encoder_is_freshly_loaded_for_each_property_model(tmp_path):
    tf = pytest.importorskip("tensorflow")
    encoder = build_property_encoder(
        max_length=6,
        model_dim=8,
        num_heads=2,
        feed_forward_dim=12,
        transformer_blocks=1,
        dropout=0.0,
    )
    encoder_path = tmp_path / "property_encoder.keras"
    encoder.save(encoder_path)

    mic_encoder = load_pretrained_property_encoder(
        encoder_path,
        max_length=6,
    )
    hc50_encoder = load_pretrained_property_encoder(
        encoder_path,
        max_length=6,
    )
    mic = build_mic_model(
        max_length=6,
        species_count=2,
        species_embedding_dim=4,
        pretrained_encoder=mic_encoder,
        physicochemical_mean=np.zeros(27),
        physicochemical_variance=np.ones(27),
        **_model_parameters(),
    )
    hc50 = build_hc50_model(
        max_length=6,
        pretrained_encoder=hc50_encoder,
        **_model_parameters(),
    )

    assert mic_encoder is not hc50_encoder
    for mic_weight, hc50_weight in zip(
        mic_encoder.get_weights(),
        hc50_encoder.get_weights(),
    ):
        np.testing.assert_allclose(mic_weight, hc50_weight)

    logits = tf.Variable(tf.zeros((1, 6, 21), dtype=tf.float32))
    lengths = tf.constant([4], dtype=tf.int32)
    with tf.GradientTape() as tape:
        probabilities = tf.nn.softmax(logits)
        prediction = mic(
            [probabilities, lengths, tf.constant([0], dtype=tf.int32)]
        )
        prediction += hc50([probabilities, lengths])
        loss = tf.reduce_sum(prediction)
    gradient = tape.gradient(loss, logits)

    assert gradient is not None
    assert bool(tf.reduce_all(tf.math.is_finite(gradient)))
    assert mic.get_layer("pretrained_property_encoder") is mic_encoder
    assert hc50.get_layer("pretrained_property_encoder") is hc50_encoder

    mic_path = tmp_path / "pretrained_mic.keras"
    hc50_path = tmp_path / "pretrained_hc50.keras"
    mic.save(mic_path)
    hc50.save(hc50_path)
    reloaded_mic = tf.keras.models.load_model(mic_path, compile=False)
    reloaded_hc50 = tf.keras.models.load_model(hc50_path, compile=False)
    assert reloaded_mic(
        [
            probabilities,
            lengths,
            tf.constant([0], dtype=tf.int32),
        ]
    ).shape == (1, 1)
    assert reloaded_hc50([probabilities, lengths]).shape == (1, 1)


def test_soft_input_consistency_perturbation_preserves_valid_distributions():
    tf = pytest.importorskip("tensorflow")
    probabilities = tf.one_hot(
        tf.constant([[1, 2, 3, 0, 0]], dtype=tf.int32),
        21,
    )
    lengths = tf.constant([3], dtype=tf.int32)

    softened, softened_lengths = _soften_model_inputs(
        [probabilities, lengths],
        epsilon=0.10,
    )

    np.testing.assert_allclose(
        tf.reduce_sum(softened[:, :3], axis=-1).numpy(),
        np.ones((1, 3)),
    )
    np.testing.assert_allclose(softened[:, 3:].numpy(), 0.0)
    assert float(softened[0, 0, 1]) == pytest.approx(0.905)
    np.testing.assert_array_equal(softened_lengths.numpy(), lengths.numpy())


def test_audit_cnns_use_a_different_soft_input_architecture():
    tf = pytest.importorskip("tensorflow")
    mic = build_mic_audit_model(
        max_length=6,
        species_count=2,
        model_dim=8,
        convolution_filters=8,
        kernel_size=3,
        species_embedding_dim=4,
        dense_units=8,
        dropout=0.0,
    )
    hc50 = build_hc50_audit_model(
        max_length=6,
        model_dim=8,
        convolution_filters=8,
        kernel_size=3,
        dense_units=8,
        dropout=0.0,
    )
    probabilities = tf.one_hot(
        tf.constant([[1, 2, 3, 4, 0, 0]], dtype=tf.int32),
        21,
    )
    lengths = tf.constant([4], dtype=tf.int32)

    assert mic([probabilities, lengths, tf.constant([0])]).shape == (1, 1)
    assert hc50([probabilities, lengths]).shape == (1, 1)
    assert any("conv" in layer.name for layer in mic.layers)
    assert not any("transformer" in layer.name for layer in mic.layers)


def test_similarity_group_bootstrap_handles_array_attrs_and_is_repeatable():
    rows = pd.DataFrame(
        {
            "Sequence": ["AAAA", "CCCC", "DDDD", "EEEE", "FFFF", "GGGG"],
            "Species": ["EC", "PA", "EC", "PA", "EC", "PA"],
            "SimilarityGroup": [0, 0, 1, 1, 2, 2],
            "StandardizedTarget": np.arange(6, dtype=float),
        }
    )
    rows.attrs["normalization"] = (
        np.asarray([0.0, 1.0]),
        np.asarray([1.0, 2.0]),
    )

    first = _bootstrap_similarity_groups(
        rows,
        seed=17,
        required_column="Species",
    )
    repeated = _bootstrap_similarity_groups(
        rows,
        seed=17,
        required_column="Species",
    )

    assert first["Sequence"].tolist() == repeated["Sequence"].tolist()
    assert set(first["Species"]) == {"EC", "PA"}
    assert set(first.attrs) == {"bootstrap"}
    assert first.attrs["bootstrap"]["sampled_group_draws"] == 3
    assert "normalization" in rows.attrs


def test_qmap_manifest_keeps_fixed_test_and_drops_similar_rows():
    rows = pd.DataFrame(
        {
            "Sequence": ["ACDE", "FGHI", "KLMN", "PQRS", "TVWY", "RRKK"],
            "Log10HC50_uM": np.arange(6, dtype=float),
        }
    )
    manifest = pd.DataFrame(
        {
            "Sequence": rows["Sequence"],
            "Role": [
                "test",
                "excluded_similar",
                "development",
                "development",
                "development",
                "development",
            ],
        }
    )

    splits = _benchmark_aware_splits(
        rows,
        benchmark_manifest=manifest,
        split_config={
            "train_fraction": 0.5,
            "validation_fraction": 0.5,
            "seed": 11,
            "similarity_kmer_size": 2,
            "similarity_jaccard_threshold": 1.0,
        },
    )

    assert splits["test"]["Sequence"].tolist() == ["ACDE"]
    used_sequences = set().union(
        *(set(frame["Sequence"]) for frame in splits.values())
    )
    assert "FGHI" not in used_sequences
    assert splits["train"].attrs["benchmark"]["excluded_similar_rows"] == 1


def test_support_artifact_uses_labeled_training_embeddings(tmp_path):
    mic = build_mic_model(
        physicochemical_mean=np.zeros(27),
        physicochemical_variance=np.ones(27),
        max_length=6,
        species_count=2,
        species_embedding_dim=4,
        **_model_parameters(),
    )
    hc50 = build_hc50_model(max_length=6, **_model_parameters())
    training = pd.DataFrame(
        {
            "Sequence": ["ACDE", "FGHI", "KLMN", "PQRS"],
            "SimilarityGroup": [0, 1, 2, 3],
        }
    )
    calibration = pd.DataFrame(
        {
            "Sequence": ["ACDF", "FGHK"],
            "SimilarityGroup": [4, 5],
        }
    )
    path = tmp_path / "support.npz"

    metadata = _build_support_artifact(
        path,
        mic_models=[mic],
        hc50_models=[hc50],
        mic_train=training,
        mic_calibration=calibration,
        hc50_train=training,
        hc50_calibration=calibration,
        max_length=6,
        batch_size=2,
        reference_count=3,
        k=1,
        quantile=0.95,
        seed=5,
    )

    with np.load(path, allow_pickle=False) as artifact:
        assert artifact["mic_reference_embeddings"].shape == (1, 3, 8)
        assert artifact["hc50_reference_embeddings"].shape == (1, 3, 8)
        assert artifact["mic_distance_thresholds"][0] > 0.0
    assert metadata["reference_source"].startswith("property-specific")


def test_robust_objectives_are_pessimistic_saturating_and_differentiable(
    tmp_path,
):
    tf = pytest.importorskip("tensorflow")
    mic_paths = []
    hc50_paths = []
    for index, bias in enumerate((-1.0, 1.0)):
        mic = build_mic_model(
            physicochemical_mean=np.zeros(27),
            physicochemical_variance=np.ones(27),
            max_length=6,
            species_count=2,
            species_embedding_dim=4,
            **_model_parameters(),
        )
        output = mic.get_layer("standardized_log10_mic")
        kernel, output_bias = output.get_weights()
        output.set_weights([np.zeros_like(kernel), np.full_like(output_bias, bias)])
        path = tmp_path / f"mic_{index}.keras"
        mic.save(path)
        mic_paths.append(path)
    for index, bias in enumerate((1.0, 3.0)):
        hc50 = build_hc50_model(max_length=6, **_model_parameters())
        output = hc50.get_layer("standardized_log10_hc50")
        kernel, output_bias = output.get_weights()
        output.set_weights([np.zeros_like(kernel), np.full_like(output_bias, bias)])
        path = tmp_path / f"hc50_{index}.keras"
        hc50.save(path)
        hc50_paths.append(path)
    mic_metadata = tmp_path / "mic.json"
    hc50_metadata = tmp_path / "hc50.json"
    mic_metadata.write_text(
        json.dumps(
            {
                "species_order": ["EC", "PA"],
                "max_length": 6,
                "normalization": {
                    "mean_by_species": [0.0, 0.0],
                    "std_by_species": [1.0, 1.0],
                },
                "broad_spectrum_aggregation": {
                    "mean_weight": 0.7,
                    "weakest_weight": 0.3,
                },
            }
        ),
        encoding="utf-8",
    )
    hc50_metadata.write_text(
        json.dumps(
            {
                "max_length": 6,
                "normalization": {"mean": 0.0, "std": 1.0},
            }
        ),
        encoding="utf-8",
    )
    support = tmp_path / "support.npz"
    mic_references = np.zeros((2, 5, 8), dtype=np.float32)
    hc50_references = np.zeros((2, 5, 8), dtype=np.float32)
    mic_references[:, :, 0] = 1.0
    hc50_references[:, :, 0] = 1.0
    np.savez_compressed(
        support,
        mic_reference_embeddings=mic_references,
        hc50_reference_embeddings=hc50_references,
        mic_distance_thresholds=np.asarray([0.01, 0.01], dtype=np.float32),
        hc50_distance_thresholds=np.asarray([0.01, 0.01], dtype=np.float32),
    )
    predictor = DifferentiablePropertyPredictor(
        mic_model_paths=mic_paths,
        mic_metadata_path=mic_metadata,
        hc50_model_paths=hc50_paths,
        hc50_metadata_path=hc50_metadata,
        support_path=support,
        objective_config=RobustObjectiveConfig(
            mic_target_um=1.0,
            hc50_target_um=1.0,
            uncertainty_weight=1.0,
            ood_penalty_weight=0.25,
            support_k=2,
        ),
    )
    result = predictor.predict(["ACDE"])

    assert result.log10_mic_by_species[0, 0] == pytest.approx(0.0, abs=1e-5)
    assert result.robust_log10_mic_by_species[0, 0] == pytest.approx(
        1.0,
        abs=1e-5,
    )
    assert result.log10_hc50[0] == pytest.approx(2.0, abs=1e-5)
    assert result.robust_log10_hc50[0] == pytest.approx(1.0, abs=1e-5)
    assert result.mic_target_loss[0] == pytest.approx(1.0, abs=1e-5)
    assert result.hc50_target_loss[0] == pytest.approx(0.0, abs=1e-7)
    assert result.mic_ood_penalty[0] > 0.0
    assert result.hc50_ood_penalty[0] > 0.0

    logits = tf.Variable(tf.zeros((1, 6, 21), dtype=tf.float32))
    with tf.GradientTape() as tape:
        probabilities = tf.nn.softmax(logits, axis=-1)
        loss = tf.reduce_sum(
            predictor.guidance_objectives(
                probabilities,
                tf.constant([4], dtype=tf.int32),
            )
        )
    gradient = tape.gradient(loss, logits)
    assert gradient is not None
    assert bool(tf.reduce_all(tf.math.is_finite(gradient)))


def test_regression_metrics_include_rank_correlation():
    result = regression_metrics(
        np.asarray([1.0, 2.0, 3.0]),
        np.asarray([1.1, 1.9, 3.2]),
    )

    assert result["n"] == 3
    assert result["spearman_r"] == pytest.approx(1.0)


def test_stratified_metrics_expose_length_and_charge_extrapolation():
    rows = pd.DataFrame(
        {
            "Sequence": [
                "ACFGILMNPQ",
                "ACFGILMNPQRSTVW",
                "KK" + "A" * 18,
                "K" * 6 + "A" * 24,
                "K" * 9 + "A" * 29,
                "A" * 45,
            ]
        }
    )
    observed = np.arange(6, dtype=np.float64)
    predicted = observed + 1.0

    metrics = _stratified_regression_metrics(rows, observed, predicted)

    assert metrics["by_length_aa"]["5-10"]["n"] == 1
    assert metrics["by_length_aa"]["11-19"]["n"] == 1
    assert metrics["by_length_aa"]["36-40"]["n"] == 1
    assert metrics["by_length_aa"]["41-60"]["mae"] == pytest.approx(1.0)
    assert metrics["by_net_charge"]["(4,8]"]["n"] == 1
    assert metrics["by_net_charge"][">8"]["n"] == 1


def test_scalar_regressor_training_runs():
    model = build_hc50_model(max_length=6, **_model_parameters())
    train = pd.DataFrame(
        {
            "Sequence": ["ACDE", "FGHI", "KLMN", "PQRS", "TVWY", "RRKK"],
            "StandardizedTarget": [-1.0, -0.5, 0.0, 0.5, 1.0, 0.0],
        }
    )
    validation = pd.DataFrame(
        {
            "Sequence": ["ACDF", "GHIK"],
            "StandardizedTarget": [0.0, 0.5],
        }
    )
    history = train_regressor(
        model,
        train,
        validation,
        max_length=6,
        species_to_index=None,
        epochs=2,
        batch_size=3,
        learning_rate=1e-3,
        huber_delta=1.0,
        ranking_weight=0.05,
        ranking_minimum_difference=0.1,
        patience=2,
        min_delta=0.0,
        gradient_clip_norm=1.0,
        seed=5,
        verbose=0,
    )

    assert len(history) == 2
    assert all(np.isfinite(row["val_loss"]) for row in history)
    assert all(np.isfinite(row["consistency_loss"]) for row in history)
    assert all(np.isfinite(row["val_consistency_loss"]) for row in history)


def test_parallel_property_failure_stops_other_workers(tmp_path, monkeypatch):
    import stch_amp.train_properties as training

    processes = []

    class Process:
        def __init__(self, command, *, env, stdout, stderr):
            self.device = env["CUDA_VISIBLE_DEVICES"]
            self.command = command
            self.result = 1 if not processes else None
            self.terminated = False
            self.waited = False
            processes.append(self)

        def poll(self):
            return self.result

        def terminate(self):
            self.terminated = True
            self.result = -15

        def wait(self, timeout=None):
            self.waited = True
            return self.result

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(training.subprocess, "Popen", Process)
    config = {"training": {"seed": 1, "mic_ensemble_seeds": [1, 2, 3],
                           "hc50_ensemble_seeds": [4, 5, 6], "output_dir": str(tmp_path)}}
    with pytest.raises(RuntimeError, match="exited 1"):
        training._run_member_jobs(str(tmp_path / "config.json"), config, tmp_path)
    assert [process.device for process in processes] == ["0", "1", "2", "3"]
    assert all(process.terminated for process in processes[1:])
    assert all(process.waited for process in processes)
