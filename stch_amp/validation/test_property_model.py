from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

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
    smooth_target_loss,
    smooth_worst_log_gap,
)
from stch_amp.predictors.pretrain_encoder import build_property_encoder
from stch_amp.train_properties import (
    _benchmark_aware_splits,
    _balanced_mic_batched_indices,
    _mic_physicochemical_statistics,
    _initialize_trainable_weights,
    _prepare_mic_splits,
    _prepare_hc50_splits,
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


def test_hc50_hemopi2_split_preserves_independent_test_and_training_statistics():
    sequences = ["AAAAA", "CCCCC", "DDDDD", "EEEEE", "FFFFF", "GGGGG", "HHHHH", "KKKKK"]
    rows = pd.DataFrame({
        "Sequence": sequences,
        "HC50_uM": [10., 20., 30., 40., 50., 60., 70., 1e6],
        "Source": ["HemoPI2"] * 8,
        "DatasetRole": ["development"] * 7 + ["test"],
    })
    rows["Log10HC50_uM"] = np.log10(rows["HC50_uM"])
    settings = {"train_fraction": .85, "validation_fraction": .15,
                "seed": 31, "similarity_kmer_size": 3, "similarity_jaccard_threshold": .5}
    splits = _prepare_hc50_splits(rows, split_config=settings)
    assert splits["test"]["Sequence"].tolist() == ["KKKKK"]
    assert splits["test"]["HC50_uM"].tolist() == [1e6]
    assert not set(splits["train"].Sequence) & set(splits["validation"].Sequence)
    assert not set(splits["train"].SimilarityGroup) & set(splits["validation"].SimilarityGroup)
    assert splits["train"].attrs["normalization"][0] == pytest.approx(splits["train"].Log10HC50_uM.mean())
    changed = rows.copy()
    changed.loc[7, "HC50_uM"] = 1e12
    changed.loc[7, "Log10HC50_uM"] = 12.
    alternate = _prepare_hc50_splits(changed, split_config=settings)
    assert splits["train"].attrs["normalization"] == alternate["train"].attrs["normalization"]
    mixed = rows.copy()
    mixed.loc[0, "Source"] = "QMAP"
    with pytest.raises(ValueError, match="HemoPI2 data only"):
        _prepare_hc50_splits(mixed, split_config=settings)
    with pytest.raises(ValueError, match="must not repeat"):
        _prepare_hc50_splits(pd.concat([rows, rows.iloc[[0]]]), split_config=settings)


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


def test_mic_initialization_copies_only_trainable_variables(tmp_path):
    tf = pytest.importorskip("tensorflow")
    parameters = _model_parameters()
    source = build_mic_model(
        max_length=6,
        species_count=3,
        physicochemical_mean=np.zeros(27),
        physicochemical_variance=np.ones(27),
        **parameters,
    )
    target = build_mic_model(
        max_length=6,
        species_count=3,
        physicochemical_mean=np.full(27, 4.0),
        physicochemical_variance=np.full(27, 9.0),
        **parameters,
    )
    for index, variable in enumerate(source.trainable_weights, start=1):
        variable.assign(tf.ones_like(variable) * index)
    normalization = target.get_layer("mic_physicochemical_normalization")
    non_trainable_before = [value.numpy().copy() for value in normalization.weights]
    source_path = tmp_path / "qmap_mic.keras"
    source.save(source_path)

    record = _initialize_trainable_weights(target, source_path)

    assert record["copied_trainable_variables"] == len(target.trainable_weights)
    for source_variable, target_variable in zip(
        source.trainable_weights,
        target.trainable_weights,
        strict=True,
    ):
        np.testing.assert_allclose(target_variable.numpy(), source_variable.numpy())
    for before, after in zip(non_trainable_before, normalization.weights, strict=True):
        np.testing.assert_allclose(after.numpy(), before)


def test_qmap_pretraining_excludes_downstream_heldout_sequences(tmp_path, monkeypatch):
    from stch_amp import train_properties as training

    manifest = tmp_path / "official.csv"
    pd.DataFrame({
        "Sequence": ["ACDE", "FGHI", "KLMN"],
        "Role": ["train", "validation", "test"],
    }).to_csv(manifest, index=False)
    rows = pd.DataFrame({"Sequence": ["ACDE", "FGHI", "KLMN", "PQRS"]})
    monkeypatch.setattr(training, "load_mic_rows", lambda *a, **kw: rows)
    monkeypatch.setattr(training, "_prepare_mic_splits", lambda rows, **kw: {"train": rows})
    config = {
        "data": {"split_manifest": str(manifest)},
        "model": {"max_length": 6, "mic_pretraining": {
            "mic_csv": "unused.csv", "split_manifest": str(manifest),
        }},
        "split": {"mic": {}},
    }
    splits = training._qmap_pretraining_splits(config, tmp_path)
    assert set(splits["train"].Sequence) == {"ACDE", "PQRS"}


def test_fresh_mic_worker_pretrains_then_finetunes(tmp_path, monkeypatch):
    from stch_amp import train_properties as training

    config = json.loads((Path(__file__).parents[1] / "configs/property_model.json").read_text())
    output = tmp_path / "properties"
    initial = output / "qmap_pretraining/mic_model_seed_29.keras"
    config["model"].update(
        max_length=6, mic=_model_parameters(),
        mic_initial_model_paths={"29": str(initial)},
    )
    config["training"].update(
        output_dir=str(output), epochs=1, batch_size=3, verbose=0,
        bootstrap_similarity_groups=False,
    )
    frame = pd.DataFrame({
        "Sequence": ["ACDE", "FGHI", "KLMN"],
        "Species": config["data"]["species"],
        "StandardizedTarget": [-0.5, 0.0, 0.5],
    })
    splits = {"train": frame, "validation": frame, "test": frame.iloc[:0]}
    manifest = tmp_path / "official.csv"
    frame.to_csv(manifest, index=False)
    config["data"]["split_manifest"] = str(manifest)
    monkeypatch.setattr(training, "_qmap_pretraining_splits", lambda *a: splits)
    monkeypatch.setattr(training, "load_mic_rows", lambda *a, **kw: frame)
    monkeypatch.setattr(training, "_prepare_mic_splits", lambda *a, **kw: splits)
    initialize = training._initialize_trainable_weights
    copied = []

    def check_initialization(model, path):
        assert path == initial and path.is_file()
        copied.append(initialize(model, path))
        return copied[-1]

    monkeypatch.setattr(training, "_initialize_trainable_weights", check_initialization)
    training._train_member(config, tmp_path, "mic", 29)
    assert len(copied) == 1
    assert copied[0]["copied_trainable_variables"] > 0
    assert (output / "mic_model_seed_29.keras").is_file()
    assert (initial.parent / "mic_training_log_seed_29.csv").is_file()
    assert (output / "mic_training_log_seed_29.csv").is_file()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        training._pretrain_qmap_member(config, tmp_path, 29, initial)
    with pytest.raises(ValueError, match="inside this run"):
        training._pretrain_qmap_member(config, tmp_path, 29, tmp_path / "old.keras")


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


def test_mic_auxiliary_rows_stay_outside_target_validation_and_test():
    target_rows = pd.DataFrame(
        {
            "Sequence": [
                "AAAAA", "CCCCC", "DDDDD", "EEEEE", "FFFFF", "GGGGG",
                "HHHHH", "IIIII", "KKKKK", "LLLLL", "MMMMM", "NNNNN",
            ],
            "Species": ["EC"] * 6 + ["PA"] * 6,
            "MIC_uM": np.linspace(1.0, 12.0, 12),
        }
    )
    target_rows["Log10MIC_uM"] = np.log10(target_rows["MIC_uM"])
    auxiliary_rows = pd.DataFrame(
        {
            "Sequence": ["AAAAA", "PPPPP", "QQQQQ", "RRRRR"],
            "Species": ["KP", "KP", "SE", "SE"],
            "MIC_uM": [1.0, 2.0, 3.0, 4.0],
        }
    )
    auxiliary_rows["Log10MIC_uM"] = np.log10(auxiliary_rows["MIC_uM"])
    manifest = pd.DataFrame(
        {
            "Sequence": [*target_rows["Sequence"], "PPPPP", "QQQQQ", "RRRRR"],
            "Role": [
                "test", "development", "development", "development", "test", "test",
                "development", "development", "development", "development", "test", "test",
                "development", "development", "development",
            ],
        }
    )

    splits = _prepare_mic_splits(
        target_rows,
        species=("EC", "PA"),
        benchmark_manifest=manifest,
        split_config={
            "train_fraction": 0.5,
            "validation_fraction": 0.5,
            "seed": 7,
            "similarity_kmer_size": 2,
            "similarity_jaccard_threshold": 1.0,
        },
        auxiliary_rows=auxiliary_rows,
        auxiliary_species=("KP", "SE"),
        auxiliary_total_weight=0.3,
    )

    held = set(splits["validation"]["Sequence"]).union(splits["test"]["Sequence"])
    auxiliary_train = splits["train"].loc[
        splits["train"]["Split"].eq("train_auxiliary")
    ]
    assert not set(auxiliary_train["Sequence"]).intersection(held)
    assert set(auxiliary_train["Species"]) == {"KP", "SE"}
    assert splits["train"].attrs["model_species"] == ("EC", "PA", "KP", "SE")


def test_mic_uses_esampmic_official_roles_without_resplitting():
    species = ("Escherichia coli", "Staphylococcus aureus", "Pseudomonas aeruginosa")
    sequences = (
        "AAAAA", "CCCCC", "DDDDD",
        "EEEEE", "FFFFF", "GGGGG",
        "HHHHH", "IIIII", "KKKKK",
    )
    roles = ("train", "validation", "test") * 3
    species_column = tuple(
        name for name in species for _ in range(3)
    )
    rows = pd.DataFrame(
        {
            "Sequence": sequences,
            "Species": species_column,
            "MIC_uM": [10.0] * len(sequences),
            "Log10MIC_uM": [1.0] * len(sequences),
        }
    )
    manifest = pd.DataFrame(
        {
            "Sequence": sequences,
            "Species": species_column,
            "Role": roles,
        }
    )

    splits = _prepare_mic_splits(
        rows,
        species=species,
        benchmark_manifest=manifest,
        split_config={
            "train_fraction": 0.9,
            "validation_fraction": 0.1,
            "seed": 29,
            "similarity_kmer_size": 3,
            "similarity_jaccard_threshold": 0.5,
        },
    )

    assert {
        name: set(frame["Sequence"])
        for name, frame in splits.items()
    } == {
        "train": {"AAAAA", "EEEEE", "HHHHH"},
        "validation": {"CCCCC", "FFFFF", "IIIII"},
        "test": {"DDDDD", "GGGGG", "KKKKK"},
    }
    assert splits["train"].attrs["benchmark"]["method"].startswith("esAMPMIC")


def test_mic_grouped_manifest_preserves_cross_species_groups():
    species = ("EC", "SA", "PA")
    sequences = ("AAAAA", "CCCCC", "DDDDD")
    rows = pd.DataFrame(
        {
            "Sequence": [sequence for sequence in sequences for _ in species],
            "Species": list(species) * len(sequences),
            "MIC_uM": [10.0] * 9,
            "Log10MIC_uM": [1.0] * 9,
        }
    )
    manifest = rows[["Sequence", "Species"]].copy()
    manifest["Role"] = [role for role in ("train", "validation", "test") for _ in species]
    manifest["SimilarityGroup"] = [group for group in (0, 1, 2) for _ in species]
    split_config = {
        "train_fraction": 0.9, "validation_fraction": 0.1,
        "seed": 29, "similarity_kmer_size": 3,
        "similarity_jaccard_threshold": 0.5,
    }
    splits = _prepare_mic_splits(
        rows, species=species, benchmark_manifest=manifest,
        split_config=split_config,
    )
    assert splits["train"].attrs["benchmark"]["method"] == (
        "cross-species similarity-group MIC pilot split"
    )
    assert all(frame.SimilarityGroup.nunique() == 1 for frame in splits.values())
    broken = manifest.copy()
    broken.loc[broken.Species.eq("SA") & broken.Role.eq("test"), "SimilarityGroup"] = 0
    with pytest.raises(ValueError, match="cross split roles"):
        _prepare_mic_splits(
            rows, species=species, benchmark_manifest=broken,
            split_config=split_config,
        )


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


def test_robust_objectives_are_pessimistic_smooth_and_differentiable(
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
            mic_scale=2.0,
            hc50_scale=0.5,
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
    assert result.mic_target_loss[0] == pytest.approx(0.2 * np.logaddexp(0, 2.5), abs=1e-5)
    assert result.hc50_target_loss[0] == pytest.approx(0.2 * np.logaddexp(0, -10), abs=1e-7)
    assert result.mic_ood_penalty[0] > 0.0
    assert result.hc50_ood_penalty[0] > 0.0
    assert result.objectives[0, 0] == pytest.approx(
        result.mic_target_loss[0] + result.mic_ood_penalty[0] / 2.0,
    )
    assert result.objectives[0, 1] == pytest.approx(
        result.hc50_target_loss[0] + result.hc50_ood_penalty[0] / 0.5,
    )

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


def test_smooth_target_loss_keeps_gradient_beyond_target_and_is_stable():
    import tensorflow as tf

    gaps = tf.Variable([-1000., -0.3, 0., 0.3, 1000.])
    with tf.GradientTape() as tape:
        losses = smooth_target_loss(gaps, scale=0.5, temperature=0.2)
        total = tf.reduce_sum(losses)
    gradients = tape.gradient(total, gaps).numpy()
    assert np.isfinite(losses.numpy()).all()
    assert np.isfinite(gradients).all()
    assert 0 < gradients[1] < gradients[2] < gradients[3]
    assert gradients[2] == pytest.approx(1.0)
    assert np.all(np.diff(losses.numpy()) > 0)


def test_smooth_worst_mic_gap_focuses_the_weakest_species():
    import tensorflow as tf

    gaps = tf.Variable([[0.0, 0.1, 0.0], [-0.5, -0.5, -0.5]])
    with tf.GradientTape() as tape:
        combined = smooth_worst_log_gap(gaps, temperature=0.05)
        total = tf.reduce_sum(combined)
    gradient = tape.gradient(total, gaps).numpy()

    assert combined.numpy()[0] > np.mean(gaps.numpy()[0])
    assert combined.numpy()[0] < 0.1
    assert combined.numpy()[1] == pytest.approx(-0.5)
    assert gradient[0, 1] > 0.5
    assert gradient[0, 0] == pytest.approx(gradient[0, 2])
    assert gradient[1].tolist() == pytest.approx([1 / 3] * 3)


def test_mic_guidance_aggregation_rejects_unknown_mode():
    with pytest.raises(ValueError, match="mic_guidance_aggregation"):
        RobustObjectiveConfig(mic_guidance_aggregation="unknown")


def test_calibration_uses_only_validation_and_freezes_scales(tmp_path):
    class Predictor(DifferentiablePropertyPredictor):
        def __init__(self):
            self.max_length = 40
            self.objective_config = RobustObjectiveConfig()
            self.cache_signature = {"model": "test-model"}
            self.seen = []

        def predict(self, sequences):
            self.seen.append(list(sequences))
            return SimpleNamespace(
                robust_broad_log10_mic=np.array([1., 3.]),
                robust_log10_hc50=np.array([2., 2.]),
            )

    mic = tmp_path / "mic.csv"
    hc50 = tmp_path / "hc50.csv"
    pd.DataFrame({
        "Sequence": ["ACD", "ACE", "ACE", "ACF", "AAA", "CCC"],
        "Split": ["validation"] * 4 + ["train", "test"],
    }).to_csv(mic, index=False)
    pd.DataFrame({
        "Sequence": ["KKK", "RRR", "AAA", "ACF"],
        "Split": ["validation", "validation", "train", "test"],
    }).to_csv(hc50, index=False)
    predictor = Predictor()
    record = predictor.calibrate_objective_scales(
        mic_manifest_path=mic, hc50_manifest_path=hc50, minimum_scale=0.1,
    )
    assert predictor.seen == [["ACD", "ACE"], ["KKK", "RRR"]]
    assert predictor.objective_config.mic_scale == pytest.approx(1.)
    assert predictor.objective_config.hc50_scale == pytest.approx(0.1)
    assert record["calibration"]["mic"]["excluded_test_overlap"] == 1
    assert record["calibration"]["hc50"]["scale_floor_applied"]
    assert predictor.cache_signature["robust_objectives"]["hc50_scale"] == 0.1
    with pytest.raises(RuntimeError, match="frozen"):
        predictor.calibrate_objective_scales(mic_manifest_path=mic, hc50_manifest_path=hc50)

    rows = pd.read_csv(mic)
    rows.loc[len(rows)] = ["ACD", "train"]
    rows.to_csv(mic, index=False)
    with pytest.raises(ValueError, match="overlap"):
        Predictor().calibrate_objective_scales(mic_manifest_path=mic, hc50_manifest_path=hc50)


def test_mic_calibration_excludes_cross_species_training_sequences(tmp_path):
    class Predictor(DifferentiablePropertyPredictor):
        def __init__(self):
            self.max_length = 40
            self.objective_config = RobustObjectiveConfig()
            self.cache_signature = {"model": "test-model"}
            self.seen = []

        def predict(self, sequences):
            self.seen.append(list(sequences))
            return SimpleNamespace(
                robust_broad_log10_mic=np.array([1., 3.]),
                robust_log10_hc50=np.array([2., 2.]),
            )

    mic = tmp_path / "mic.csv"
    hc50 = tmp_path / "hc50.csv"
    pd.DataFrame({
        "Sequence": ["ACD", "ACD", "ACE", "ACF", "CCC"],
        "Species": ["EC", "PA", "EC", "EC", "EC"],
        "Split": ["train", "validation", "validation", "validation", "test"],
    }).to_csv(mic, index=False)
    pd.DataFrame({
        "Sequence": ["KKK", "RRR"],
        "Split": ["validation", "validation"],
    }).to_csv(hc50, index=False)

    predictor = Predictor()
    record = predictor.calibrate_objective_scales(
        mic_manifest_path=mic, hc50_manifest_path=hc50,
    )
    assert predictor.seen == [["ACE", "ACF"], ["KKK", "RRR"]]
    assert record["calibration"]["mic"]["excluded_train_overlap"] == 1

    rows = pd.read_csv(mic)
    rows.loc[len(rows)] = ["ACE", "EC", "train"]
    rows.to_csv(mic, index=False)
    with pytest.raises(ValueError, match=r"Sequence\+Species pairs overlap"):
        Predictor().calibrate_objective_scales(
            mic_manifest_path=mic, hc50_manifest_path=hc50,
        )


@pytest.mark.parametrize("name", ["mic_scale", "hc50_scale", "target_softplus_temperature", "mic_worst_temperature"])
@pytest.mark.parametrize("value", [0., -1., float("nan"), float("inf")])
def test_smooth_objective_config_rejects_invalid_scales(name, value):
    with pytest.raises(ValueError):
        RobustObjectiveConfig(**{name: value})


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


def test_balanced_mic_batches_have_equal_species_counts():
    rows = pd.DataFrame(
        {
            "Species": ["EC"] * 5 + ["PA"] * 2 + ["SA"],
        }
    )

    batches = _balanced_mic_batched_indices(
        rows,
        6,
        rng=np.random.default_rng(7),
    )

    assert len(batches) == 2
    for indices in batches:
        assert len(indices) == 6
        assert rows.iloc[indices]["Species"].value_counts().to_dict() == {
            "EC": 2,
            "PA": 2,
            "SA": 2,
        }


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
