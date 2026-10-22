from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stch_amp.predictors.property_model import (
    DEFAULT_SPECIES,
    DifferentiablePropertyPredictor,
    RobustObjectiveConfig,
    build_hc50_model,
    load_hc50_rows,
    load_mic_rows,
    pairwise_ranking_loss,
    regression_metrics,
    smooth_target_loss,
    smooth_worst_log_gap,
)
from stch_amp.train_properties import (
    _prepare_mic_splits,
    _prepare_hc50_splits,
    _bootstrap_similarity_groups,
    _build_hc50_support_artifact,
    _soften_model_inputs,
    _stratified_regression_metrics,
    train_regressor,
)


def _test_mic_model(*, max_length, species_count, model_dim=8, dense_units=8, dropout=0., **unused):
    """Small soft-input fixture for generic prediction, loss and reload checks."""
    from tensorflow import keras
    from stch_amp.predictors.property_model import ExpectedTokenEmbedding, LengthMask
    from stch_amp.vae.seq_vae import MaskedMeanPooling

    probabilities = keras.Input((max_length, 21))
    lengths = keras.Input((), dtype="int32")
    species = keras.Input((), dtype="int32")
    states = ExpectedTokenEmbedding(max_length, model_dim)(probabilities)
    mask = LengthMask(max_length)(lengths)
    pooled = MaskedMeanPooling()(states, mask=mask)
    pooled = keras.layers.LayerNormalization(epsilon=1e-6, name="mic_output_norm")(pooled)
    strain = keras.layers.Embedding(species_count, 4)(species)
    combined = keras.layers.Concatenate()([pooled, strain])
    combined = keras.layers.Dense(dense_units, activation="gelu", name="mic_dense")(combined)
    combined = keras.layers.Dropout(dropout)(combined)
    output = keras.layers.Dense(1, name="standardized_log10_mic")(combined)
    return keras.Model([probabilities, lengths, species], output)


def _model_parameters() -> dict[str, int | float]:
    return {
        "model_dim": 8,
        "num_heads": 2,
        "feed_forward_dim": 12,
        "transformer_blocks": 1,
        "dense_units": 8,
        "dropout": 0.0,
    }


def test_property_training_rejects_non_measured_mode_before_starting_workers(monkeypatch):
    from stch_amp import train_properties as training

    monkeypatch.setattr(training, "parse_args", lambda: SimpleNamespace(config="unused.json", member=None))
    monkeypatch.setattr(training, "load_config", lambda path: ({"data": {"mode": "unsupported"}}, Path.cwd()))
    monkeypatch.setattr(training, "_run_hc50_jobs", lambda *args: pytest.fail("Invalid label mode started workers"))
    with pytest.raises(ValueError, match="Only measured-label"):
        training.main()


@pytest.mark.parametrize("invalid_kind", ["mic", "hc50"])
def test_predictor_rejects_non_measured_artifacts_before_loading_weights(tmp_path, invalid_kind):
    model_path = tmp_path / "model.keras"
    support_path = tmp_path / "support.npz"
    model_path.touch()
    support_path.touch()
    metadata = {}
    for kind in ("mic", "hc50"):
        path = tmp_path / f"{kind}.json"
        value = {"target_kind": "unsupported"} if kind == invalid_kind else {}
        path.write_text(json.dumps(value), encoding="utf-8")
        metadata[kind] = path
    with pytest.raises(ValueError, match="Only measured-label predictor artifacts"):
        DifferentiablePropertyPredictor(mic_model_paths=[model_path],
            mic_metadata_path=metadata["mic"], hc50_model_paths=[model_path],
            hc50_metadata_path=metadata["hc50"], support_path=support_path)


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


def test_regression_ranking_threshold_can_use_raw_log_units():
    tf = pytest.importorskip("tensorflow")
    from stch_amp.predictors.property_model import regression_loss

    standardized = tf.constant([0.0, 0.0])
    predictions = tf.constant([0.0, 0.0])
    _, _, below_threshold = regression_loss(
        standardized, predictions, huber_delta=1.0, ranking_weight=0.2,
        ranking_minimum_difference=0.15,
        ranking_targets_raw=tf.constant([1.0, 1.1]),
        ranking_predictions_raw=tf.constant([1.0, 1.1]),
    )
    _, _, above_threshold = regression_loss(
        standardized, predictions, huber_delta=1.0, ranking_weight=0.2,
        ranking_minimum_difference=0.15,
        ranking_targets_raw=tf.constant([1.0, 1.3]),
        ranking_predictions_raw=tf.constant([1.0, 1.3]),
    )
    assert float(below_threshold.numpy()) == 0.0
    assert float(above_threshold.numpy()) > 0.0


@pytest.mark.parametrize(
    ("initialization_kind", "expected_error"),
    [
        ("random", FileNotFoundError),
        ("existing_model", ValueError),
        ("qmap_pretrained", ValueError),
        ("incomplete", ValueError),
        ("qmap_without_paths", ValueError),
    ],
)
def test_main_rejects_legacy_initialization_before_loading_data(
    tmp_path, monkeypatch, initialization_kind, expected_error,
):
    from stch_amp import train_properties as training

    config_path = Path(__file__).parents[1] / "configs/property_model.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    initial = tmp_path / "initial.keras"
    initial.write_bytes(b"initialization artifact for path and checksum validation")
    paths = {}
    if initialization_kind in {"existing_model", "qmap_pretrained", "incomplete"}:
        seeds = config["training"]["mic_ensemble_seeds"]
        paths = {str(seed): str(initial) for seed in seeds}
        if initialization_kind == "incomplete":
            del paths[str(seeds[-1])]
    config["model"].update(
        pretrained_encoder_path=None,
        mic_initial_model_paths=paths,
        mic_pretraining=(
            {} if initialization_kind.startswith("qmap_") else None
        ),
    )
    config["training"]["output_dir"] = str(tmp_path / "experiment/training/properties")
    snapshot = tmp_path / "experiment/intermediate/reproducibility/input_configs/iterative_generation.json"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("{}")
    config["data"]["split_manifest"] = str(tmp_path / "missing_manifest.csv")
    monkeypatch.setattr(
        training, "parse_args", lambda: SimpleNamespace(member=None, config="unused.json"),
    )
    monkeypatch.setattr(training, "load_config", lambda path: (config, tmp_path))
    monkeypatch.setattr(training, "_run_hc50_jobs", lambda *args: None)
    monkeypatch.setattr(training, "configure_visible_gpus", lambda *args: None)
    monkeypatch.setattr(training, "set_global_determinism", lambda *args: None)

    # Fresh ProtT5 initialization reaches data checks; legacy MIC modes stop first.
    message = (
        "MIC split manifest was not found"
        if expected_error is FileNotFoundError
        else "legacy MIC initialization is unsupported"
    )
    with pytest.raises(expected_error, match=message):
        training.main()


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
    mic = _test_mic_model(max_length=6, species_count=species_count, **_model_parameters())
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
        hc50_model_paths=[hc50_path],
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
    splits = _prepare_mic_splits(
        rows, species=species, benchmark_manifest=manifest,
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
        )


@pytest.mark.parametrize("include_species", [False, True])
def test_mic_rejects_legacy_development_test_manifest(include_species):
    species = ("EC",)
    rows = pd.DataFrame({
        "Sequence": ["AAAAA", "CCCCC", "DDDDD"], "Species": ["EC"] * 3,
        "MIC_uM": [10.0] * 3, "Log10MIC_uM": [1.0] * 3,
    })
    manifest = rows[["Sequence", "Species"]].copy()
    manifest["Role"] = ["development", "excluded_similar", "test"]
    if not include_species:
        manifest = manifest.drop(columns="Species")
    with pytest.raises(ValueError, match="esAMPMIC split manifest"):
        _prepare_mic_splits(rows, species=species, benchmark_manifest=manifest)


def test_support_artifact_uses_labeled_training_embeddings(tmp_path):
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

    metadata = _build_hc50_support_artifact(
        path,
        hc50_models=[hc50],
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
        assert artifact["hc50_reference_embeddings"].shape == (1, 3, 8)
        assert artifact["hc50_distance_thresholds"][0] > 0.0
    assert metadata["reference_source"].startswith("property-specific")
    assert metadata["calibration_split"] == "validation"
    assert metadata["calibration_count"] == 2


@pytest.mark.parametrize("kind", ["mic", "hc50"])
def test_support_thresholds_use_unique_validation_queries_per_member(tmp_path, monkeypatch, kind):
    import stch_amp.train_properties as training

    train = pd.DataFrame({"Sequence": ["AAAA", "CCCC", "DDDD"], "SimilarityGroup": [0, 1, 2]})
    validation = pd.DataFrame({"Sequence": ["EEEE", "FFFF", "EEEE", "AAAA", "GGGG"]})
    vectors = {"AAAA": [1., 0.], "CCCC": [0., 1.], "DDDD": [-1., 0.],
               "EEEE": [.8, .6], "FFFF": [-.6, .8]}
    calls = []

    def features(model, sequences, **kwargs):
        calls.append(tuple(sequences))
        return np.asarray([([0., -1.] if model == 1 and seq in {"EEEE", "FFFF"}
                            else vectors[seq]) for seq in sequences], np.float32)

    monkeypatch.setattr(training, "_feature_extractor", lambda model, layer: model)
    monkeypatch.setattr(training, "mic_support_layer_name", lambda model: "mic_output_norm")
    monkeypatch.setattr(training, "_feature_embeddings", features)
    path = tmp_path / f"{kind}_support.npz"

    def save(rows):
        if kind == "mic":
            np.savez_compressed(path, hc50_reference_embeddings=np.ones((1, 3, 2)),
                                hc50_distance_thresholds=np.asarray([.2], np.float32))
            return training._save_prott5_support([0, 1], object(), train, rows,
                {"support_reference_count": 3, "support_k": 2, "batch_size": 2}, path, path,
                test_sequences=("GGGG",))
        return training._build_hc50_support_artifact(path, hc50_models=[0, 1], hc50_train=train,
            hc50_calibration=rows, max_length=40, batch_size=2, reference_count=3, k=2,
            quantile=.95, seed=131, test_sequences=("GGGG",))

    metadata = save(validation)
    with np.load(path) as artifact:
        thresholds = artifact[f"{kind}_distance_thresholds"].copy()
        for member, references in enumerate(artifact[f"{kind}_reference_embeddings"]):
            expected_references = np.asarray([vectors[seq] for seq in train.Sequence])
            assert set(map(tuple, references)) == set(map(tuple, expected_references))
            queries = np.asarray([vectors[seq] if member == 0 else [0., -1.]
                                  for seq in ("EEEE", "FFFF")])
            distances = np.linalg.norm(queries[:, None] - references[None], axis=-1)
            expected = np.quantile(np.sort(distances, axis=1)[:, :2].mean(axis=1), .95)
            assert thresholds[member] == pytest.approx(expected, rel=1e-6)
        if kind == "mic":
            np.testing.assert_array_equal(artifact["hc50_distance_thresholds"], np.asarray([.2], np.float32))
    assert thresholds[0] != thresholds[1]
    assert calls[1::2] == [("EEEE", "FFFF"), ("EEEE", "FFFF")]
    assert metadata["calibration_count"] == 2
    assert metadata["excluded_train_overlap"] == metadata["excluded_test_overlap"] == 1
    clean = save(pd.DataFrame({"Sequence": ["FFFF", "EEEE"]}))
    assert clean["calibration_sequence_sha256"] == metadata["calibration_sequence_sha256"]
    with np.load(path) as artifact:
        np.testing.assert_array_equal(thresholds, artifact[f"{kind}_distance_thresholds"])


def test_support_calibration_filters_invalid_and_overlapping_sequences():
    from stch_amp.train_properties import _support_calibration_sequences
    train = pd.DataFrame({"Sequence": ["AAAA", "CCCC"]})
    validation = pd.DataFrame({"Sequence": ["AAAA", "EEEE", "EEEE", "FFFF", "GGGG", "XXXX", "A" * 41, 1234]})
    sequences, metadata = _support_calibration_sequences(train, validation,
        test_sequences=("GGGG",), max_length=40)
    assert sequences == ("EEEE", "FFFF")
    assert metadata["excluded_test_overlap"] == metadata["excluded_train_overlap"] == 1
    assert metadata["excluded_invalid_or_length"] == 3


@pytest.mark.parametrize("change", ["missing_column", "invalid_role", "changed_mic_roles"])
def test_support_split_manifests_are_checked_before_calibration(tmp_path, change):
    from stch_amp.train_properties import _load_support_splits
    properties = tmp_path / "training/properties"
    properties.mkdir(parents=True)
    mic = pd.DataFrame({"Sequence": ["AAAA", "EEEE", "GGGG"], "Species": ["EC"] * 3,
                        "Split": ["train", "validation", "test"]})
    hc50 = pd.DataFrame({"Sequence": ["CCCC", "FFFF", "IIII"], "SimilarityGroup": [0, 1, 2],
                         "Split": ["train", "validation", "test"]})
    splits = {role: mic.loc[mic.Split.eq(role)].copy() for role in ("train", "validation", "test")}
    if change == "missing_column":
        hc50 = hc50.drop(columns="SimilarityGroup")
    elif change == "invalid_role":
        hc50.loc[0, "Split"] = "unknown"
    else:
        mic.loc[1, "Split"] = "train"
    mic.to_csv(properties / "mic_split_manifest.csv", index=False)
    hc50.to_csv(properties / "hc50_split_manifest.csv", index=False)
    with pytest.raises(ValueError, match="support|splits"):
        _load_support_splits(tmp_path, splits)


@pytest.mark.parametrize("sequences", [[], ["EEEE"], ["AAAA", "GGGG"], ["EEEE", None]])
def test_support_calibration_rejects_missing_or_insufficient_validation(sequences):
    from stch_amp.train_properties import _support_calibration_sequences
    with pytest.raises(ValueError, match="validation"):
        _support_calibration_sequences(pd.DataFrame({"Sequence": ["AAAA"]}),
            pd.DataFrame({"Sequence": sequences}), test_sequences=("GGGG",), max_length=40)


def test_support_calibration_rejects_insufficient_references_and_nonfinite_distances(tmp_path):
    from stch_amp.train_properties import _save_prott5_support, _knn_distances
    with pytest.raises(ValueError, match="cover k"):
        _save_prott5_support([object()], object(), pd.DataFrame({"Sequence": ["AAAA"]}),
            pd.DataFrame({"Sequence": ["EEEE", "FFFF"]}), {"support_k": 2},
            tmp_path / "unused.npz", tmp_path / "output.npz")
    with pytest.raises(ValueError, match="finite"):
        _knn_distances(np.asarray([[np.nan, 0.]]), np.asarray([[1., 0.]]), k=1)


def test_support_knn_excludes_self_only_when_requested():
    from stch_amp.train_properties import _knn_distances
    references = np.asarray([[1., 0.], [0., 1.], [-1., 0.]])
    np.testing.assert_array_equal(_knn_distances(references, references, k=1), np.zeros(3))
    distances = _knn_distances(references, references, k=1,
                               excluded_reference_indices=np.asarray([0, -1, 2]))
    np.testing.assert_allclose(distances, [np.sqrt(2), 0., np.sqrt(2)])
    with pytest.raises(ValueError, match="Excluded reference indices"):
        _knn_distances(references, references, k=1,
                       excluded_reference_indices=np.asarray([0, 1, 3]))


def test_robust_objectives_are_pessimistic_smooth_and_differentiable(
    tmp_path,
):
    tf = pytest.importorskip("tensorflow")
    mic_paths = []
    hc50_paths = []
    for index, bias in enumerate((-1.0, 1.0)):
        mic = _test_mic_model(max_length=6, species_count=2, **_model_parameters())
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


def test_continuous_calibration_centers_actual_smooth_worst_species(tmp_path):
    import tensorflow as tf
    mic, hc = tmp_path / "mic.csv", tmp_path / "hc.csv"
    for path, sequences in ((mic, ["ACD", "ACE", "AAA", "CCC"]),
                            (hc, ["KKK", "RRR", "DDD", "EEE"])):
        pd.DataFrame({"Sequence": sequences, "Split": ["validation", "validation", "train", "test"]}).to_csv(path, index=False)
    predictor = object.__new__(DifferentiablePropertyPredictor)
    predictor.max_length = 40
    predictor.objective_config = RobustObjectiveConfig(version="continuous_mic_v2")
    predictor._objective_species_indices = np.arange(3)
    predictor.cache_signature = {"model": "synthetic"}
    species = np.array([[0., 1., 2.], [.3, .6, .9]])
    predictor.predict = lambda seqs: SimpleNamespace(
        robust_log10_mic_by_species=species, robust_broad_log10_mic=np.array([100., 200.]),
        robust_log10_hc50=np.array([2., 2.]),
    )
    result = predictor.calibrate_objective_scales(mic_manifest_path=mic, hc50_manifest_path=hc, minimum_scale=.01)
    values = smooth_worst_log_gap(tf.constant(species), temperature=.05).numpy()
    assert predictor.objective_config.mic_center == pytest.approx(np.median(values))
    assert predictor.objective_config.mic_scale == pytest.approx(np.subtract(*np.quantile(values, [.75,.25])))
    assert predictor.objective_config.hc50_scale == .1
    assert result["calibration"]["mic"]["median"] == pytest.approx(np.median(values))
    with pytest.raises(RuntimeError, match="frozen"):
        predictor.calibrate_objective_scales(mic_manifest_path=mic, hc50_manifest_path=hc)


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
                           "hc50_ensemble_seeds": [4, 5, 6, 7, 8, 9], "output_dir": str(tmp_path)}}
    with pytest.raises(RuntimeError, match="exited 1"):
        training._run_hc50_jobs(str(tmp_path / "config.json"), config, tmp_path)
    assert [process.device for process in processes] == ["0", "1", "2", "3"]
    assert all(process.terminated for process in processes[1:])
    assert all(process.waited for process in processes)


def test_prefix_filtered_similarity_has_the_same_exact_threshold_pairs():
    from itertools import combinations
    from stch_amp.sequence.similarity_groups import kmer_jaccard_groups
    alphabet = 'ACDEFG'
    values = [''.join(items) for count in range(1, 7) for items in combinations(alphabet, count)]
    for threshold in (0.5, 0.7, 1.0):
        for i, left in enumerate(values):
            for right in values[i + 1:]:
                labels = kmer_jaccard_groups([left, right], kmer_size=1, jaccard_threshold=threshold, prefix_filter=True).labels
                exact = len(set(left) & set(right)) / len(set(left) | set(right)) >= threshold
                assert bool(labels[0] == labels[1]) == exact
    rng = np.random.default_rng(773)
    sequences = [''.join(rng.choice(list('ACDEFGHIKLMNPQRSTVWY'), 20)) for _ in range(100)]
    sequences += [sequence[:-2] + 'KK' for sequence in sequences]
    old = kmer_jaccard_groups(sequences, kmer_size=3, jaccard_threshold=0.5)
    filtered = kmer_jaccard_groups(sequences, kmer_size=3, jaccard_threshold=0.5, prefix_filter=True)
    np.testing.assert_array_equal(old.labels, filtered.labels)
    assert filtered.candidate_pairs < old.candidate_pairs


def test_low_mic_pairs_exclude_other_species_high_mic_and_different_lengths():
    import tensorflow as tf
    labels = tf.constant(np.log10([4., 12., 18., 40., 3.]), dtype=tf.float32)
    predictions = tf.Variable([.8, -.6, 900., -900., 800.])
    with tf.GradientTape() as tape:
        loss = pairwise_ranking_loss(
            labels, predictions, group_ids=tf.constant([0, 0, 0, 0, 1]),
            minimum_target_difference=.15, activity_maximum=np.log10(20.),
            sequence_lengths=tf.constant([22, 24, 30, 23, 23]),
            pair_mode="low_mic_length_matched",
        )
    gradient = tape.gradient(loss, predictions).numpy()
    assert float(loss) == pytest.approx(float(tf.nn.softplus(1.4)), abs=1e-6)
    assert gradient[0] > 0 and gradient[1] < 0
    np.testing.assert_array_equal(gradient[2:], np.zeros(3))


def test_low_mic_pair_selection_preserves_regression_and_margin_units():
    import tensorflow as tf
    from stch_amp.predictors.property_model import regression_loss
    labels = tf.constant([-.5, .5, 2.])
    predictions = tf.constant([.5, -.5, 1.])
    arguments = dict(huber_delta=1., ranking_weight=.05, ranking_minimum_difference=.15)
    _, original_huber, _ = regression_loss(labels, predictions, **arguments)
    total, huber, ranking = regression_loss(
        labels, predictions, **arguments, ranking_group_ids=tf.constant([0, 0, 0]),
        ranking_targets_raw=tf.constant(np.log10([4., 12., 40.]), tf.float32),
        ranking_predictions_raw=tf.constant([.25, -.25, .5]),
        ranking_activity_max_raw=np.log10(20.), ranking_lengths=tf.constant([22, 24, 23]),
        ranking_pair_mode="low_mic_length_matched",
    )
    assert float(huber) == pytest.approx(float(original_huber))
    assert float(ranking) == pytest.approx(float(tf.nn.softplus(1.)), abs=1e-6)
    assert float(total) == pytest.approx(float(huber + .05 * ranking))


def test_low_mic_pair_loss_is_zero_when_no_pairs_qualify():
    import tensorflow as tf
    loss = pairwise_ranking_loss(
        tf.constant([1.5, 2.]), tf.constant([-.5, .5]),
        group_ids=tf.constant([0, 0]), sequence_lengths=tf.constant([22, 22]),
        activity_maximum=np.log10(20.), pair_mode="low_mic_length_matched",
    )
    assert float(loss) == 0.


def test_low_mic_pair_metrics_report_reversals_ties_and_missing_pairs():
    from stch_amp.predictors.property_model import mic_pair_ranking_metrics
    rows = pd.DataFrame({
        "Sequence": ["A" * 22, "K" * 24, "R" * 30, "L" * 23, "G" * 23],
        "Species": ["SA", "SA", "SA", "SA", "PA"],
        "Log10MIC_uM": np.log10([4., 12., 18., 40., 3.]),
    })
    metrics = mic_pair_ranking_metrics(rows, np.array([1., .5, 20., -10., 10.]))
    assert metrics["SA"]["all_lengths"]["n_pairs"] == 1
    assert metrics["SA"]["all_lengths"]["inversion_fraction"] == 1.
    assert metrics["SA"]["21_to_30_aa"]["n_pairs"] == 1
    assert metrics["PA"]["all_lengths"]["pair_accuracy"] is None
    tied = mic_pair_ranking_metrics(rows, np.zeros(len(rows)))
    assert tied["SA"]["all_lengths"]["pair_accuracy"] == 0.
    assert tied["SA"]["all_lengths"]["tie_fraction"] == 1.


def test_low_mic_pair_metrics_include_decimal_gap_boundary():
    from stch_amp.predictors.property_model import mic_pair_ranking_metrics
    rows = pd.DataFrame({"Sequence": ["A" * 21, "K" * 24],
                         "Species": ["SA", "SA"], "Log10MIC_uM": [.8, .95]})
    assert mic_pair_ranking_metrics(rows, np.array([.8, .95]))["SA"]["all_lengths"]["n_pairs"] == 1


def test_low_mic_pair_training_keeps_rows_and_logs_validation_checks():
    rows = pd.DataFrame({
        "Sequence": ["AAKK", "LLRR", "KKAA", "RRLL"],
        "Species": [DEFAULT_SPECIES[0]] * 4,
        "Log10MIC_uM": np.log10([4., 12., 5., 16.]),
        "SampleWeight": [1., 2., 1., 2.],
        "SimilarityGroup": [0, 0, 1, 1],
    })
    rows["StandardizedTarget"] = (rows.Log10MIC_uM - 1.) / .4
    rows.attrs["normalization"] = (np.ones(3), np.full(3, .4))
    before = rows.copy(deep=True)
    bootstrapped = _bootstrap_similarity_groups(rows, seed=29, required_column="Species")
    model = _test_mic_model(max_length=4, species_count=3, **_model_parameters())
    history = train_regressor(
        model, bootstrapped, rows.copy(), max_length=4,
        species_to_index={name:i for i,name in enumerate(DEFAULT_SPECIES)},
        epochs=1, batch_size=4, learning_rate=.0001, huber_delta=1., ranking_weight=.05,
        ranking_minimum_difference=.1, patience=1, min_delta=0., gradient_clip_norm=1.,
        seed=29, verbose=0, soft_input_consistency_weight=0.,
        mic_ranking_pair_mode="low_mic_length_matched",
        mic_normalization=rows.attrs["normalization"],
    )
    pd.testing.assert_frame_equal(rows, before)
    assert history[0]["training_low_mic_pairs"] > 0
    assert history[0]["training_batches_without_low_mic_pairs"] == 0
    assert history[0]["val_mic_species_0_all_lengths_pair_count"] > 0
    assert 0 <= history[0]["val_mic_species_0_all_lengths_pair_accuracy"] <= 1
    assert np.isfinite(history[0]["val_mic_species_0_mae_log10_um"])


def test_low_mic_pair_rows_reject_refitted_validation_statistics():
    from stch_amp.train_properties import _mic_ranking_rows
    rows = pd.DataFrame({"Species": ["SA"], "Log10MIC_uM": [1.], "StandardizedTarget": [.5]})
    with pytest.raises(ValueError, match="differs from the regression"):
        _mic_ranking_rows(rows, species_to_index={"SA": 0}, means=np.array([1.]), scales=np.array([.4]))


def test_mic_ensemble_mean_and_gradients_reach_latents(tmp_path):
    import tensorflow as tf
    from stch_amp.predictors.property_model import mic_support_layer_name
    tf.keras.utils.set_random_seed(6821)
    paths = []
    for member in range(3):
        model = _test_mic_model(max_length=6, species_count=3, **_model_parameters())
        assert mic_support_layer_name(model) == "mic_output_norm"
        path = tmp_path / f"mic_{member}.keras"
        model.save(path)
        paths.append(path)
    hc = build_hc50_model(max_length=6,**_model_parameters())
    hc.save(tmp_path / "hc.keras")
    means,scales = np.array([1.,1.2,.8],np.float32),np.array([.7,.8,.9],np.float32)
    (tmp_path / "mic.json").write_text(json.dumps({"species_order":list(DEFAULT_SPECIES),"max_length":6,
        "normalization":{"mean_by_species":means.tolist(),"std_by_species":scales.tolist()},
        "broad_spectrum_aggregation":{"mean_weight":.7,"weakest_weight":.3}}))
    (tmp_path / "hc.json").write_text(json.dumps({"max_length":6,"normalization":{"mean":2.,"std":1.}}))
    np.savez_compressed(tmp_path / "support.npz",mic_reference_embeddings=np.ones((3,5,8),np.float32)/np.sqrt(8),
        hc50_reference_embeddings=np.ones((1,5,8),np.float32)/np.sqrt(8),
        mic_distance_thresholds=np.ones(3,np.float32),hc50_distance_thresholds=np.ones(1,np.float32))
    predictor = DifferentiablePropertyPredictor(mic_model_paths=paths,mic_metadata_path=tmp_path / "mic.json",
        hc50_model_paths=[tmp_path / "hc.keras"],hc50_metadata_path=tmp_path / "hc.json",support_path=tmp_path / "support.npz",
        objective_config=RobustObjectiveConfig(ood_penalty_weight=.25))
    logits = tf.Variable(tf.random.normal((2,6,21)))
    with tf.GradientTape(persistent=True) as tape:
        probabilities = tf.nn.softmax(logits,axis=-1)
        components = predictor.objective_components(probabilities,tf.constant([4,6]))
        member_logs = predictor._member_standardized_mic(probabilities,tf.constant([4,6]))*scales+means
        ensemble_total = tf.reduce_sum(components["mic_log"])
        member_totals = tf.unstack(tf.reduce_sum(member_logs, axis=[1, 2]))
    np.testing.assert_allclose(components["mic_log"], tf.reduce_mean(member_logs, axis=0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(components["robust_mic_log"],tf.reduce_mean(member_logs,axis=0)+tf.math.reduce_std(member_logs,axis=0),rtol=1e-5,atol=1e-6)
    gradient = tape.gradient(ensemble_total, logits)
    member_gradients = [tape.gradient(total, logits) for total in member_totals]
    assert all(float(tf.linalg.norm(value)) > 0 for value in member_gradients)
    np.testing.assert_allclose(gradient, tf.reduce_mean(member_gradients, axis=0), rtol=1e-4, atol=1e-6)
    decoder = tf.keras.Sequential([tf.keras.Input((2,)),tf.keras.layers.Dense(6*21),tf.keras.layers.Reshape((6,21))])
    latents = tf.Variable([[.1,.2],[.3,.4]],dtype=tf.float32)
    with tf.GradientTape() as latent_tape:
        soft = tf.nn.softmax(decoder(latents),axis=-1)
        loss = tf.reduce_sum(predictor.guidance_objectives(soft,tf.constant([4,6])))
    latent_gradient = latent_tape.gradient(loss,latents)
    assert latent_gradient is not None and np.isfinite(latent_gradient.numpy()).all()
    assert float(tf.linalg.norm(latent_gradient)) > 0

def test_prott5_bridge_preserves_upstream_and_compiled_chain_gradient():
    import tensorflow as tf
    from stch_amp.predictors.prott5 import tensorflow_embeddings

    class AnalyticWorker:
        def embeddings(self, probabilities, lengths):
            p = np.asarray(probabilities)
            h = np.zeros((*p.shape[:2], 1024), np.float32)
            h[:, :, 0] = p[:, :, 1] ** 2
            return h

        def vjp(self, probabilities, lengths, upstream):
            p = np.asarray(probabilities)
            result = np.zeros_like(p)
            result[:, :, 1] = 2 * p[:, :, 1] * np.asarray(upstream)[:, :, 0]
            return result

    @tf.function(autograph=False)
    def evaluate(x):
        with tf.GradientTape() as tape:
            tape.watch(x)
            p = tf.concat([tf.zeros([1, 40, 1]), tf.broadcast_to(x, [1, 40, 1]),
                           tf.zeros([1, 40, 19])], axis=-1)
            h = tensorflow_embeddings(AnalyticWorker(), p, tf.constant([40]))
            loss = tf.reduce_sum(h[:, :, 0] * tf.range(1, 41, dtype=tf.float32))
        return loss, tape.gradient(loss, x)
    loss, gradient = evaluate(tf.constant(.3))
    assert float(loss) == pytest.approx(.3**2 * 820, rel=1e-6)
    assert float(gradient) == pytest.approx(2 * .3 * 820, rel=1e-6)
    left, _ = evaluate(tf.constant(.299))
    right, _ = evaluate(tf.constant(.301))
    assert float(gradient) == pytest.approx(float((right-left)/.002), rel=1e-4)


def test_prott5_head_masks_padding_and_survives_save_reload(tmp_path):
    import tensorflow as tf
    from stch_amp.vae.seq_vae import TransformerBlock
    from stch_amp.predictors.prott5 import build_mic_head
    model = build_mic_head(3, dense_units=8, dropout=0.)
    blocks = [layer for layer in model.layers if isinstance(layer, TransformerBlock)]
    assert len(blocks) == 3
    assert all(layer.model_dim == 1024 and layer.num_heads == 4
               and layer.feed_forward_dim == 2048 for layer in blocks)
    values = np.random.default_rng(7).normal(size=(2, 40, 1024)).astype(np.float32)
    lengths = np.array([5, 40], np.int32)
    species = np.array([0, 2], np.int32)
    expected = np.asarray(model([values, lengths, species]))
    changed = values.copy(); changed[0, 5:] = 1000
    np.testing.assert_allclose(model([changed, lengths, species]), expected, rtol=1e-5, atol=1e-6)
    swapped = np.asarray(model([values, lengths, species[::-1].copy()]))
    assert not np.allclose(swapped, expected)
    from stch_amp.predictors.property_model import _feature_extractor, mic_support_layer_name
    extractor = _feature_extractor(model, mic_support_layer_name(model))
    features = np.asarray(extractor([values, lengths]))
    assert features.shape == (2, 1024)
    np.testing.assert_allclose(extractor([changed, lengths]), features, rtol=1e-5, atol=1e-6)
    model.trainable = False
    before = [weight.numpy().copy() for weight in model.weights]
    variable = tf.Variable(values)
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(model([
            variable, tf.constant(lengths), tf.constant(species),
        ], training=False))
    gradient = tape.gradient(loss, variable).numpy()
    assert np.isfinite(gradient).all() and np.linalg.norm(gradient[0, :5]) > 0
    np.testing.assert_allclose(gradient[0, 5:], 0., atol=1e-7)
    assert not model.trainable_weights
    for prior, weight in zip(before, model.weights):
        np.testing.assert_array_equal(prior, weight.numpy())
    from stch_amp.predictors.prott5 import tensorflow_embeddings
    from stch_amp.vae.seq_vae import build_sequence_vae
    from stch_amp.sequence.fasta_utils import encode_sequences
    _, encoder, decoder = build_sequence_vae(
        max_length=40, latent_dim=4, model_dim=8, num_heads=2,
        feed_forward_dim=16, num_encoder_blocks=1, num_decoder_blocks=1, dropout=0.,
    )
    worker = SimpleNamespace(
        embeddings=lambda p,n: np.pad(np.asarray(p), ((0,0), (0,0), (0,1003))),
        vjp=lambda p,n,g: np.asarray(g)[:, :, :21],
    )
    tokens = tf.constant(encode_sequences(["ACDEFG", "KLMNPQ"], 40))

    @tf.function(autograph=False)
    def chain_gradient():
        with tf.GradientTape() as tape:
            latent = encoder(tokens, training=False)[2]
            tape.watch(latent)
            probabilities = tf.nn.softmax(decoder(latent, training=False), axis=-1)
            features = tensorflow_embeddings(worker, probabilities, tf.constant(lengths))
            loss = tf.reduce_sum(model([features, tf.constant(lengths), tf.constant(species)]))
        return tape.gradient(loss, [latent, *encoder.trainable_weights, *decoder.trainable_weights])

    gradients = chain_gradient()
    assert all(g is not None and np.isfinite(tf.convert_to_tensor(g).numpy()).all() for g in gradients)
    assert float(tf.linalg.global_norm(gradients)) > 0
    assert not model.trainable_weights
    path = tmp_path / "prott5_head.keras"
    model.save(path)
    restored = tf.keras.models.load_model(path, compile=False)
    np.testing.assert_allclose(restored([values, lengths, species]), expected, rtol=1e-5, atol=1e-6)


def test_mic_mse_uses_raw_log10_scale_and_sample_weights():
    import tensorflow as tf
    from stch_amp.train_properties import _regression_with_consistency
    values = tf.keras.Input((1,))
    model = tf.keras.Model(values, tf.keras.layers.Dense(1, use_bias=False)(values))
    model.layers[-1].set_weights([np.ones((1, 1), np.float32)])
    losses = _regression_with_consistency(
        model, tf.constant([[1.], [2.]]), tf.constant([0., 0.]),
        huber_delta=1., ranking_weight=0., ranking_minimum_difference=.1,
        ranking_group_ids=None, sample_weights=tf.constant([1., 3.]),
        consistency_weight=0., consistency_epsilon=.05, training=False,
        ranking_targets_raw=tf.constant([1., 1.]), ranking_means=tf.constant([1., 1.]),
        ranking_scales=tf.constant([2., 3.]), loss_kind="mse",
    )
    assert float(losses[0]) == pytest.approx((4 + 3*36)/4)
    assert float(losses[2]) == 0.


@pytest.mark.parametrize("hc50_log,expected_gap,expected_gradient", [
    (1.9, .1, -1.), (2., 0., -1.), (2.1, 0., 0.),
])
def test_continuous_mic_objectives_and_hc50_boundary(hc50_log, expected_gap, expected_gradient):
    import tensorflow as tf
    predictor = object.__new__(DifferentiablePropertyPredictor)
    predictor.objective_config = RobustObjectiveConfig(
        version="continuous_mic_v2", uncertainty_weight=0., mic_center=1.,
    )
    predictor.mic_means = np.zeros(3, np.float32)
    predictor.mic_scales = np.ones(3, np.float32)
    predictor._objective_species_indices = np.arange(3)
    predictor.mean_weight, predictor.weakest_weight = .7, .3
    predictor.hc50_mean, predictor.hc50_scale = 0., 1.
    predictor._member_standardized_mic = lambda p, n: tf.repeat(p[None, :, 0, :1], 3, axis=2)
    predictor._member_standardized_hc50 = lambda p, n: p[None, :, 0, 1]
    predictor._mic_feature_extractors = predictor._hc50_feature_extractors = ()
    predictor._mic_support = predictor._hc50_support = None
    predictor._mic_support_thresholds = predictor._hc50_support_thresholds = None
    predictor._support_distance = lambda p, n, **kw: (tf.zeros(tf.shape(n)), tf.zeros(tf.shape(n)))
    inputs = tf.Variable([[[np.log10(mic), hc50_log]] for mic in (8., 4., 2.)], dtype=tf.float32)
    with tf.GradientTape(persistent=True) as tape:
        result = predictor.objective_components(inputs, tf.ones(3, tf.int32))
        mic_loss = tf.reduce_sum(result["objectives"][:, 0])
        hc_loss = tf.reduce_sum(result["objectives"][:, 1])
    f1 = result["objectives"][:, 0].numpy()
    assert np.all(np.diff(f1) < 0) and np.all(f1 < 0)
    np.testing.assert_allclose(tape.gradient(mic_loss, inputs)[:, 0, 0], 1.)
    np.testing.assert_allclose(result["objectives"][:, 1], expected_gap, atol=1e-6)
    np.testing.assert_allclose(tape.gradient(hc_loss, inputs)[:, 0, 1], expected_gradient)


def test_prott5_store_preserves_row_order_without_copying_cache(tmp_path):
    from copy import deepcopy
    from stch_amp.predictors.prott5 import EmbeddingStore
    from stch_amp.train_properties import _model_batch
    path = tmp_path / "embeddings.npy"
    values = np.zeros((2, 40, 1024), np.float16)
    values[0] = 3; values[1] = 7
    np.save(path, values)
    store = EmbeddingStore(path, ["ACDEFG", "KLMNPQ"])
    assert deepcopy(store) is store
    frame = pd.DataFrame({"Sequence": ["KLMNPQ", "ACDEFG"], "Species": ["EC", "SA"],
                          "StandardizedTarget": [0., 1.]})
    frame.attrs["prott5_embeddings"] = store
    inputs, *_ = _model_batch(frame, np.array([0, 1]), max_length=40, species_to_index={"EC": 0, "SA": 1})
    np.testing.assert_array_equal(np.asarray(inputs[0])[:, 0, 0], [7, 3])
    np.testing.assert_array_equal(inputs[2], [0, 1])


def test_current_predictor_training_builds_a_reusable_run_without_history(tmp_path, monkeypatch):
    """Exercise measured-label training/publication with cached synthetic residues."""
    import stch_amp.train_properties as training
    import stch_amp.predictors.prott5 as prott5
    from stch_amp.config_io import prepare_predictor_run, read_json, write_json, file_digest

    configs = Path(__file__).parents[1] / "configs"
    config = read_json(configs / "property_model.json")
    config["project_root"] = str(tmp_path)
    config["model"]["hc50"] = _model_parameters()
    config["model"]["mic"].update(dense_units=8, dropout=0.)
    config["training"].update(epochs=1, batch_size=8, verbose=0,
        mic_ensemble_seeds=[29], hc50_ensemble_seeds=[31], bootstrap_similarity_groups=False,
        support_reference_count=8)
    alphabet = np.asarray(list("ACDEFGHIKLMNPQRSTVWY"))
    rng = np.random.default_rng(512)
    sequences = ["".join(row) for row in rng.choice(alphabet, size=(42, 6))]
    roles = ["train"] * 6 + ["validation"] * 3 + ["test"] * 3
    mic_rows = [{"Sequence": seq, "Species": species, "MIC_uM": 10**(i/4), "Source": "esAMPMIC"}
                for species in config["data"]["species"] for i, seq in enumerate(sequences[:12])]
    mic = tmp_path / "mic.csv"
    pd.DataFrame(mic_rows).to_csv(mic, index=False)
    manifest = tmp_path / "mic_roles.csv"
    pd.DataFrame([{"Sequence": seq, "Species": species, "Role": role}
        for species in config["data"]["species"] for seq, role in zip(sequences[:12], roles)]).to_csv(manifest, index=False)
    hc50 = tmp_path / "hc50.csv"
    pd.DataFrame({"Sequence": sequences[12:], "Source": "HemoPI2",
        "DatasetRole": ["development"] * 24 + ["test"] * 6,
        "HC50_uM": np.geomspace(1, 1000, 30)}).to_csv(hc50, index=False)
    config["data"].update(mic_csv=str(mic), hc50_csv=str(hc50), split_manifest=str(manifest))
    property_config = tmp_path / "property_model.json"
    write_json(property_config, config)
    generation = read_json(configs / "iterative_generation.json")
    generation["project_root"] = str(tmp_path)
    generation_config = tmp_path / "generation.json"
    write_json(generation_config, generation)
    conda = tmp_path / "conda"
    python = conda / "envs/mic_hc50/bin/python"
    python.parent.mkdir(parents=True)
    python.write_bytes(b"test interpreter")
    monkeypatch.setenv("CONDA_EXE", str(conda / "bin/conda"))
    weights = tmp_path / "external/esampmic/prot_t5_xl_half_uniref50_enc/pytorch_model.bin"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"test pretrained encoder")
    experiment = tmp_path / "outputs/experiment_01"
    prepared = prepare_predictor_run(None, experiment, generation_config, write=True,
        master_seed=20261015, vae_config=configs / "pretrain_vae.json",
        activity_config=configs / "measured_activity.json", property_config=property_config)
    snapshot = experiment / "intermediate/reproducibility/input_configs"
    effective_property = snapshot / "property_model.json"
    calls = []

    class Store:
        def lookup(self, selected):
            return np.stack([np.random.default_rng(sum(map(ord, seq))).normal(size=(40, 1024))
                             for seq in selected]).astype(np.float32)

    def embeddings(directory, selected, settings):
        write_json(directory / "manifest.json", {"checkpoint_sha256": file_digest(weights)})
        return Store()

    def hc50_jobs(path, cfg, base):
        calls.append("hc50")
        training._train_hc50_member(cfg, base, 31)

    real_heads = training._train_prott5_mic

    def heads(cfg, base, source, output, **kwargs):
        assert source == experiment
        calls.append("prott5_heads")
        return real_heads(cfg, base, source, output, **kwargs)

    def lora(cfg, base, baseline, output):
        pytest.fail("Default predictor training must keep the original ProtT5 frozen")

    monkeypatch.setattr(prott5, "prepare_embedding_store", embeddings)
    monkeypatch.setattr(training, "_run_hc50_jobs", hc50_jobs)
    monkeypatch.setattr(training, "_train_prott5_mic", heads)
    monkeypatch.setattr(training, "_train_prott5_lora", lora)
    monkeypatch.setattr(training, "parse_args", lambda: SimpleNamespace(config=str(effective_property), member=None))
    training.main()
    assert calls == ["hc50", "prott5_heads"]
    properties = experiment / "training/properties"
    summary = read_json(properties / "training_summary.json")
    assert "lora" not in read_json(properties / "mic_metadata.json")["prott5"]
    assert all("prott5_mic" in path for path in summary["mic_models"])
    assert summary["status"] == "complete"
    assert summary["source_experiment"] == str(experiment)
    assert len(summary["mic_models"]) == len(summary["hc50_models"]) == 1
    for kind in ("mic", "hc50"):
        assert all(Path(path).is_file() for path in summary[f"{kind}_models"])
    assert training.keras.models.load_model(summary["mic_models"][0], compile=False).input_shape[0] == (None, 40, 1024)
    bound = read_json(Path(prepared["generation_config"]))
    assert bound["predictor"]["mic_metadata_path"] == str(properties / "mic_metadata.json")
    assert bound["generation"]["seed"] == 20261016
    assert bound["predictor"]["prott5_dtype"] == "float32"
    assert bound["predictor"]["robust_objectives"]["version"] == "continuous_mic_v2"
    assert bound["tchebycheff"]["augmentation_weight"] == .05
    with np.load(properties / "property_support.npz") as support:
        assert support["mic_reference_embeddings"].shape[0] == 1
        assert support["hc50_reference_embeddings"].shape[0] == 1
    for kind in ("mic", "hc50"):
        region = read_json(properties / f"{kind}_metadata.json")["support_region"]
        assert region["calibration_protocol"] == "train_reference_validation_v1"
        assert region["reference_split"] == "train"
        assert region["calibration_split"] == "validation"
        assert region["calibration_count"] >= 2
        assert region["artifact_sha256"] == file_digest(properties / "property_support.npz")
    original = {path: file_digest(path) for path in properties.rglob("*") if path.is_file()}
    second = tmp_path / "outputs/experiment_02"
    result = prepare_predictor_run(properties, second, generation_config, write=True,
        master_seed=20261016, vae_config=configs / "pretrain_vae.json",
        activity_config=configs / "measured_activity.json", property_config=property_config)
    assert result["predictors_reused"] is True
    assert result["predictor_training_repeated"] is False
    assert result["stage_seeds"]["generation"] == 20261017
    assert {path: file_digest(path) for path in original} == original
    # Standalone MIC finalization reuses saved heads/HC50 weights and rebuilds support locally.
    import shutil
    standalone = tmp_path / "standalone"
    standalone.mkdir()
    for name in ("mic_model_seed_29.keras", "mic_training_log_seed_29.csv", "mic_member_seed_29.json"):
        shutil.copy2(properties / "prott5_mic" / name, standalone / name)
    monkeypatch.setattr(training, "parse_args", lambda: SimpleNamespace(config=str(effective_property),
        prott5_mic=True, source_experiment=experiment, output_dir=standalone, member=None))
    training.main()
    standalone_summary = read_json(standalone / "training_summary.json")
    assert standalone_summary["hc50_models"] == summary["hc50_models"]
    assert standalone_summary["hc50_metadata"] == str(standalone / "hc50_metadata.json")
    assert prepare_predictor_run(standalone, tmp_path / "third_experiment", generation_config)["predictors_reused"]
    assert {path: file_digest(path) for path in original} == original
    # Split changes prevent resuming saved heads with different calibration inputs.
    pending = tmp_path / "pending"
    pending.mkdir()
    shutil.copy2(standalone / "input_signature.json", pending / "input_signature.json")
    hc50_manifest = properties / "hc50_split_manifest.csv"
    hc50_manifest.write_text(hc50_manifest.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inputs changed"):
        real_heads(read_json(effective_property), tmp_path, experiment, pending)
    monkeypatch.setattr(training, "parse_args", lambda: SimpleNamespace(config=str(effective_property), member=None))
    # Default training refuses to overwrite the completed run.
    with pytest.raises(FileExistsError, match="fresh output"):
        training.main()
