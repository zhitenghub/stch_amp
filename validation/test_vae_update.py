from __future__ import annotations

from itertools import islice, product
import json

import numpy as np
import pytest
from tensorflow import keras

import amp_iterative_gen.vae.vae_update as vae_update_module
from amp_iterative_gen.vae.property_surrogate import (
    PropertyDataset,
    PropertyScaler,
    PropertySurrogateConfig,
    SurrogateTrainingData,
    build_property_surrogate,
    evaluate_property_surrogate,
    prepare_surrogate_training_data,
    property_dataset_from_records,
)
from amp_iterative_gen.vae.seq_vae import build_sequence_vae
from amp_iterative_gen.vae.vae_update import (
    EliteSelectionConfig,
    VAEUpdateConfig,
    elite_quality_mask,
    select_elite_sequences,
    summarize_proposal_quality,
    update_vae,
)


def test_elite_selection_default_fraction_is_thirty_percent():
    assert EliteSelectionConfig().min_elite_fraction == pytest.approx(0.30)


def test_one_broad_elite_rule_accepts_all_strict_or_two_strict_and_one_near():
    objectives = np.asarray(
        [
            [0.0, -2.0, 0.5],   # All three strict thresholds pass.
            [0.1, -2.0, 0.5],   # MIC misses by 0.1, the other two pass.
            [0.4, -2.0, 0.5],   # MIC is outside the configured near margin.
            [0.1, -1.8, 0.5],   # Two properties miss, so this is not elite.
        ],
        dtype=float,
    )

    assert elite_quality_mask(objectives).tolist() == [True, True, False, False]


def test_proposal_summary_uses_feasibility_and_the_same_elite_definition():
    objectives = np.asarray(
        [
            [0.0, -2.0, 0.5],
            [0.1, -2.0, 0.5],
            [0.4, -2.0, 0.5],
        ],
        dtype=float,
    )
    summary = summarize_proposal_quality(objectives, [True, False, True])

    assert summary == {
        "proposal_count": 3,
        "feasible_count": 2,
        "target_quality_count": 1,
        "target_quality_fraction": pytest.approx(1 / 3),
    }


def test_property_dataset_uses_only_complete_frozen_predictor_outputs():
    dataset = property_dataset_from_records(
        ["ACDEFG", "HIKLMN", "ACDEFG"],
        [
            {"broad_mic_score": 0.5, "hc50_um": 100.0, "p_soluble": 0.7},
            {"broad_mic_score": 0.1, "hc50_um": None, "p_soluble": 0.6},
            {"broad_mic_score": 9.0, "hc50_um": 10.0, "p_soluble": 0.1},
        ],
    )

    assert dataset.sequences == ("ACDEFG",)
    np.testing.assert_allclose(dataset.values, [[0.5, 2.0, 0.7]])


def test_property_dataset_excludes_solrnn_out_of_domain_labels():
    dataset = property_dataset_from_records(
        ["ACDEFG"],
        [
            {
                "broad_activity_score": 0.5,
                "hc50_um": 100.0,
                "p_soluble": 0.7,
                "solrnn_in_domain": False,
            }
        ],
    )

    assert dataset.sequences == ()
    assert dataset.values.shape == (0, 3)


def test_current_decoder_latents_are_prioritized_and_stale_latents_fall_back():
    sequences = ("ACDE", "FGHI", "KLMN", "PQRS", "TVWY", "RRKK")
    values = np.arange(18, dtype=np.float32).reshape(6, 3)
    latents = np.arange(12, dtype=np.float32).reshape(6, 2)
    dataset = PropertyDataset(
        sequences,
        values,
        sampled_latents=latents,
        latent_origin_ids=tuple(f"z-{index}" for index in range(6)),
        source_decoder_ids=("current",) * 4 + ("stale",) * 2,
    )
    data = prepare_surrogate_training_data(
        dataset,
        max_length=8,
        config=PropertySurrogateConfig(
            min_samples=4,
            max_samples=4,
            min_sampled_validation_examples=1,
            similarity_kmer_size=2,
            similarity_jaccard_threshold=0.9,
        ),
        active_decoder_id="current",
    )

    assert data.split_metadata["actual_generation_latents"] == 4
    assert data.split_metadata["encoder_fallback_latents"] == 0
    assert data.split_metadata["stale_decoder_latents_falling_back"] == 0
    assert int(data.train_sampled_latent_mask.sum()) + int(
        data.validation_sampled_latent_mask.sum()
    ) == 4


def test_same_latent_origin_never_crosses_surrogate_split():
    sequences = ("ACDE", "FGHI", "KLMN", "PQRS", "TVWY", "RRKK")
    dataset = PropertyDataset(
        sequences,
        np.arange(18, dtype=np.float32).reshape(6, 3),
        sampled_latents=np.arange(12, dtype=np.float32).reshape(6, 2),
        latent_origin_ids=("shared", "shared", "z2", "z3", "z4", "z5"),
        source_decoder_ids=("decoder",) * 6,
    )
    data = prepare_surrogate_training_data(
        dataset,
        max_length=8,
        config=PropertySurrogateConfig(
            min_samples=6,
            max_samples=6,
            min_sampled_validation_examples=1,
            similarity_kmer_size=2,
            similarity_jaccard_threshold=0.9,
        ),
        active_decoder_id="decoder",
    )

    train = set(data.train_sequences)
    validation = set(data.validation_sequences)
    assert ({"ACDE", "FGHI"} <= train) or ({"ACDE", "FGHI"} <= validation)


def test_surrogate_limits_encoder_fallback_rows_relative_to_actual_latents():
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    sequences = tuple("".join(chars) for chars in islice(product(alphabet, repeat=4), 100))
    sampled_mask = np.asarray([True] * 10 + [False] * 90, dtype=bool)
    dataset = PropertyDataset(
        sequences,
        np.arange(300, dtype=np.float32).reshape(100, 3),
        sampled_latents=np.arange(200, dtype=np.float32).reshape(100, 2),
        sampled_latent_mask=sampled_mask,
        latent_origin_ids=tuple(
            f"z-{index}" if sampled_mask[index] else None for index in range(100)
        ),
        source_decoder_ids=tuple(
            "current" if sampled_mask[index] else None for index in range(100)
        ),
    )

    data = prepare_surrogate_training_data(
        dataset,
        max_length=4,
        config=PropertySurrogateConfig(
            min_samples=4,
            max_samples=100,
            max_fallback_to_sampled_ratio=2.0,
            min_sampled_validation_examples=2,
            similarity_kmer_size=2,
            similarity_jaccard_threshold=1.0,
        ),
        active_decoder_id="current",
    )

    assert data.split_metadata["used_examples"] <= 30
    assert data.split_metadata["actual_generation_latents"] == 10
    assert data.split_metadata["encoder_fallback_latents"] <= 20
    assert data.split_metadata["training_fallback_to_sampled_ratio"] <= 2.0
    assert data.split_metadata["validation_fallback_to_sampled_ratio"] <= 2.0


def test_surrogate_does_not_break_fallback_ratio_to_reach_minimum_size():
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    sequences = tuple(
        "".join(chars) for chars in islice(product(alphabet, repeat=4), 100)
    )
    sampled_mask = np.asarray([True] + [False] * 99, dtype=bool)
    dataset = PropertyDataset(
        sequences,
        np.arange(300, dtype=np.float32).reshape(100, 3),
        sampled_latents=np.arange(200, dtype=np.float32).reshape(100, 2),
        sampled_latent_mask=sampled_mask,
        latent_origin_ids=("z-0",) + (None,) * 99,
        source_decoder_ids=("current",) + (None,) * 99,
    )

    with pytest.raises(ValueError, match="fallback-to-sampled ratio"):
        prepare_surrogate_training_data(
            dataset,
            max_length=4,
            config=PropertySurrogateConfig(
                min_samples=64,
                max_samples=100,
                max_fallback_to_sampled_ratio=3.0,
                min_sampled_validation_examples=1,
                similarity_kmer_size=2,
                similarity_jaccard_threshold=1.0,
            ),
            active_decoder_id="current",
        )


def test_empty_candidate_calibration_has_a_specific_data_error(monkeypatch):
    monkeypatch.setattr(
        vae_update_module,
        "sample_decoder",
        lambda _decoder, latents, _lengths, **_kwargs: [""] * len(latents),
    )

    with pytest.raises(vae_update_module.CandidateCalibrationDataError):
        vae_update_module._sample_candidate_calibration(
            None,
            latent_dim=2,
            center_mean=np.zeros((1, 2), dtype=np.float32),
            center_std=np.ones((1, 2), dtype=np.float32),
            lengths=np.asarray([6], dtype=np.int32),
            sample_count=4,
            local_fraction=0.5,
            local_scale=0.35,
            temperature=0.85,
            seed=17,
            decoder_id="candidate",
        )


class _FakeEncoder:
    def predict(self, tokens, batch_size, verbose):
        del batch_size, verbose
        zeros = np.zeros((len(tokens), 2), dtype=np.float32)
        return zeros, zeros, zeros


class _FakeSurrogate:
    def __init__(self, predictions):
        self.predictions = np.asarray(predictions, dtype=np.float32)

    def predict(self, latents, batch_size, verbose):
        del batch_size, verbose
        return self.predictions[: len(latents)]


def _surrogate_evaluation_data() -> SurrogateTrainingData:
    targets = np.column_stack(
        [np.arange(6, dtype=np.float32)] * 3
    )
    tokens = np.zeros((6, 4), dtype=np.int32)
    return SurrogateTrainingData(
        train_sequences=tuple(f"train-{index}" for index in range(6)),
        validation_sequences=tuple(f"validation-{index}" for index in range(6)),
        train_tokens=tokens,
        validation_tokens=tokens,
        train_targets=targets,
        validation_targets=targets,
        train_sampled_latents=None,
        validation_sampled_latents=None,
        train_sampled_latent_mask=np.zeros(6, dtype=bool),
        validation_sampled_latent_mask=np.zeros(6, dtype=bool),
        scaler=PropertyScaler(np.zeros(3), np.ones(3)),
        split_metadata={},
    )


def test_surrogate_accepts_two_reliable_properties_when_third_is_not_catastrophic():
    data = _surrogate_evaluation_data()
    predictions = data.validation_targets.copy()
    predictions[:, 2] = predictions[::-1, 2]
    metrics = evaluate_property_surrogate(
        _FakeEncoder(),
        _FakeSurrogate(predictions),
        data,
        PropertySurrogateConfig(
            min_passing_properties=2,
            min_property_spearman=0.5,
            max_property_normalized_rmse=0.1,
            min_noncatastrophic_spearman=-1.0,
            max_noncatastrophic_normalized_rmse=10.0,
        ),
    )

    assert metrics["accepted"] is True
    assert metrics["passing_property_count"] == 2


def test_surrogate_rejects_a_catastrophic_third_property():
    data = _surrogate_evaluation_data()
    predictions = data.validation_targets.copy()
    predictions[:, 2] = predictions[::-1, 2]
    metrics = evaluate_property_surrogate(
        _FakeEncoder(),
        _FakeSurrogate(predictions),
        data,
        PropertySurrogateConfig(
            min_passing_properties=2,
            min_property_spearman=0.5,
            max_property_normalized_rmse=0.1,
            min_noncatastrophic_spearman=-0.25,
            max_noncatastrophic_normalized_rmse=10.0,
        ),
    )

    assert metrics["accepted"] is False
    assert metrics["catastrophic_properties"] == ["p_soluble"]


def test_surrogate_requires_actual_generation_latent_subset_to_pass():
    targets = np.column_stack([np.arange(12, dtype=np.float32)] * 3)
    predictions = targets.copy()
    predictions[6:] += 6.0
    tokens = np.zeros((12, 4), dtype=np.int32)
    data = SurrogateTrainingData(
        train_sequences=tuple(f"train-{index}" for index in range(12)),
        validation_sequences=tuple(f"validation-{index}" for index in range(12)),
        train_tokens=tokens,
        validation_tokens=tokens,
        train_targets=targets,
        validation_targets=targets,
        train_sampled_latents=None,
        validation_sampled_latents=np.zeros((12, 2), dtype=np.float32),
        train_sampled_latent_mask=np.zeros(12, dtype=bool),
        validation_sampled_latent_mask=np.asarray(
            [False] * 6 + [True] * 6,
            dtype=bool,
        ),
        scaler=PropertyScaler(np.zeros(3), np.ones(3)),
        split_metadata={},
    )

    metrics = evaluate_property_surrogate(
        _FakeEncoder(),
        _FakeSurrogate(predictions),
        data,
        PropertySurrogateConfig(
            min_sampled_validation_examples=6,
            min_passing_properties=2,
            min_property_spearman=0.5,
            max_property_normalized_rmse=5.0,
            min_noncatastrophic_spearman=-1.0,
            max_noncatastrophic_normalized_rmse=5.0,
        ),
    )

    assert metrics["passing_property_count"] == 3
    assert metrics["actual_generation_latent_validation_required"] is True
    assert metrics["actual_generation_latent_validation"]["accepted"] is False
    assert metrics["accepted"] is False


@pytest.mark.parametrize("nonfinite", [np.nan, np.inf, -np.inf])
def test_nonfinite_source_kl_is_always_rejected(nonfinite):
    config = VAEUpdateConfig(min_kl_per_dimension=0.0)

    assert "source_latent_kl_nonfinite" in vae_update_module._kl_health_reasons(
        nonfinite,
        1.0,
        latent_dim=4,
        config=config,
    )


@pytest.mark.parametrize("nonfinite", [np.nan, np.inf, -np.inf])
def test_nonfinite_updated_kl_is_always_rejected(nonfinite):
    config = VAEUpdateConfig(min_kl_per_dimension=0.0)

    assert "updated_latent_kl_nonfinite" in vae_update_module._kl_health_reasons(
        1.0,
        nonfinite,
        latent_dim=4,
        config=config,
    )


def test_property_loss_updates_encoder_but_keeps_surrogate_frozen(monkeypatch):
    tf = pytest.importorskip("tensorflow")
    _, encoder, decoder = build_sequence_vae(
        max_length=6,
        latent_dim=3,
        model_dim=8,
        num_heads=2,
        feed_forward_dim=12,
        num_encoder_blocks=1,
        num_decoder_blocks=1,
        dropout=0.0,
    )
    latent = keras.Input(shape=(3,))
    surrogate = keras.Model(
        latent,
        keras.layers.Dense(
            3,
            use_bias=False,
            kernel_initializer="ones",
        )(latent),
    )
    tokens = np.asarray(
        [[1, 2, 3, 0, 0, 0], [4, 5, 6, 7, 0, 0]],
        dtype=np.int32,
    )
    targets = np.ones((2, 3), dtype=np.float32)
    encoder_before = [weight.copy() for weight in encoder.get_weights()]
    decoder_before = [weight.copy() for weight in decoder.get_weights()]
    surrogate_before = [weight.copy() for weight in surrogate.get_weights()]

    monkeypatch.setattr(
        "amp_iterative_gen.vae.seq_vae.masked_sparse_ce",
        lambda batch_tokens, logits: tf.reduce_sum(logits * 0.0),
    )
    vae_update_module._joint_property_aware_update(
        encoder,
        decoder,
        surrogate,
        tokens,
        tokens,
        targets,
        config=VAEUpdateConfig(
            beta=0.0,
            property_loss_weight=1.0,
            learning_rate=1e-3,
            epochs=1,
            batch_size=2,
            min_training_size=2,
            diagnostic_samples=2,
        ),
    )

    assert any(
        not np.array_equal(before, after)
        for before, after in zip(
            encoder_before,
            encoder.get_weights(),
            strict=True,
        )
    )
    for before, after in zip(decoder_before, decoder.get_weights(), strict=True):
        np.testing.assert_array_equal(before, after)
    for before, after in zip(surrogate_before, surrogate.get_weights(), strict=True):
        np.testing.assert_array_equal(before, after)


def test_elite_selection_uses_only_pareto_members_that_are_in_domain():
    initial = np.asarray([[1.0, 1.0, 1.0], [0.8, 1.2, 1.1]], dtype=float)
    final = np.asarray([[0.0, -2.0, 0.5], [0.1, -2.0, 0.5]], dtype=float)
    sequences = ["ACDEFGHIKLMNPQRSTVW", "RRWKIFKKIEKMGRNIRNG"]
    decision = select_elite_sequences(
        initial,
        final,
        sequences,
        in_domain=[True, False],
        config=EliteSelectionConfig(
            min_pareto_size=2,
            min_elite_size=1,
            min_elite_fraction=0.5,
            min_unique_fraction=0.0,
            min_median_edit_distance=0.0,
            min_cluster_fraction=0.0,
            min_hypervolume_improvement=-1.0,
            max_low_complexity_fraction=1.0,
            max_out_of_domain_fraction=1.0,
        ),
    )

    assert decision.accepted
    assert decision.elite_indices == (0,)


def test_small_property_aware_vae_update_writes_candidate_models_and_calibration(
    tmp_path,
):
    _, encoder, decoder = build_sequence_vae(
        max_length=10,
        latent_dim=4,
        model_dim=8,
        num_heads=2,
        feed_forward_dim=16,
        num_encoder_blocks=1,
        num_decoder_blocks=1,
        beta=0.01,
        dropout=0.0,
    )
    source = tmp_path / "source"
    source.mkdir()
    encoder_path = source / "encoder.keras"
    decoder_path = source / "decoder.keras"
    encoder.save(encoder_path)
    decoder.save(decoder_path)

    sequences = (
        "ACDEFG",
        "HIKLMN",
        "PQRSTV",
        "WYACDE",
        "FGHIKL",
        "MNPQRS",
        "TVWYAC",
        "DEFGHI",
    )
    properties = np.asarray(
        [[index / 10, 1.0 + index / 20, 0.2 + index / 20] for index in range(8)],
        dtype=np.float32,
    )
    source_property_data = PropertyDataset(
        sequences,
        properties,
        sampled_latents=np.asarray(
            [
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        ),
        latent_origin_ids=tuple(f"source-z-{index}" for index in range(8)),
        source_decoder_ids=(str(decoder_path.resolve()),) * 8,
    )

    def predict_candidate_properties(candidate_sequences):
        return tuple(
            {
                "broad_activity_score": index / 10,
                "hc50_um": 100.0 + index,
                "p_soluble": 0.5 + index / (4 * len(candidate_sequences)),
            }
            for index, _ in enumerate(candidate_sequences)
        )

    output = tmp_path / "candidate"
    result = update_vae(
        encoder_path,
        decoder_path,
        ["ACDEFG", "HIKLMN"],
        ["PQRSTV", "WYACDE", "FGHIKL", "MNPQRS", "TVWYAC", "DEFGHI"],
        source_property_data,
        output,
        config=VAEUpdateConfig(
            max_length=10,
            learning_rate=1e-5,
            epochs=1,
            batch_size=4,
            min_training_size=16,
            diagnostic_samples=8,
            property_calibration_samples=16,
            max_reconstruction_degradation=10.0,
            max_unique_fraction_degradation=1.0,
            max_low_complexity_increase=1.0,
            max_median_edit_distance_degradation=1.0,
            max_cluster_fraction_degradation=1.0,
            min_kl_per_dimension=0.0,
            max_relative_kl_drop=1.0,
        ),
        surrogate_config=PropertySurrogateConfig(
            hidden_dim=8,
            bottleneck_dim=4,
            dropout=0.0,
            learning_rate=1e-3,
            pretrain_epochs=1,
            batch_size=4,
            validation_fraction=0.25,
            early_stopping_patience=1,
            min_samples=8,
            max_samples=8,
            min_sampled_validation_examples=1,
            similarity_kmer_size=2,
            similarity_jaccard_threshold=0.9,
            min_passing_properties=1,
            min_property_spearman=-1.0,
            max_property_normalized_rmse=100.0,
            min_noncatastrophic_spearman=-1.0,
            max_noncatastrophic_normalized_rmse=100.0,
        ),
        property_prediction_function=predict_candidate_properties,
    )

    assert (output / "encoder.keras").is_file()
    assert (output / "decoder.keras").is_file()
    assert (output / "property_surrogate.keras").is_file()
    assert (output / "property_surrogate_metadata.json").is_file()
    metadata = json.loads((output / "update_metadata.json").read_text())
    surrogate_metadata = json.loads(
        (output / "property_surrogate_metadata.json").read_text()
    )
    assert metadata["metrics"]["elite_training_fraction"] == pytest.approx(
        0.4,
        abs=0.05,
    )
    assert metadata["metrics"]["property_training_examples"] > 0
    assert metadata["metrics"]["vae_update_performed"] is True
    assert surrogate_metadata["split"]["active_decoder_id"] == str(
        (output / "decoder.keras").resolve()
    )
    assert surrogate_metadata["split"]["actual_generation_latents"] == 8
    assert metadata["metrics"]["candidate_surrogate_validation"]["calibration"]
    assert metadata["metrics"]["candidate_calibration"][
        "complete_property_pairs"
    ] == 16
    assert (output / "candidate_property_calibration.csv").is_file()
    assert (output / "candidate_property_calibration.npz").is_file()
    assert result.encoder_path != str(encoder_path)
    reloaded_surrogate = keras.models.load_model(
        output / "property_surrogate.keras",
        compile=False,
    )
    assert reloaded_surrogate.trainable
    assert reloaded_surrogate.trainable_weights


def test_unreliable_surrogate_stops_before_vae_update(tmp_path, monkeypatch):
    _, encoder, decoder = build_sequence_vae(
        max_length=10,
        latent_dim=4,
        model_dim=8,
        num_heads=2,
        feed_forward_dim=16,
        num_encoder_blocks=1,
        num_decoder_blocks=1,
        beta=0.01,
        dropout=0.0,
    )
    encoder_path = tmp_path / "encoder.keras"
    decoder_path = tmp_path / "decoder.keras"
    encoder.save(encoder_path)
    decoder.save(decoder_path)
    sequences = (
        "ACDEFG",
        "HIKLMN",
        "PQRSTV",
        "WYACDE",
        "FGHIKL",
        "MNPQRS",
        "TVWYAC",
        "DEFGHI",
    )
    properties = np.asarray(
        [
            [index / 10, 1.0 + index / 20, 0.2 + index / 20]
            for index in range(8)
        ],
        dtype=np.float32,
    )
    source_property_data = PropertyDataset(
        sequences,
        properties,
        sampled_latents=np.arange(32, dtype=np.float32).reshape(8, 4),
        latent_origin_ids=tuple(f"source-z-{index}" for index in range(8)),
        source_decoder_ids=(str(decoder_path.resolve()),) * 8,
    )

    def reject_surrogate(encoder_model, data, config, **kwargs):
        del encoder_model, data, kwargs
        return build_property_surrogate(4, config), {
            "accepted": False,
            "mean_spearman_r": 0.0,
            "mean_normalized_rmse": 2.0,
        }

    def fail_if_joint_update_runs(*args, **kwargs):
        del args, kwargs
        raise AssertionError("VAE update ran before g(z) passed validation.")

    monkeypatch.setattr(
        vae_update_module,
        "train_property_surrogate",
        reject_surrogate,
    )
    monkeypatch.setattr(
        vae_update_module,
        "_joint_property_aware_update",
        fail_if_joint_update_runs,
    )
    output = tmp_path / "rejected_candidate"
    result = update_vae(
        encoder_path,
        decoder_path,
        ["ACDEFG", "HIKLMN"],
        ["PQRSTV", "WYACDE", "FGHIKL", "MNPQRS", "TVWYAC", "DEFGHI"],
        source_property_data,
        output,
        config=VAEUpdateConfig(
            max_length=10,
            epochs=1,
            batch_size=4,
            min_training_size=16,
            diagnostic_samples=8,
        ),
        surrogate_config=PropertySurrogateConfig(
            hidden_dim=8,
            bottleneck_dim=4,
            dropout=0.0,
            pretrain_epochs=1,
            batch_size=4,
            validation_fraction=0.25,
            early_stopping_patience=1,
            min_samples=8,
            max_samples=8,
            min_sampled_validation_examples=1,
            similarity_kmer_size=2,
            similarity_jaccard_threshold=0.9,
        ),
    )

    assert not result.accepted
    assert result.metrics["vae_update_performed"] is False
    assert result.encoder_path == str(encoder_path)
    assert not (output / "encoder.keras").exists()
    assert not (output / "decoder.keras").exists()
    assert (output / "property_surrogate.keras").is_file()
    assert result.reasons == (
        "property_surrogate_validation_failed_before_vae_update",
    )


def test_update_waits_when_actual_latent_data_are_insufficient(tmp_path):
    _, encoder, decoder = build_sequence_vae(
        max_length=10,
        latent_dim=4,
        model_dim=8,
        num_heads=2,
        feed_forward_dim=16,
        num_encoder_blocks=1,
        num_decoder_blocks=1,
        beta=0.01,
        dropout=0.0,
    )
    encoder_path = tmp_path / "encoder.keras"
    decoder_path = tmp_path / "decoder.keras"
    encoder.save(encoder_path)
    decoder.save(decoder_path)
    sequences = ("ACDEFG", "HIKLMN", "PQRSTV", "WYACDE")
    sampled_mask = np.asarray([True, False, False, False], dtype=bool)
    property_data = PropertyDataset(
        sequences,
        np.asarray(
            [[0.1, 2.0, 0.5], [0.2, 2.1, 0.6], [0.3, 2.2, 0.7], [0.4, 2.3, 0.8]],
            dtype=np.float32,
        ),
        sampled_latents=np.arange(16, dtype=np.float32).reshape(4, 4),
        sampled_latent_mask=sampled_mask,
        latent_origin_ids=("z-0", None, None, None),
        source_decoder_ids=(str(decoder_path.resolve()), None, None, None),
    )
    output = tmp_path / "waiting_candidate"

    result = update_vae(
        encoder_path,
        decoder_path,
        ["ACDEFG"],
        ["HIKLMN", "PQRSTV", "WYACDE", "FGHIKL"],
        property_data,
        output,
        config=VAEUpdateConfig(
            max_length=10,
            epochs=1,
            batch_size=4,
            min_training_size=8,
            diagnostic_samples=4,
        ),
        surrogate_config=PropertySurrogateConfig(
            min_samples=4,
            max_samples=4,
            min_sampled_validation_examples=1,
            similarity_kmer_size=2,
            similarity_jaccard_threshold=0.9,
        ),
    )

    assert not result.accepted
    assert result.encoder_path == str(encoder_path)
    assert result.decoder_path == str(decoder_path)
    assert result.reasons == (
        "property_surrogate_data_insufficient_before_vae_update",
    )
    assert (output / "update_metadata.json").is_file()
