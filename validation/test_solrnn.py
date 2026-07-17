from pathlib import Path

import numpy as np
import pytest

from amp_iterative_gen.predictors.solrnn import (
    AA_ORDER,
    DEFAULT_MODEL_DIR,
    InvalidPeptideSequenceError,
    SolRNNAssetsError,
    SolRNNPredictor,
    encode_sequences,
    validate_model_assets,
)


def test_official_vocabulary_and_frequencies_are_exact():
    sequences, tokens, frequencies = encode_sequences([AA_ORDER, "AARR"])

    assert sequences == (AA_ORDER, "AARR")
    np.testing.assert_array_equal(tokens[0], np.arange(1, 21, dtype=np.int32))
    np.testing.assert_array_equal(tokens[1, :4], [1, 1, 2, 2])
    np.testing.assert_array_equal(tokens[1, 4:], np.zeros(16, dtype=np.int32))
    np.testing.assert_allclose(frequencies[0], np.full(20, 0.05), atol=1e-7)
    np.testing.assert_allclose(frequencies[1, :2], [0.5, 0.5], atol=1e-7)
    np.testing.assert_array_equal(frequencies[1, 2:], np.zeros(18))
    np.testing.assert_allclose(frequencies.sum(axis=1), np.ones(2), atol=1e-7)


@pytest.mark.parametrize("sequence", ["", "   ", "ACBX", "ACD-"])
def test_invalid_sequences_are_rejected(sequence):
    with pytest.raises(InvalidPeptideSequenceError):
        encode_sequences(sequence)


def test_empty_batch_is_supported():
    sequences, tokens, frequencies = encode_sequences([])
    assert sequences == ()
    assert tokens.shape == (0, 0)
    assert frequencies.shape == (0, 20)


def test_missing_assets_fail_fast(tmp_path):
    with pytest.raises(SolRNNAssetsError, match="missing"):
        validate_model_assets(tmp_path)


def test_pinned_assets_pass_checksum_validation():
    assert validate_model_assets(DEFAULT_MODEL_DIR) == Path(DEFAULT_MODEL_DIR).resolve()


@pytest.fixture(scope="module")
def predictor():
    return SolRNNPredictor(DEFAULT_MODEL_DIR, batch_size=8)


def test_default_inference_device_is_cpu(predictor):
    assert predictor.device == "/CPU:0"
    assert all("CPU" in variable.handle.device for variable in predictor.model.weights)


def test_real_model_returns_probability_objective_and_domain_flags(predictor):
    result = predictor.predict(
        [
            "IAWALSAMKILNGEF",
            "GIGAVLKVLTTGLPALISWIKRKRQQ",
            "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
        ]
    )

    assert result["p_soluble"].shape == (3,)
    assert result["p_soluble"].dtype == np.float32
    assert result["in_domain"].tolist() == [False, True, True]
    assert result["domain_reason"][0] == "length_below_19"
    assert np.all(np.isfinite(result["p_soluble"]))
    assert np.all((result["p_soluble"] >= 0.0) & (result["p_soluble"] <= 1.0))
    np.testing.assert_allclose(result["f3"], 1.0 - result["p_soluble"], atol=1e-7)


def test_padding_and_batching_do_not_change_predictions(predictor):
    sequences = [
        "ARNDCQEGHILKMFPSTWYV",
        "GIGAVLKVLTTGLPALISWIKRKRQQ",
        "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
    ]
    batched = predictor.predict(sequences)["p_soluble"]
    individual = np.asarray(
        [predictor.predict(sequence)["p_soluble"][0] for sequence in sequences]
    )
    np.testing.assert_allclose(batched, individual, rtol=1e-5, atol=1e-5)


def test_real_model_regression_gold_values(predictor):
    """Detect vocabulary, architecture, or weight-loading regressions."""

    sequences = [
        "ARNDCQEGHILKMFPSTWYV",
        "IAWALSAMKILNGEF",
        "GIGAVLKVLTTGLPALISWIKRKRQQ",
        "LLGDFFRKSKEKIGKEFKRIVQRIKDFLRNLVPRTES",
        "AAAAAAAAAAAAAAAAAAA",
    ]
    observed = predictor.predict(sequences)["p_soluble"]
    expected = np.asarray(
        [
            0.97322679,
            0.39685059,
            0.88159066,
            0.78133589,
            0.79789877,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(observed, expected, rtol=2e-5, atol=2e-5)
