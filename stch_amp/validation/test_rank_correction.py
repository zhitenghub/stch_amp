from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from stch_amp.generation.rank_correction import RankCorrector


def test_rank_corrector_uses_current_nested_predictor_records(tmp_path):
    sequences = ("ACDE", "FGHI", "KLMN", "PQRS")
    pairs_path = tmp_path / "pairs.csv"
    method_path = tmp_path / "method.json"
    pd.DataFrame({
        "iteration": [0] * 4,
        "sequence": sequences,
        "mic_sa_um": [8.0, 12.0, 24.0, 48.0],
        "mic_ec_um": [9.0, 18.0, 27.0, 54.0],
        "mic_pa_um": [15.0, 20.0, 30.0, 60.0],
        "hc50_um": [200.0, 150.0, 100.0, 50.0],
    }).to_csv(pairs_path, index=False)
    method_path.write_text(json.dumps({
        "features": ["length", "robust_log10_MIC_Staphylococcus aureus"],
        "model_parameters": {
            "n_estimators": 4,
            "max_depth": 2,
            "min_samples_leaf": 1,
            "max_features": 1.0,
        },
    }), encoding="utf-8")
    records = [
        {
            "sequence": sequence,
            "basic_feasible": True,
            "length": len(sequence),
            "robust_log10_mic_by_species": {
                "Staphylococcus aureus": 0.9 + index * 0.2,
            },
            "mic_ood_penalty": 0.0,
            "hc50_ood_penalty": 0.0,
        }
        for index, sequence in enumerate(sequences)
    ]
    corrector = RankCorrector(
        paired_scores_path=pairs_path,
        method_path=method_path,
        training_iterations=(0,),
        training_records=records,
        random_seed=7721,
        objective_config={
            "mic_target_um": 10.0,
            "hc50_target_um": 100.0,
            "mic_scale": 0.5,
            "hc50_scale": 0.3,
            "target_softplus_temperature": 0.2,
        },
        mean_weight=0.7,
        weakest_weight=0.3,
    )
    candidate = dict(records[0], sequence="TVWY")
    corrector.annotate_records([candidate])

    assert np.isfinite(candidate["rank_corrected_F1"])
    assert np.isfinite(candidate["rank_corrected_F2"])
    assert "rank_corrected_log10_MIC_Staphylococcus aureus" in candidate
    assert corrector.signature["training_count"] == 4
    with pytest.raises(ValueError, match="record order"):
        RankCorrector(
            paired_scores_path=pairs_path,
            method_path=method_path,
            training_iterations=(0,),
            training_records=list(reversed(records)),
            random_seed=7721,
            objective_config=corrector.objective_config,
            mean_weight=0.7,
            weakest_weight=0.3,
        )
