"""Explicit local-model integration regression; run in mic_hc50 environment."""
from itertools import groupby
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]


def test_raac_features_and_predictions_are_order_invariant(tmp_path: Path) -> None:
    """Full official feature pipeline, with independent run-length reference."""
    upstream = ROOT / "external/hemopi2/upstream"
    sequences = ["AAKCKLQGRSKHRRL", "AGKGFGKKMWWKYRVPIKLTTH",
                 "AAAYAA", "YYAAAY", "ACACAC", "YYYYAA"]
    batches = [sequences, sequences[::-1], sequences[:2], sequences[2:]]
    frames = []
    for index, batch in enumerate(batches):
        work = tmp_path / str(index)
        work.mkdir()
        source = work / "sequences.csv"
        source.write_text("\n".join(batch) + "\n", encoding="utf-8")
        subprocess.run(
            [sys.executable, str(upstream / "Model/composition_calculate_hemopi2_2.py"),
             str(source), str(work), str(work / "features.csv")],
            cwd=upstream, check=True, capture_output=True, timeout=120,
        )
        frame = pd.read_csv(work / "features.csv")
        frame.index = batch
        for sequence in batch:
            runs = {residue: [] for residue in "ACDEFGHIKLMNPQRSTVWY"}
            for residue, letters in groupby(sequence):
                runs[residue].append(len(list(letters)))
            for residue, sizes in runs.items():
                expected = round(sum(n*n for n in sizes)/sum(sizes), 2) if sizes else 0
                assert frame.loc[sequence, "RRI_" + residue] == expected
        frames.append(frame)
    forward = frames[0]
    reverse = frames[1].loc[sequences]
    split = pd.concat(frames[2:]).loc[sequences]
    np.testing.assert_array_equal(forward.values, reverse.values)
    np.testing.assert_array_equal(forward.values, split.values)
    # Trusted, versioned local model; no downloading or rewriting model assets.
    with (upstream / "Model/HemoPI2_reg.sav").open("rb") as handle:
        model = pickle.load(handle)
    model.n_jobs = 1
    expected = np.exp(-model.predict(forward)).round(3)
    np.testing.assert_array_equal(expected, np.exp(-model.predict(reverse)).round(3))
    split_predictions = np.concatenate([model.predict(frame) for frame in frames[2:]])
    np.testing.assert_array_equal(expected, np.exp(-split_predictions).round(3))
