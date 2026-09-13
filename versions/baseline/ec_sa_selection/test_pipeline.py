"""Offline checks for candidate boundaries, MIC targets and diversity selection."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_candidates import prepare
from run_pipeline import diversity_order, edit_distance
from select_candidates import species_objectives, stch_scores


class PipelineTests(unittest.TestCase):
    def test_prepare_does_not_filter_internal_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.csv"
            with source.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sequence", "length", "source_cycle", "both_models_targets_met"])
                writer.writerows([
                    ["KKLL", 4, 0, "False"], ["KKLL", 4, 1, "False"],
                    ["RRLL", 4, 1, "False"], ["BAD!", 4, 1, "True"],
                    ["AAAA", 5, 2, "True"],
                ])
            result = prepare(source, root / "output", expected_count=5)
            self.assertEqual(result["valid_unique_count"], 2)
            self.assertEqual(result["invalid_count"], 2)
            self.assertEqual(result["duplicates_removed"], 1)
            self.assertEqual(pd.read_csv(root / "output/candidates.csv").sequence.tolist(), ["KKLL", "RRLL"])
            with self.assertRaises(FileExistsError):
                prepare(source, root / "output", 5)

    def test_species_worst_mic_and_score_monotonicity(self):
        values = np.array([[1, 4, 2, 3, 5], [2, 8, 4, 6, 10]], dtype=float)
        np.testing.assert_array_equal(species_objectives(values), [[4, 5], [8, 10]])
        losses = np.array([[0.1, 0.2], [0.2, 0.3]])
        self.assertLess(stch_scores(losses, 0.05)[0], stch_scores(losses, 0.05)[1])
        for bad in [0, -1, float("nan")]:
            with self.assertRaises(ValueError):
                stch_scores(losses, bad)
        with self.assertRaises(ValueError):
            species_objectives(np.zeros((2, 5)))

    def test_diversity_uses_retained_representatives_not_transitive_clusters(self):
        # A~B and B~C, but A is not near C; C must survive even though B was deferred.
        frame = pd.DataFrame({"STCH_rank": [1, 2, 3], "sequence": ["AAAAA", "AAAAR", "AAARR"]})
        kept, review = diversity_order(frame, 0.2)
        self.assertEqual(kept.STCH_rank.tolist(), [1, 3])
        self.assertEqual(review.iloc[1].matched_better_rank, 1)
        self.assertAlmostEqual(review.iloc[1].matched_NED, 0.2)
        self.assertEqual(edit_distance("ACDE", "ACD"), 1)
        self.assertEqual(edit_distance("ACDE", "ARDE"), 1)
        self.assertEqual(edit_distance("", "AC"), 2)
        with self.assertRaises(ValueError):
            diversity_order(frame, float("nan"))


if __name__ == "__main__":
    unittest.main()
