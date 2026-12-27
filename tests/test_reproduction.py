"""Offline regression tests for the manuscript. No participant data or model training."""
import contextlib
import io
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_user_study as study
import score_replication as rep
import score_threshold as threshold
import simulate_measured_users as sim
import verify_replication_integrity as integrity


class Paper(unittest.TestCase):
    def test_provenance(self):
        integrity.check()

    def test_replication(self):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            agreement, accuracy, summary = rep.score()
        self.assertIn("970 fits, 26 failures on 9 targets", log.getvalue())
        for line in ("C0: 21 never ask, 19 confidence, 14 expected regret",
                     "C1: 18 never ask, 15 confidence, 9 expected regret",
                     "C2: 19 never ask, 16 confidence, 9 expected regret"):
            self.assertIn(line, log.getvalue())
        np.testing.assert_array_equal(agreement[["identical", "multiple", "same_choice"]],
                                      [[165, 141, 193], [233, 78, 257], [238, 41, 241]])
        np.testing.assert_allclose(agreement[["jaccard", "kappa"]].round(3),
                                   [[.834, .647], [.936, .942], [.942, .867]])
        np.testing.assert_array_equal(accuracy[["n", "tia_v1", "tia_v2", "autogluon_rule"]],
                                      [[228, 175, 180, 184], [228, 177, 183, 184], [228, 179, 186, 184]])
        np.testing.assert_allclose(accuracy.exact_p.round(3), [.618, 1., .864])
        self.assertTrue(accuracy.holm_p.eq(1).all())
        table = summary.set_index(["sample", "engine"])
        for key, expected in {
            ("scorable", "hgb"): [136, 14, 58, 50, 32, 18, 6.18, 31.63],
            ("matched", "hgb"): [127, 13, 58, 48, 33, 15, 3.40, 27.98],
            ("matched", "ag"): [127, 13, 58, 51, 45, 6, -2.35, 13.89],
            ("scorable/full", "hgb"): [134, 13, 56, 50, 32, 18, 5.49, 32.39],
            ("scorable/without_T188", "hgb"): [135, 14, 58, 50, 32, 18, 6.23, 31.60],
            ("scorable/without_venus", "hgb"): [123, 12, 57, 50, 31, 19, 6.10, 34.06],
            ("scorable/one_per_vector", "hgb"): [133, 13, 58, 51, 33, 18, 5.47, 32.75],
            ("matched/full", "ag"): [125, 13, 58, 51, 44, 7, -2.12, 15.10],
        }.items():
            np.testing.assert_allclose(table.loc[key].round(2), expected)

    def test_threshold_ranking(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = threshold.score()
        pd.testing.assert_frame_equal(result, pd.read_csv(threshold.OUTPUT), atol=1e-8, rtol=0)
        full = result[result["sample"] == "scorable"]
        np.testing.assert_array_equal(full[["p_costly", "shared_er_p"]],
                                      [[14, 11], [10, 12], [8, 11], [32, 34]])
        totals = result[result.condition == "Total"]
        np.testing.assert_array_equal(totals[["never", "confidence", "expected_regret", "p_costly"]],
                                      [[58, 50, 32, 32], [58, 48, 33, 34], [58, 51, 45, 42]])
        diff = "p_costly_minus_expected_regret"
        np.testing.assert_allclose(totals[[diff, diff + "_lo95", diff + "_hi95"]].round(2),
                                   [[0, -5.55, 5.71], [1, -4.54, 7.64], [-3, -6.86, 0]])

    def test_study(self):
        counts = pd.read_csv(study.STUDY / "aggregate_response_rates.csv")
        confusion = pd.read_csv(study.STUDY / "confusion_matrix.csv", index_col=0)
        study.verify(study.cards(), counts, confusion)
        np.testing.assert_array_equal(counts.correct, [117, 54, 28, 35, 62, 55, 18, 24, 40, 4, 31])
        np.testing.assert_array_equal(confusion, [[18, 5, 4, 3, 3, 0], [7, 24, 7, 2, 3, 1],
                                                  [22, 21, 40, 14, 5, 8], [2, 1, 2, 4, 0, 2],
                                                  [9, 7, 11, 6, 31, 2]])
        np.testing.assert_allclose(counts.iloc[:4][["correct_low", "correct_high",
                                                   "unsure_low", "unsure_high"]].round(2),
                                   [[.27, .64, .02, .08], [.23, .61, .02, .11],
                                    [.23, .64, .02, .11], [.30, .76, 0, 0]])
        np.testing.assert_array_equal(study.exact_percentiles([1] * 11, 2), [.5, .5])

    def test_measured_users(self):
        result = sim.simulate()
        pd.testing.assert_frame_equal(result, pd.read_csv(sim.OUTPUT), atol=1e-10, rtol=0)
        np.testing.assert_array_equal(result.oracle, [8, 6, 4, 13, 11, 9])
        np.testing.assert_allclose(result.simulated.round(1), [8, 10.1, 7.3, 13, 13.1, 11.5])


if __name__ == "__main__":
    unittest.main()
