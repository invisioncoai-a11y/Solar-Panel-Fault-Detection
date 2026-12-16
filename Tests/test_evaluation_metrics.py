"""Tier 5 Evaluation Metrics, Calibration, Error Taxonomy, Bootstrap CI, and McNemar Tests."""

import unittest
import numpy as np

from Contracts.evaluation_contracts import PredictionRecord
from Evaluation.calibration_and_errors import compute_calibration_metrics, compute_error_taxonomy
from Evaluation.evaluation_core import EvaluationCore
from Evaluation.statistical_tests import apply_holm_bonferroni, bootstrap_metric_ci, mcnemar_test


class TestTier5EvaluationMetrics(unittest.TestCase):
    """Verify exact Task A/B metrics, calibration, error breakdown, CIs, and Holm-Bonferroni."""

    def test_01_binary_and_multiclass_metrics_and_taxonomy(self) -> None:
        core = EvaluationCore()
        # Binary: 0=Normal, 1=Anomaly
        yt_b = np.array([0, 0, 1, 1, 1, 0])
        yp_b = np.array([0, 1, 1, 1, 0, 0])
        prob_b = np.array(
            [
                [0.9, 0.1],
                [0.4, 0.6],
                [0.2, 0.8],
                [0.1, 0.9],
                [0.7, 0.3],
                [0.8, 0.2],
            ]
        )
        rec_b = PredictionRecord("r_bin", "val", "binary", [f"id_{i}" for i in range(6)], yt_b, yp_b, prob_b)
        out_b = core.evaluate_predictions(rec_b)
        mb = out_b["metrics"]
        tb = out_b["error_taxonomy"]
        self.assertAlmostEqual(mb.overall_accuracy, 4.0 / 6.0, places=6)
        self.assertAlmostEqual(mb.macro_f1, 4.0 / 6.0, places=6)
        self.assertGreater(mb.roc_auc or 0.0, 0.7)
        self.assertEqual(tb["false_negative_count"], 1)
        self.assertEqual(tb["false_alarm_count"], 1)

        # Multiclass 12
        yt_m = np.arange(12, dtype=np.int64)
        yp_m = yt_m.copy()
        yp_m[0] = 11  # fault 0 predicted as No-Anomaly (FN)
        yp_m[11] = 1  # No-Anomaly predicted as fault 1 (FA)
        yp_m[2] = 3  # fault 2 predicted as fault 3 (inter-fault confusion)
        prob_m = np.full((12, 12), 0.01, dtype=np.float64)
        for i in range(12):
            prob_m[i, yp_m[i]] = 0.89
        rec_m = PredictionRecord("r_mc", "val", "multiclass_12", [f"id_{i}" for i in range(12)], yt_m, yp_m, prob_m)
        out_m = core.evaluate_predictions(rec_m)
        mm = out_m["metrics"]
        tm = out_m["error_taxonomy"]
        self.assertAlmostEqual(mm.overall_accuracy, 9.0 / 12.0, places=6)
        self.assertIsNotNone(mm.top2_accuracy)
        self.assertEqual(tm["false_negative_count"], 1)
        self.assertEqual(tm["false_alarm_count"], 1)
        self.assertEqual(tm["inter_fault_confusion_count"], 1)
        ece, brier = compute_calibration_metrics(yt_m, prob_m, num_classes=12)
        self.assertGreaterEqual(ece, 0.0)
        self.assertGreaterEqual(brier, 0.0)

    def test_02_bootstrap_mcnemar_and_holm_bonferroni(self) -> None:
        yt = np.array([0] * 50 + [1] * 50)
        pred_a = yt.copy()
        pred_b = yt.copy()
        pred_b[:30] = 1  # B makes 30 errors where A is correct
        ci = bootstrap_metric_ci(yt, pred_b, num_classes=2, n_bootstrap=200, seed=42)
        lo, pt, hi = ci["macro_f1"][1], ci["macro_f1"][0], ci["macro_f1"][2]
        self.assertLessEqual(lo, pt)
        self.assertLessEqual(pt, hi)

        t1 = mcnemar_test(yt, pred_a, pred_b, "A", "B")
        t2 = mcnemar_test(yt, pred_a, pred_a, "A", "A_copy")
        self.assertLess(t1.raw_p_value, 1e-4)
        self.assertEqual(t2.raw_p_value, 1.0)
        adj = apply_holm_bonferroni([t1, t2])
        self.assertTrue(adj[0].significant_alpha_05)
        self.assertFalse(adj[1].significant_alpha_05)
        self.assertAlmostEqual(adj[0].adjusted_p_value, 2.0 * t1.raw_p_value, places=8)


if __name__ == "__main__":
    unittest.main()
