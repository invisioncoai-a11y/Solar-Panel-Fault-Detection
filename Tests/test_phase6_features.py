"""Phase 6 Domain-Specific Feature Engineering & Zero-Leakage Reduction Tests."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from Contracts.feature_contracts import FitScopeToken
from DAL.Data_Preprocessing.Pipeline_Management.fit_scope_guard import FitScopeGuard
from Feature_Engineering.dimensionality_reduction import FeatureReductionPipeline
from Feature_Engineering.feature_engineering_core import FeatureEngineeringCore
from Feature_Engineering.feature_registry import FeatureRegistry

ROOT = Path(__file__).resolve().parents[1]


class TestPhase6FeatureEngineering(unittest.TestCase):
    """Verify exact group dimensions, finite numerical invariants, and zero-leakage reduction."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.reg = FeatureRegistry(ROOT / "Configuration" / "feature_sets.yaml")
        rng = np.random.default_rng(42)
        cls.imgs = [rng.normal(0.0, 1.0, size=(40, 24)).astype(np.float32) for _ in range(24)]
        cls.imgs[0] = np.zeros((40, 24), dtype=np.float32)  # constant zero control
        cls.imgs[1] = np.full((40, 24), 120.0, dtype=np.float32)  # constant 120 control
        # Inject hot spot into img 2 and cold defect into img 3
        cls.imgs[2][10:13, 8:11] += 6.0
        cls.imgs[3][0:10, :] -= 5.0
        cls.y_bin = np.array([i % 2 for i in range(24)], dtype=np.int64)
        cls.y_12 = np.array([i % 12 for i in range(24)], dtype=np.int64)

    def test_01_exact_dimensions_and_schema_naming(self) -> None:
        expected_dims = {
            "F1_raw_960": 960,
            "F2_global_stats": 18,
            "F3_hist_features": 19,
            "F4_spatial_zoning": 52,
            "F5_texture": 56,
            "F6_gradient_hog": 208,
            "F7_thermal_blob": 26,
            "F8_frequency_optional": 32,
            "F_all_core": 379,
            "F_all_plus_freq": 411,
        }
        for fsid, exp_dim in expected_dims.items():
            fm = self.reg.extract_feature_set(self.imgs[:4], feature_set_id=fsid, split_role="train")
            self.assertEqual(fm.X.shape, (4, exp_dim), msg=f"Dim mismatch for {fsid}")
            self.assertEqual(fm.schema.total_dim, exp_dim)
            self.assertEqual(len(fm.schema.feature_names), exp_dim)
            self.assertTrue(np.all(np.isfinite(fm.X)))
            self.assertEqual(fm.X.dtype, np.float32)

    def test_02_dual_channel_compatibility_and_determinism(self) -> None:
        dual = np.stack([self.imgs[2], self.imgs[3]], axis=0).astype(np.float32)
        fm1 = self.reg.extract_feature_set([dual], feature_set_id="F_all_core")
        fm2 = self.reg.extract_feature_set([dual], feature_set_id="F_all_core")
        self.assertEqual(fm1.X.shape, (1, 379))
        np.testing.assert_array_equal(fm1.X, fm2.X)
        self.assertEqual(fm1.matrix_sha256, fm2.matrix_sha256)

    def test_03_reduction_pipeline_pca_lda_mi_corr_and_leakage_guard(self) -> None:
        fm = self.reg.extract_feature_set(self.imgs, feature_set_id="F_all_core", y_12=self.y_12, y_bin=self.y_bin)
        X_tr, X_val = fm.X[:18], fm.X[18:]
        y12_tr = self.y_12[:18]
        ybin_tr = self.y_bin[:18]

        # TestSetLock rejection
        with self.assertRaises(PermissionError):
            FeatureReductionPipeline("R0", method="none").fit(
                X_tr,
                y12_tr,
                candidate_sample_ids=[f"S_{i}" for i in range(18)],
                test_sample_ids=["S_0"],
            )

        # Unfitted transform rejection
        with self.assertRaises(PermissionError):
            FeatureReductionPipeline("R0", method="none").transform(X_val)

        # Correlation pruning
        r1 = FeatureReductionPipeline("R1_corr_prune", method="corr_prune", corr_threshold=0.95)
        Z1 = r1.fit_transform(X_tr, y_train=y12_tr, feature_names=fm.schema.feature_names)
        self.assertLessEqual(Z1.shape[1], 379)
        self.assertEqual(r1.transform(X_val).shape[1], Z1.shape[1])

        # MI Top-K
        r2 = FeatureReductionPipeline("R2_mi_topk", method="mi_topk", mi_top_k=50)
        Z2 = r2.fit_transform(X_tr, y_train=y12_tr, feature_names=fm.schema.feature_names)
        self.assertEqual(Z2.shape, (18, 50))
        self.assertEqual(r2.transform(X_val).shape, (6, 50))

        # PCA
        r3 = FeatureReductionPipeline("R3_pca", method="pca", pca_n_components=0.95)
        Z3 = r3.fit_transform(X_tr, y_train=y12_tr)
        self.assertGreaterEqual(Z3.shape[1], 1)
        self.assertEqual(r3.transform(X_val).shape[1], Z3.shape[1])
        art3 = r3.to_artifact()
        self.assertGreaterEqual(art3.explained_variance_ratio_sum or 0.0, 0.95)

        # LDA rank constraints (Binary <= 1, Multiclass <= 11)
        r4_bin = FeatureReductionPipeline("R4_lda_bin", method="lda", lda_n_components=5)
        Z4b = r4_bin.fit_transform(X_tr, y_train=ybin_tr)
        self.assertEqual(Z4b.shape, (18, 1))

        r4_mc = FeatureReductionPipeline("R4_lda_mc", method="lda", lda_n_components=11)
        Z4m = r4_mc.fit_transform(X_tr, y_train=y12_tr)
        self.assertLessEqual(Z4m.shape[1], 11)

    def test_04_core_orchestrator_phase_guard_and_extraction(self) -> None:
        core = FeatureEngineeringCore(ROOT)
        fm, ms = core.extract_from_arrays(self.imgs[:4], feature_set_id="F_all_core", preprocessing_id="P1")
        self.assertEqual(fm.X.shape, (4, 379))
        self.assertGreaterEqual(ms, 0.0)


if __name__ == "__main__":
    unittest.main()
