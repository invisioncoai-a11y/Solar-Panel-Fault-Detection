"""Phase 5.8 Pipeline Integration and Phase 5.9 Final Preprocessing Verification tests."""

from pathlib import Path
import copy
import tempfile
import unittest

import numpy as np
import yaml

import RUN
from Configuration.schema_validator import ConfigurationError, ConfigurationValidator
from Contracts.feature_contracts import FitScopeToken
from DAL.Data_Preprocessing.Pipeline_Integration.composed_pipeline import (
    ComposedPreprocessingPipeline,
    build_integrated_pipeline,
    load_integrated_pipeline_registry,
    resolve_integrated_pipeline_id,
)
from DAL.Data_Preprocessing.Pipeline_Management.fit_scope_guard import FitScopeGuard
from DAL.dal_core import DALCore
from DAL.preprocessing_ops import FixedRangeScalingOperation, GlobalZScoreOperation
from DAL.preprocessing_pipeline import ComposedPreprocessingPipeline as FacadePipeline
from Tests.test_phase5_2_normalization import _create_temp_phase52_workspace
from Utilities.phase_guard import PhaseLockError, assert_phase_approved

ROOT = Path(__file__).resolve().parents[1]


class TestPhase58PipelineIntegration(unittest.TestCase):
    """Unit and integration verification for Phase 5.8 composed research pipelines."""

    def test_01_registry_aliases_and_facade_exports(self) -> None:
        self.assertIs(ComposedPreprocessingPipeline, FacadePipeline)
        self.assertEqual(GlobalZScoreOperation.operation_id, "OP-04")
        self.assertEqual(FixedRangeScalingOperation.operation_id, "OP-01B")

        reg = load_integrated_pipeline_registry()
        self.assertEqual(len(reg["integrated_pipelines"]), 8)
        self.assertEqual(resolve_integrated_pipeline_id("P1"), "INT_P1_global_zscore_v1")
        self.assertEqual(resolve_integrated_pipeline_id("P2"), "INT_P2_bilateral_rel_zscore_v1")
        self.assertEqual(resolve_integrated_pipeline_id("P3"), "INT_P3_clahe_global_zscore_v1")
        self.assertEqual(resolve_integrated_pipeline_id("P4"), "INT_P4_dual_zscore_bg_v1")
        self.assertEqual(resolve_integrated_pipeline_id("P5_warp"), "INT_P5_warp224_zscore_v1")
        self.assertEqual(resolve_integrated_pipeline_id("P5_aspect_pad"), "INT_P6_pad224_zscore_v1")

    def test_02_fit_scope_guard_blocks_unfitted_and_leakage_tokens(self) -> None:
        rng = np.random.default_rng(123)
        train_imgs = [rng.integers(0, 256, (40, 24), dtype=np.uint8) for _ in range(4)]
        guard = FitScopeGuard(
            train_sample_ids=["S0", "S1", "S2", "S3"],
            validation_sample_ids=["V0"],
            test_sample_ids=["T0"],
        )
        valid_tok = guard.authorize_outer_train_fit(["S0", "S1", "S2", "S3"])

        for alias in ("P1", "P3", "P4", "P5_warp", "P5_aspect_pad"):
            pipe = build_integrated_pipeline(alias)
            with self.assertRaises(PermissionError):
                pipe.transform(train_imgs[0])
            with self.assertRaises(PermissionError):
                pipe.fit(train_imgs, fit_scope_token=None)
            bad_tok = FitScopeToken(
                fit_scope="outer_train_only",
                population_fingerprint="x",
                sample_count=4,
                cv_fold_id=None,
                outer_validation_excluded=False,
                outer_test_excluded=True,
                fold_validation_excluded=False,
            )
            with self.assertRaises(PermissionError):
                pipe.fit(train_imgs, fit_scope_token=bad_tok)

            pipe.fit(train_imgs, fit_scope_token=valid_tok)
            out1 = pipe.transform(train_imgs[0])
            out2 = pipe.transform(train_imgs[0])
            self.assertTrue(np.array_equal(out1, out2))
            self.assertEqual(out1.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(out1)))
            self.assertEqual(out1.shape, pipe.output_shape)

            # Save and reload round-trip preserves exact fingerprint and outputs
            with tempfile.TemporaryDirectory() as tmp:
                sp = Path(tmp) / f"{alias}.json"
                fp = pipe.save_state(sp)
                import json
                restored = ComposedPreprocessingPipeline.from_state_dict(
                    pipe.spec, json.loads(sp.read_text(encoding="utf-8"))
                )
                self.assertEqual(restored.get_fingerprint(), fp)
                np.testing.assert_array_equal(out1, restored.transform(train_imgs[0]))

    def test_03_stateless_p2_and_zero_variance_fallback(self) -> None:
        const_img = np.full((40, 24), 77, dtype=np.uint8)
        p2 = build_integrated_pipeline("P2")
        self.assertFalse(p2.requires_fitting)
        out = p2.transform(const_img)
        self.assertEqual(out.shape, (40, 24))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out, np.zeros((40, 24), dtype=np.float32))

        p4 = build_integrated_pipeline("P4")
        tok = FitScopeToken("outer_train_only", "fp", 2, None, True, True, False)
        p4.fit([const_img, const_img], fit_scope_token=tok)
        out_p4 = p4.transform(const_img)
        self.assertEqual(out_p4.shape, (2, 40, 24))
        np.testing.assert_array_equal(out_p4, np.zeros((2, 40, 24), dtype=np.float32))

    def test_04_end_to_end_temp_integration_and_phase59_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg_path, raw = _create_temp_phase52_workspace(Path(tmp))
            base = ConfigurationValidator(ROOT).load_base_config()
            raw["normalization"]["generate_visualizations"] = False
            for sec in (
                "contrast_enhancement",
                "noise_reduction",
                "background_correction",
                "candidate_regions",
                "resolution_transformation",
            ):
                raw[sec] = copy.deepcopy(base[sec])
                raw[sec]["generate_visualizations"] = False
            raw["pipeline_integration"] = copy.deepcopy(base["pipeline_integration"])
            raw["pipeline_integration"]["generate_visualizations"] = True
            raw["pipeline_integration"]["figure_dpi"] = 50
            raw["final_preprocessing_verification"] = copy.deepcopy(
                base["final_preprocessing_verification"]
            )
            cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

            # Copy integrated_pipelines.yaml into temp Configuration dir
            (root / "Configuration" / "integrated_pipelines.yaml").write_text(
                (ROOT / "Configuration" / "integrated_pipelines.yaml").read_text(encoding="utf-8"),
                encoding="utf-8",
            )

            dal = DALCore(root)
            dal.run_normalization(cfg_path)
            dal.run_contrast(cfg_path)
            dal.run_noise_reduction(cfg_path)
            dal.run_background(cfg_path)
            dal.run_anomaly_regions(cfg_path)
            dal.run_resolution(cfg_path)

            res58 = dal.run_pipeline_integration(cfg_path)
            self.assertEqual(res58.status, "COMPLETED_AND_VERIFIED")
            self.assertEqual(len(res58.pipeline_results), 6)
            self.assertEqual(res58.test_images_accessed, 0)
            self.assertEqual(res58.total_image_transformations, 6 * 312)
            self.assertEqual(res58.fitted_states_count, 5 * 6)
            self.assertEqual(len(res58.generated_visualizations), 2)

            res59 = dal.run_final_preprocessing_verification(cfg_path)
            self.assertEqual(res59["status"], "COMPLETED_AND_VERIFIED")
            self.assertEqual(res59["counts_by_subphase"]["total_verified_pipelines"], 49)
            self.assertEqual(res59["test_images_decoded"], 0)
            self.assertTrue(res59["test_set_lock_verified"])

            # Verify CLI exits cleanly and forbids test access in config
            self.assertEqual(
                RUN.main(["--mode", "verify-preprocessing", "--project-root", str(root), "--config", str(cfg_path)]),
                0,
            )
            bad_raw = copy.deepcopy(raw)
            bad_raw["pipeline_integration"]["partition_access"]["test"] = True
            cfg_path.write_text(yaml.safe_dump(bad_raw, sort_keys=False), encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                ConfigurationValidator(root).load_pipeline_integration_config(cfg_path)

        # Ensure Phase 6-13 remain locked during Phase 5.9
        for p in range(6, 14):
            with self.assertRaises(PhaseLockError):
                assert_phase_approved(p)


if __name__ == "__main__":
    unittest.main()
