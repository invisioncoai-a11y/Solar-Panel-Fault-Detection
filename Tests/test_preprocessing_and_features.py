"""Tier 3 Preprocessing & Feature Integrity Tests (Phase 5.1 Active; 5.2+ & Features Locked)."""

from pathlib import Path
import unittest

import numpy as np

from Contracts.feature_contracts import FitScopeToken
from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import (
    BasePreprocessingOperation,
)
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import (
    OperationRegistry,
    PipelineRegistry,
)
from DAL.Data_Preprocessing.Preprocessing_Validation.input_validator import (
    validate_native_input,
)
from DAL.Data_Preprocessing.Preprocessing_Validation.numerical_validator import (
    evaluate_numerical_preservation,
)
from DAL.Data_Preprocessing.Preprocessing_Validation.output_validator import (
    validate_preprocessed_output,
)
from DAL.Data_Preprocessing.Preprocessing_Validation.pixel_preservation_validator import (
    verify_exact_pixel_preservation,
)
from DAL.Data_Preprocessing.Raw_Baseline.raw_baseline_pipeline import RawBaselinePipeline
from Utilities.phase_guard import PhaseLockError, assert_phase_approved

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _MockStatefulMeanOp(BasePreprocessingOperation):
    """Test-only mock stateful op exercising FitScopeGuard without implementing 5.2+ algorithms."""

    operation_id = "OP-MOCK"
    operation_name = "mock_stateful"
    requires_fitting = True
    fit_scope = "train_only"
    authorized_phase = "5.1"

    def _fit_impl(self, arrays, fit_scope_token: FitScopeToken) -> dict:
        return {"mean_estimate": float(np.mean(np.asarray(arrays, dtype=np.float64)))}

    def transform(self, array: np.ndarray) -> np.ndarray:
        self.validate_input(array)
        out = array.astype(np.float32, copy=True)
        self.validate_output(out)
        return out


class TestTier3PreprocessingContracts(unittest.TestCase):
    """Tier 3 contract and numerical invariants for Phase 5.1 raw-pixel baseline P0."""

    def test_01_p0_determinism_shape_dtype_and_pixel_preservation(self) -> None:
        rng = np.random.default_rng(77)
        arr = rng.integers(0, 256, size=(40, 24), dtype=np.uint8)
        pipe = RawBaselinePipeline(output_dtype="float32")
        out1 = pipe.transform(arr)
        out2 = pipe.transform(arr)

        self.assertEqual(out1.shape, (40, 24))
        self.assertEqual(str(out1.dtype), "float32")
        self.assertTrue(np.array_equal(out1, out2))
        self.assertTrue(verify_exact_pixel_preservation(arr, out1))

        comp = evaluate_numerical_preservation(arr, out1)
        self.assertTrue(comp.passed)
        self.assertEqual(comp.mae, 0.0)
        self.assertEqual(comp.rmse, 0.0)
        self.assertEqual(comp.max_abs_diff, 0.0)
        self.assertEqual(comp.exact_pixel_equality_ratio, 1.0)
        self.assertFalse(comp.has_nan)
        self.assertFalse(comp.has_inf)
        self.assertFalse(comp.clipped)

        # Extreme values (0 and 255 constant images) preserve 0..255 with zero NaN/Inf/scaling
        for val in (0, 255):
            const_arr = np.full((40, 24), val, dtype=np.uint8)
            out_const = pipe.transform(const_arr)
            self.assertEqual(float(np.min(out_const)), float(val))
            self.assertEqual(float(np.max(out_const)), float(val))
            self.assertTrue(validate_preprocessed_output(out_const).valid)

    def test_02_invalid_inputs_rejected_strictly(self) -> None:
        rgb = np.zeros((40, 24, 3), dtype=np.uint8)
        wrong_dim = np.zeros((32, 32), dtype=np.uint8)
        wrong_dim_224 = np.zeros((224, 224), dtype=np.uint8)
        wrong_dtype_f64 = np.zeros((40, 24), dtype=np.float64)
        wrong_dtype_u16 = np.zeros((40, 24), dtype=np.uint16)

        for bad in (rgb, wrong_dim, wrong_dim_224, wrong_dtype_f64, wrong_dtype_u16):
            self.assertFalse(validate_native_input(bad).valid)
            with self.assertRaises(ValueError):
                RawBaselinePipeline().transform(bad)

    def test_03_operation_serialization_and_locked_registry(self) -> None:
        op_reg = OperationRegistry()
        for locked in ("tophat_bg_sub", "white_tophat", "resize_op"):
            with self.assertRaises(RuntimeError):
                op_reg.instantiate(locked)
        # global_zscore is now authorized in Phase 5.2 and requires fitting
        gz = op_reg.instantiate("global_zscore")
        self.assertTrue(gz.requires_fitting)

        pipe_reg = PipelineRegistry(PROJECT_ROOT / "Configuration" / "preprocessing_pipelines.yaml")
        p0 = pipe_reg.get("P0")
        self.assertTrue(p0.authorized)
        self.assertTrue(p0.enabled)
        self.assertEqual(p0.ordered_operation_ids, ["OP-01A", "OP-01"])
        for future in ("P1", "P2", "P3", "P4", "P5_warp", "P5_aspect_pad"):
            entry = pipe_reg.get(future)
            self.assertFalse(entry.authorized)
            self.assertFalse(entry.enabled)

        mock_op = _MockStatefulMeanOp()
        with self.assertRaises(PermissionError):
            mock_op.fit(np.zeros((2, 40, 24), dtype=np.uint8), fit_scope_token=None)
        assert_phase_approved("5.3")
        for newly_approved in ("hist_eq", "clahe", "gamma", "local_contrast_norm"):
            self.assertFalse(op_reg.instantiate(newly_approved).requires_fitting)
        assert_phase_approved("5.4")
        for newly_approved in ("mean_filter","gaussian_blur","median_filter","bilateral","wiener_filter","nlm_denoise"):
            self.assertFalse(op_reg.instantiate(newly_approved).requires_fitting)
        for phase in ("5.5", "5.6", "5.7", "5.8", "5.9"):
            assert_phase_approved(phase)
        for phase in range(6,14):
            with self.assertRaises(PhaseLockError):
                assert_phase_approved(phase)
