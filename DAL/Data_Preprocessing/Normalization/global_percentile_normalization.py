"""N6 â€” Training-fitted global percentile clipping and normalization -> [0, 1]."""

from typing import Any, Dict, Optional, Tuple

import numpy as np

from Contracts.feature_contracts import FitScopeToken
from DAL.Data_Preprocessing.Normalization.normalization_statistics import (
    compute_histogram_256,
    histogram_quantile,
)
from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import (
    BasePreprocessingOperation,
)


class GlobalPercentileNormalizationOperation(BasePreprocessingOperation):
    """OP-06G: Stateful training-fitted [P_low, P_high] clipping and [0, 1] rescaling."""

    operation_id = "OP-06G"
    operation_name = "global_percentile_norm"
    operation_version = "1.0.0"
    input_representation = {"shape": [40, 24], "channels": 1, "dtype": "uint8", "intensity_scale": "0_to_255"}
    output_representation = {"shape": [40, 24], "channels": 1, "dtype": "float32", "intensity_scale": "0_to_1_clipped_global_percentile"}
    requires_fitting = True
    fit_scope = "train_only"
    authorized_phase = "5.2"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        clean = dict(params or {})
        p_low = float(clean.get("p_low", 2.0))
        p_high = float(clean.get("p_high", 98.0))
        eps = float(clean.get("eps", 1e-8))
        interp = str(clean.get("interpolation", "linear"))
        if not (0.0 <= p_low < p_high <= 100.0):
            raise ValueError(f"Percentile bounds must satisfy 0 <= p_low < p_high <= 100; got [{p_low}, {p_high}].")
        if not (0.0 < eps < 1.0):
            raise ValueError(f"eps must be positive, got {eps}.")
        clean["p_low"] = p_low
        clean["p_high"] = p_high
        clean["eps"] = eps
        clean["interpolation"] = interp
        clean["output_dtype"] = "float32"
        super().__init__(params=clean)
        self.p_low = p_low
        self.p_high = p_high
        self.eps = eps
        self.interpolation = interp

    def validate_output(self, array: Any) -> None:
        if not isinstance(array, np.ndarray) or array.shape != (40, 24) or array.dtype != np.float32:
            raise ValueError(f"{self.operation_id}: expected (40, 24) float32 output.")
        if np.isnan(array).any() or np.isinf(array).any():
            raise ValueError(f"{self.operation_id}: NaN or Inf encountered.")
        if float(np.min(array)) < -1e-6 or float(np.max(array)) > 1.0 + 1e-6:
            raise ValueError(f"{self.operation_id}: out of [0, 1] bounds.")

    def _fit_impl(self, arrays: Any, fit_scope_token: FitScopeToken) -> Dict[str, Any]:
        batch = np.asarray(arrays)
        if batch.dtype != np.uint8:
            raise ValueError("Fitting requires original uint8 pixels; implicit casts are forbidden.")
        if batch.shape[0] != fit_scope_token.sample_count:
            raise ValueError("Fit population count does not match authorized token.")
        if not fit_scope_token.outer_validation_excluded or not fit_scope_token.outer_test_excluded:
            raise PermissionError("Fit token must exclude outer validation and test.")
        if fit_scope_token.fit_scope == "cv_fold_train_only" and not fit_scope_token.fold_validation_excluded:
            raise PermissionError("CV fit token must exclude fold validation.")
        if batch.ndim != 3 or batch.shape[1:] != (40, 24):
            raise ValueError(f"{self.operation_id} fit expects shape (N, 40, 24) uint8, got {batch.shape}.")
        hist = compute_histogram_256(batch)
        lo_val = histogram_quantile(hist, self.p_low, interpolation=self.interpolation)
        hi_val = histogram_quantile(hist, self.p_high, interpolation=self.interpolation)
        span = hi_val - lo_val
        fallback = span <= self.eps
        return {
            "train_p_low_value": lo_val,
            "train_p_high_value": hi_val,
            "train_p_span": span,
            "p_low_percentile": self.p_low,
            "p_high_percentile": self.p_high,
            "fit_pixel_count": int(np.sum(hist)),
            "interpolation": self.interpolation,
            "eps": self.eps,
            "fallback_triggered": fallback,
        }

    def transform_with_meta(self, array: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        if not self._is_fitted or not self._fitted_state:
            raise RuntimeError(f"Stateful operation '{self.operation_id}' must be fitted before transform().")
        self.validate_input(array)
        lo = float(self._fitted_state["train_p_low_value"])
        hi = float(self._fitted_state["train_p_high_value"])
        span = hi - lo
        fallback = bool(self._fitted_state.get("fallback_triggered", False)) or span <= self.eps
        f64 = array.astype(np.float64)
        low_clip_cnt = int(np.sum(f64 < lo))
        high_clip_cnt = int(np.sum(f64 > hi))
        if fallback:
            out = np.zeros(array.shape, dtype=np.float32)
        else:
            clipped = np.clip(f64, lo, hi)
            out = np.clip((clipped - lo) / span, 0.0, 1.0).astype(np.float32)
        self.validate_output(out)
        return out, {
            "lower_clipped_pixels": low_clip_cnt,
            "upper_clipped_pixels": high_clip_cnt,
            "clipped_pixels": low_clip_cnt + high_clip_cnt,
            "clipped_ratio": float((low_clip_cnt + high_clip_cnt) / f64.size),
            "fallback_triggered": fallback,
        }

    def transform(self, array: np.ndarray) -> np.ndarray:
        out, _ = self.transform_with_meta(array)
        return out
