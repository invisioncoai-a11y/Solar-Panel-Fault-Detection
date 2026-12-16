"""N7 â€” Stateless per-image percentile clipping and normalization -> [0, 1]."""

from typing import Any, Dict, Optional, Tuple

import numpy as np

from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import (
    BasePreprocessingOperation,
)


class PerImagePercentileNormalizationOperation(BasePreprocessingOperation):
    """OP-06I: Per-image [P_low, P_high] linear quantile clipping and [0, 1] rescaling."""

    operation_id = "OP-06I"
    operation_name = "per_image_percentile_norm"
    operation_version = "1.0.0"
    input_representation = {"shape": [40, 24], "channels": 1, "dtype": "uint8", "intensity_scale": "0_to_255"}
    output_representation = {"shape": [40, 24], "channels": 1, "dtype": "float32", "intensity_scale": "0_to_1_clipped_per_image_percentile"}
    requires_fitting = False
    fit_scope = "stateless"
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

    def transform_with_meta(self, array: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.validate_input(array)
        f64 = array.astype(np.float64)
        lo, hi = np.percentile(f64, [self.p_low, self.p_high], method=self.interpolation)
        lo_f, hi_f = float(lo), float(hi)
        span = hi_f - lo_f
        fallback = span <= self.eps
        low_clip = int(np.sum(f64 < lo_f))
        high_clip = int(np.sum(f64 > hi_f))
        if fallback:
            out = np.zeros(array.shape, dtype=np.float32)
        else:
            clipped = np.clip(f64, lo_f, hi_f)
            out = np.clip((clipped - lo_f) / span, 0.0, 1.0).astype(np.float32)
        self.validate_output(out)
        return out, {
            "p_low_val": lo_f,
            "p_high_val": hi_f,
            "lower_clipped_pixels": low_clip,
            "upper_clipped_pixels": high_clip,
            "clipped_pixels": low_clip + high_clip,
            "clipped_ratio": float((low_clip + high_clip) / f64.size),
            "fallback_triggered": fallback,
        }

    def transform(self, array: np.ndarray) -> np.ndarray:
        out, _ = self.transform_with_meta(array)
        return out
