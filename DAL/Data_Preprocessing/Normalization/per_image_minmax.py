"""N2 â€” Stateless per-image min-max normalization -> [0, 1] with constant-image zero fallback."""

from typing import Any, Dict, Optional, Tuple

import numpy as np

from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import (
    BasePreprocessingOperation,
)


class PerImageMinMaxOperation(BasePreprocessingOperation):
    """OP-02B: Per-image min-max scaling removing global brightness offset while mapping to [0, 1]."""

    operation_id = "OP-02B"
    operation_name = "per_image_minmax"
    operation_version = "1.0.0"
    input_representation = {"shape": [40, 24], "channels": 1, "dtype": "uint8", "intensity_scale": "0_to_255"}
    output_representation = {"shape": [40, 24], "channels": 1, "dtype": "float32", "intensity_scale": "0_to_1_per_image"}
    requires_fitting = False
    fit_scope = "stateless"
    authorized_phase = "5.2"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        clean = dict(params or {})
        eps = float(clean.get("eps", 1e-8))
        if not (0.0 < eps < 1.0):
            raise ValueError(f"eps must be positive, got {eps}.")
        clean["eps"] = eps
        clean["output_dtype"] = "float32"
        super().__init__(params=clean)
        self.eps = eps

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
        mn = float(np.min(f64))
        mx = float(np.max(f64))
        span = mx - mn
        fallback = span <= self.eps
        if fallback:
            out = np.zeros(array.shape, dtype=np.float32)
        else:
            scaled = (f64 - mn) / span
            out = np.clip(scaled, 0.0, 1.0).astype(np.float32)
        self.validate_output(out)
        return out, {"image_min": mn, "image_max": mx, "span": span, "fallback_triggered": fallback}

    def transform(self, array: np.ndarray) -> np.ndarray:
        out, _ = self.transform_with_meta(array)
        return out

    def inverse_transform_with_meta(self, norm_array: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
        if meta.get("fallback_triggered", False):
            return np.full(norm_array.shape, float(meta["image_min"]), dtype=np.float32)
        return (norm_array.astype(np.float64) * float(meta["span"]) + float(meta["image_min"])).astype(np.float32)
