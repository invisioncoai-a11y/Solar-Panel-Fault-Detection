"""N3 â€” Stateless per-image Z-score standardization (population std ddof=0, unbounded float32)."""

from typing import Any, Dict, Optional, Tuple

import numpy as np

from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import (
    BasePreprocessingOperation,
)


class PerImageZScoreOperation(BasePreprocessingOperation):
    """OP-02: Zero-mean unit-variance per-image standardization preserving negative values."""

    operation_id = "OP-02"
    operation_name = "per_image_zscore"
    operation_version = "1.0.0"
    input_representation = {"shape": [40, 24], "channels": 1, "dtype": "uint8", "intensity_scale": "0_to_255"}
    output_representation = {"shape": [40, 24], "channels": 1, "dtype": "float32", "intensity_scale": "standardized_unbounded_per_image"}
    requires_fitting = False
    fit_scope = "stateless"
    authorized_phase = "5.2"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        clean = dict(params or {})
        eps = float(clean.get("eps", 1e-8))
        ddof = clean.get("ddof", 0)
        if isinstance(ddof, bool) or ddof != 0:
            raise ValueError("Population standard deviation requires ddof=0.")
        if not (0.0 < eps < 1.0):
            raise ValueError(f"eps must be positive, got {eps}.")
        clean["eps"] = eps
        clean["ddof"] = ddof
        clean["output_dtype"] = "float32"
        super().__init__(params=clean)
        self.eps = eps
        self.ddof = ddof

    def validate_output(self, array: Any) -> None:
        if not isinstance(array, np.ndarray) or array.shape != (40, 24) or array.dtype != np.float32:
            raise ValueError(f"{self.operation_id}: expected (40, 24) float32 output.")
        if np.isnan(array).any() or np.isinf(array).any():
            raise ValueError(f"{self.operation_id}: NaN or Inf encountered.")

    def transform_with_meta(self, array: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.validate_input(array)
        f64 = array.astype(np.float64)
        mu = float(np.mean(f64))
        std = float(np.std(f64, ddof=self.ddof))
        fallback = std <= self.eps
        if fallback:
            out = np.zeros(array.shape, dtype=np.float32)
        else:
            out = ((f64 - mu) / std).astype(np.float32)
        self.validate_output(out)
        return out, {"image_mean": mu, "image_std": std, "fallback_triggered": fallback}

    def transform(self, array: np.ndarray) -> np.ndarray:
        out, _ = self.transform_with_meta(array)
        return out

    def inverse_transform_with_meta(self, norm_array: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
        if meta.get("fallback_triggered", False):
            return np.full(norm_array.shape, float(meta["image_mean"]), dtype=np.float32)
        return (norm_array.astype(np.float64) * float(meta["image_std"]) + float(meta["image_mean"])).astype(np.float32)
