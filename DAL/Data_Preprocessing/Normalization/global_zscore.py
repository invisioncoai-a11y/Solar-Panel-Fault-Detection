"""N4 â€” Training-fitted global Z-score standardization (`(image - train_mean) / train_std`)."""

from typing import Any, Dict, Optional

import numpy as np

from Contracts.feature_contracts import FitScopeToken
from DAL.Data_Preprocessing.Normalization.normalization_statistics import (
    compute_histogram_256,
    histogram_mean_std,
)
from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import (
    BasePreprocessingOperation,
)


class GlobalZScoreOperation(BasePreprocessingOperation):
    """OP-04: Stateful training-fitted global Z-score preserving inter-image radiance."""

    operation_id = "OP-04"
    operation_name = "global_zscore"
    operation_version = "1.0.0"
    input_representation = {"shape": [40, 24], "channels": 1, "dtype": "uint8", "intensity_scale": "0_to_255"}
    output_representation = {"shape": [40, 24], "channels": 1, "dtype": "float32", "intensity_scale": "standardized_unbounded_global"}
    requires_fitting = True
    fit_scope = "train_only"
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
        mean_val, std_val, n_pix = histogram_mean_std(hist, ddof=self.ddof)
        fallback = std_val <= self.eps
        return {
            "train_mean": mean_val,
            "train_std": std_val,
            "fit_pixel_count": n_pix,
            "ddof": self.ddof,
            "eps": self.eps,
            "fallback_triggered": fallback,
        }

    def transform(self, array: np.ndarray) -> np.ndarray:
        if not self._is_fitted or not self._fitted_state:
            raise RuntimeError(f"Stateful operation '{self.operation_id}' must be fitted before transform().")
        self.validate_input(array)
        mean_val = float(self._fitted_state["train_mean"])
        std_val = float(self._fitted_state["train_std"])
        if bool(self._fitted_state.get("fallback_triggered", False)) or std_val <= self.eps:
            out = np.zeros(array.shape, dtype=np.float32)
        else:
            out = ((array.astype(np.float64) - mean_val) / std_val).astype(np.float32)
        self.validate_output(out)
        return out

    def transform_batch(self, uint8_batch: np.ndarray) -> np.ndarray:
        if not self._is_fitted or not self._fitted_state:
            raise RuntimeError(f"Stateful operation '{self.operation_id}' must be fitted before transform_batch().")
        mean_val = float(self._fitted_state["train_mean"])
        std_val = float(self._fitted_state["train_std"])
        if bool(self._fitted_state.get("fallback_triggered", False)) or std_val <= self.eps:
            return np.zeros(uint8_batch.shape, dtype=np.float32)
        return ((uint8_batch.astype(np.float64) - mean_val) / std_val).astype(np.float32)

    def inverse_transform(self, norm_array: np.ndarray) -> np.ndarray:
        mean_val = float(self._fitted_state["train_mean"])
        std_val = float(self._fitted_state["train_std"])
        if bool(self._fitted_state.get("fallback_triggered", False)) or std_val <= self.eps:
            return np.full(norm_array.shape, mean_val, dtype=np.float32)
        return (norm_array.astype(np.float64) * std_val + mean_val).astype(np.float32)
