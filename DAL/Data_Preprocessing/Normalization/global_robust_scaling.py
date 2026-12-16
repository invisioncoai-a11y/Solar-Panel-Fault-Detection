"""N5 â€” Training-fitted global robust scaling (`(image - train_median) / train_IQR`)."""

from typing import Any, Dict, Optional

import numpy as np

from Contracts.feature_contracts import FitScopeToken
from DAL.Data_Preprocessing.Normalization.normalization_statistics import (
    compute_histogram_256,
    histogram_quantile,
)
from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import (
    BasePreprocessingOperation,
)


class GlobalRobustScalingOperation(BasePreprocessingOperation):
    """OP-05G: Stateful training-fitted median and interquartile range scaling."""

    operation_id = "OP-05G"
    operation_name = "global_robust_scaling"
    operation_version = "1.0.0"
    input_representation = {"shape": [40, 24], "channels": 1, "dtype": "uint8", "intensity_scale": "0_to_255"}
    output_representation = {"shape": [40, 24], "channels": 1, "dtype": "float32", "intensity_scale": "robust_standardized_unbounded_global"}
    requires_fitting = True
    fit_scope = "train_only"
    authorized_phase = "5.2"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        clean = dict(params or {})
        eps = float(clean.get("eps", 1e-8))
        interp = str(clean.get("interpolation", "linear"))
        if not (0.0 < eps < 1.0):
            raise ValueError(f"eps must be positive, got {eps}.")
        clean["eps"] = eps
        clean["interpolation"] = interp
        clean["output_dtype"] = "float32"
        super().__init__(params=clean)
        self.eps = eps
        self.interpolation = interp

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
        q25 = histogram_quantile(hist, 25.0, interpolation=self.interpolation)
        med = histogram_quantile(hist, 50.0, interpolation=self.interpolation)
        q75 = histogram_quantile(hist, 75.0, interpolation=self.interpolation)
        iqr = q75 - q25
        fallback = iqr <= self.eps
        return {
            "train_median": med,
            "train_q25": q25,
            "train_q75": q75,
            "train_iqr": iqr,
            "fit_pixel_count": int(np.sum(hist)),
            "interpolation": self.interpolation,
            "eps": self.eps,
            "fallback_triggered": fallback,
        }

    def transform(self, array: np.ndarray) -> np.ndarray:
        if not self._is_fitted or not self._fitted_state:
            raise RuntimeError(f"Stateful operation '{self.operation_id}' must be fitted before transform().")
        self.validate_input(array)
        med = float(self._fitted_state["train_median"])
        iqr = float(self._fitted_state["train_iqr"])
        if bool(self._fitted_state.get("fallback_triggered", False)) or iqr <= self.eps:
            out = np.zeros(array.shape, dtype=np.float32)
        else:
            out = ((array.astype(np.float64) - med) / iqr).astype(np.float32)
        self.validate_output(out)
        return out

    def transform_batch(self, uint8_batch: np.ndarray) -> np.ndarray:
        if not self._is_fitted or not self._fitted_state:
            raise RuntimeError(f"Stateful operation '{self.operation_id}' must be fitted before transform_batch().")
        med = float(self._fitted_state["train_median"])
        iqr = float(self._fitted_state["train_iqr"])
        if bool(self._fitted_state.get("fallback_triggered", False)) or iqr <= self.eps:
            return np.zeros(uint8_batch.shape, dtype=np.float32)
        return ((uint8_batch.astype(np.float64) - med) / iqr).astype(np.float32)

    def inverse_transform(self, norm_array: np.ndarray) -> np.ndarray:
        med = float(self._fitted_state["train_median"])
        iqr = float(self._fitted_state["train_iqr"])
        if bool(self._fitted_state.get("fallback_triggered", False)) or iqr <= self.eps:
            return np.full(norm_array.shape, med, dtype=np.float32)
        return (norm_array.astype(np.float64) * iqr + med).astype(np.float32)
