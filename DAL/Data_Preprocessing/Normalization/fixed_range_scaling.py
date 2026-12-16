"""N1 â€” Stateless fixed-range scaling (`float32(input) / 255.0 -> [0, 1]`)."""

from typing import Any, Dict, Optional

import numpy as np

from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import (
    BasePreprocessingOperation,
)


class FixedRangeScalingOperation(BasePreprocessingOperation):
    """OP-01B: Stateless fixed divisor scaling preserving relative intensity & invertibility."""

    operation_id = "OP-01B"
    operation_name = "fixed_range_scale"
    operation_version = "1.0.0"
    input_representation = {"shape": [40, 24], "channels": 1, "dtype": "uint8", "intensity_scale": "0_to_255"}
    output_representation = {"shape": [40, 24], "channels": 1, "dtype": "float32", "intensity_scale": "0_to_1_fixed"}
    requires_fitting = False
    fit_scope = "stateless"
    authorized_phase = "5.2"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        clean = dict(params or {})
        divisor = float(clean.get("divisor", 255.0))
        if divisor != 255.0:
            raise ValueError(f"divisor must be positive, got {divisor}.")
        clean["divisor"] = divisor
        clean["output_dtype"] = "float32"
        super().__init__(params=clean)
        self.divisor = divisor

    def validate_output(self, array: Any) -> None:
        if not isinstance(array, np.ndarray) or array.shape != (40, 24) or array.dtype != np.float32:
            raise ValueError(f"{self.operation_id}: expected (40, 24) float32 output.")
        if np.isnan(array).any() or np.isinf(array).any():
            raise ValueError(f"{self.operation_id}: NaN or Inf encountered.")
        if float(np.min(array)) < 0.0 or float(np.max(array)) > 1.0:
            raise ValueError(f"{self.operation_id}: out of [0, 1] bounds.")

    def transform(self, array: np.ndarray) -> np.ndarray:
        self.validate_input(array)
        out = (array.astype(np.float64) / self.divisor).astype(np.float32)
        self.validate_output(out)
        return out

    def transform_batch(self, uint8_batch: np.ndarray) -> np.ndarray:
        return (uint8_batch.astype(np.float64) / self.divisor).astype(np.float32)

    def inverse_transform(self, norm_array: np.ndarray) -> np.ndarray:
        return (norm_array.astype(np.float64) * self.divisor).astype(np.float32)
