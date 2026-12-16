"""Stateless OP-01A raw pixel identity operation preserving native (40x24) uint8 values."""

from typing import Any, Dict, Optional

import numpy as np

from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import (
    BasePreprocessingOperation,
)


class RawPixelIdentityOperation(BasePreprocessingOperation):
    """Verify native (40, 24) single-channel uint8 array and return an exact immutable copy."""

    operation_id = "OP-01A"
    operation_name = "raw_identity"
    operation_version = "1.0.0"
    input_representation = {
        "shape": [40, 24],
        "channels": 1,
        "dtype": "uint8",
        "intensity_scale": "0_to_255",
    }
    output_representation = {
        "shape": [40, 24],
        "channels": 1,
        "dtype": "uint8",
        "intensity_scale": "0_to_255",
    }
    requires_fitting = False
    fit_scope = "stateless"
    authorized_phase = "5.1"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(params=params)

    def transform(self, array: np.ndarray) -> np.ndarray:
        self.validate_input(array)
        out = np.array(array, dtype=np.uint8, copy=True)
        self.validate_output(out)
        return out
