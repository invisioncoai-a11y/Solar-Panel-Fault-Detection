"""Stateless OP-01 representation cast converting uint8 -> float32 on original 0-255 scale."""

from typing import Any, Dict, Optional

import numpy as np

from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import (
    BasePreprocessingOperation,
)


class Float32RepresentationOperation(BasePreprocessingOperation):
    """Lossless representation cast uint8 (0..255) -> float32 (0.0..255.0) with scale=1.0."""

    operation_id = "OP-01"
    operation_name = "raw_float"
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
        "dtype": "float32",
        "intensity_scale": "0_to_255",
    }
    requires_fitting = False
    fit_scope = "stateless"
    authorized_phase = "5.1"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        clean = dict(params or {})
        scale = float(clean.get("scale", 1.0))
        if scale != 1.0:
            raise ValueError(
                f"Phase 5.1 P0 baseline prohibits intensity scaling (scale must be 1.0, got {scale})."
            )
        out_dtype = str(clean.get("output_dtype", "float32"))
        if out_dtype not in ("float32", "uint8"):
            raise ValueError(f"Unsupported output_dtype '{out_dtype}'; expected 'float32' or 'uint8'.")
        clean["scale"] = 1.0
        clean["output_dtype"] = out_dtype
        self.output_representation = {
            "shape": [40, 24],
            "channels": 1,
            "dtype": out_dtype,
            "intensity_scale": "0_to_255",
        }
        super().__init__(params=clean)

    def transform(self, array: np.ndarray) -> np.ndarray:
        self.validate_input(array)
        target_dtype = np.float32 if self.params["output_dtype"] == "float32" else np.uint8
        out = array.astype(target_dtype, copy=True)
        self.validate_output(out)
        return out
