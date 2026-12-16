"""Canonical P0 raw-pixel baseline pipeline preserving shape (40, 24), 1ch, and 0-255 intensities."""

from typing import List, Optional

import numpy as np

from Contracts.feature_contracts import PreprocessingConfig
from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import (
    BasePreprocessingOperation,
)
from DAL.Data_Preprocessing.Raw_Baseline.dtype_conversion import Float32RepresentationOperation
from DAL.Data_Preprocessing.Raw_Baseline.raw_identity import RawPixelIdentityOperation
from Utilities.hashing import compute_canonical_json_sha256


class RawBaselinePipeline:
    """Ordered P0 pipeline preserving original 960 native pixel values and metadata."""

    pipeline_id = "P0"
    fit_scope = "stateless"
    requires_fitting = False

    def __init__(self, output_dtype: str = "float32") -> None:
        self.output_dtype = output_dtype
        self.identity_op = RawPixelIdentityOperation()
        self.cast_op = Float32RepresentationOperation(
            params={"scale": 1.0, "output_dtype": output_dtype}
        )
        self.operations: List[BasePreprocessingOperation] = [self.identity_op, self.cast_op]

    @classmethod
    def from_config(cls, config: PreprocessingConfig) -> "RawBaselinePipeline":
        return cls(output_dtype=config.output_dtype)

    def transform(self, native_uint8_array: np.ndarray) -> np.ndarray:
        """Validate native array and produce exact representation output without intensity scaling."""
        copied = self.identity_op.transform(native_uint8_array)
        return self.cast_op.transform(copied)

    def get_fingerprint(self) -> str:
        return compute_canonical_json_sha256(
            {
                "pipeline_id": self.pipeline_id,
                "fit_scope": self.fit_scope,
                "output_dtype": self.output_dtype,
                "intensity_scale": "0_to_255",
                "operations": [op.to_metadata().__dict__ for op in self.operations],
            }
        )
