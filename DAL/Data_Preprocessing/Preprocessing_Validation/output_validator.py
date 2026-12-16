"""Strict output validator for Phase 5.1 raw-baseline preprocessed representations."""

from dataclasses import dataclass, field
from typing import Any, List, Tuple

import numpy as np


@dataclass(frozen=True)
class OutputValidationOutcome:
    """Validation result for a transformed output image representation."""

    valid: bool
    shape: Tuple[int, ...]
    channels: int
    dtype: str
    min_value: float
    max_value: float
    has_nan: bool
    has_inf: bool
    errors: List[str] = field(default_factory=list)


def validate_preprocessed_output(
    array: Any,
    expected_height: int = 40,
    expected_width: int = 24,
    expected_channels: int = 1,
    expected_dtype: str = "float32",
    min_bound: float = 0.0,
    max_bound: float = 255.0,
) -> OutputValidationOutcome:
    """Validate preprocessed image geometry, single-channel invariant, dtype, and finite bounds."""
    errors: List[str] = []
    if not isinstance(array, np.ndarray):
        return OutputValidationOutcome(False, (), 0, type(array).__name__, 0.0, 0.0, False, False, ["Output is not a numpy.ndarray."])

    shape = tuple(int(s) for s in array.shape)
    dtype_str = str(array.dtype)
    channels = 1 if array.ndim == 2 else (int(array.shape[2]) if array.ndim == 3 else 0)

    if array.ndim != 2:
        errors.append(f"Expected 2D grayscale output (H, W), got ndim={array.ndim}, shape={shape}.")
    if channels != expected_channels:
        errors.append(f"Expected {expected_channels} output channel(s), got {channels}.")
    if shape[:2] != (expected_height, expected_width):
        errors.append(f"Expected output shape ({expected_height}, {expected_width}), got {shape[:2]}.")
    if dtype_str != expected_dtype:
        errors.append(f"Expected output dtype '{expected_dtype}', got '{dtype_str}'.")

    has_nan = bool(np.isnan(array).any()) if np.issubdtype(array.dtype, np.floating) else False
    has_inf = bool(np.isinf(array).any()) if np.issubdtype(array.dtype, np.floating) else False
    if has_nan:
        errors.append("Output array contains NaN values.")
    if has_inf:
        errors.append("Output array contains Inf values.")

    if array.size == 0 or has_nan or has_inf:
        return OutputValidationOutcome(False, shape, channels, dtype_str, 0.0, 0.0, has_nan, has_inf, errors)

    min_v = float(np.min(array))
    max_v = float(np.max(array))
    if min_v < min_bound or max_v > max_bound:
        errors.append(f"Output values out of raw [0, 255] intensity bounds: min={min_v}, max={max_v}.")

    return OutputValidationOutcome(
        valid=len(errors) == 0,
        shape=shape,
        channels=channels,
        dtype=dtype_str,
        min_value=min_v,
        max_value=max_v,
        has_nan=has_nan,
        has_inf=has_inf,
        errors=errors,
    )
