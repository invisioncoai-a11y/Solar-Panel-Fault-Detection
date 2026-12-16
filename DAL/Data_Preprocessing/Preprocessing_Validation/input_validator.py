"""Strict native single-channel uint8 (40x24) input validator for preprocessing."""

from dataclasses import dataclass, field
from typing import Any, List, Tuple

import numpy as np


@dataclass(frozen=True)
class InputValidationOutcome:
    """Validation result for a raw input array prior to preprocessing."""

    valid: bool
    shape: Tuple[int, ...]
    channels: int
    dtype: str
    min_value: float
    max_value: float
    errors: List[str] = field(default_factory=list)


def validate_native_input(
    array: Any,
    expected_height: int = 40,
    expected_width: int = 24,
    expected_channels: int = 1,
    expected_dtype: str = "uint8",
) -> InputValidationOutcome:
    """Validate that `array` is strictly native single-channel (40, 24) uint8 without conversion."""
    errors: List[str] = []
    if not isinstance(array, np.ndarray):
        return InputValidationOutcome(False, (), 0, type(array).__name__, 0.0, 0.0, ["Input is not a numpy.ndarray."])

    shape = tuple(int(s) for s in array.shape)
    dtype_str = str(array.dtype)
    if array.ndim == 2:
        channels = 1
    elif array.ndim == 3:
        channels = int(array.shape[2])
    else:
        channels = 0

    if array.ndim != 2:
        errors.append(f"Expected 2D grayscale array (H, W), got ndim={array.ndim} with shape={shape}.")
    if channels != expected_channels:
        errors.append(f"Expected single channel ({expected_channels}), got {channels} channels (shape={shape}).")
    if shape[:2] != (expected_height, expected_width):
        errors.append(f"Expected spatial geometry ({expected_height}, {expected_width}), got {shape[:2]}.")
    if dtype_str != expected_dtype:
        errors.append(f"Expected input dtype '{expected_dtype}', got '{dtype_str}'.")

    if array.size == 0:
        errors.append("Input array is empty.")
        return InputValidationOutcome(False, shape, channels, dtype_str, 0.0, 0.0, errors)

    if np.issubdtype(array.dtype, np.floating) and (np.isnan(array).any() or np.isinf(array).any()):
        errors.append("Input floating array contains NaN or Inf values.")
        return InputValidationOutcome(False, shape, channels, dtype_str, 0.0, 0.0, errors)

    min_v = float(np.min(array))
    max_v = float(np.max(array))
    if min_v < 0.0 or max_v > 255.0:
        errors.append(f"Input pixel intensities out of [0, 255] bounds: min={min_v}, max={max_v}.")

    return InputValidationOutcome(
        valid=len(errors) == 0,
        shape=shape,
        channels=channels,
        dtype=dtype_str,
        min_value=min_v,
        max_value=max_v,
        errors=errors,
    )
