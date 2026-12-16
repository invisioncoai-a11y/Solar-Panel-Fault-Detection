"""Exact pixel preservation guard verifying zero spatial or intensity alteration."""

import numpy as np


def verify_exact_pixel_preservation(original_array: np.ndarray, processed_array: np.ndarray) -> bool:
    """Return True iff every pixel intensity and spatial coordinate matches identically."""
    if original_array.shape != processed_array.shape:
        return False
    return bool(np.array_equal(original_array.astype(processed_array.dtype), processed_array))
