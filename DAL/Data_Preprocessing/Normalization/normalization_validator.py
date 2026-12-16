"""Numerical, shape, range, and invertibility validator for N1-N7 normalization outputs."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class NormalizationSampleValidation:
    """Validation metrics for one sample normalized under an independent N1..N7 algorithm."""

    original_sample_id: str
    original_image_id: str
    partition: str
    pipeline_id: str
    input_shape: str
    output_shape: str
    input_channels: int
    output_channels: int
    output_dtype: str
    min_value: float
    max_value: float
    mean_value: float
    std_value: float
    has_nan: bool
    has_inf: bool
    overflow: bool
    underflow: bool
    bounds_valid: bool
    clipped_pixels: int
    clipped_ratio: float
    fallback_triggered: bool
    inverse_mae: float
    inverse_max_abs_diff: float
    passed: bool


def validate_normalized_sample(
    original_sample_id: str,
    original_image_id: str,
    partition: str,
    pipeline_id: str,
    raw_uint8: np.ndarray,
    norm_float32: np.ndarray,
    bounded_0_1: bool,
    clipped_pixels: int = 0,
    fallback_triggered: bool = False,
    reconstructed_uint8_float: Optional[np.ndarray] = None,
) -> NormalizationSampleValidation:
    """Verify shape, channel, dtype, finiteness, bounds, and exact invertibility where affine."""
    shape_ok = (raw_uint8.shape == (40, 24)) and (norm_float32.shape == (40, 24))
    dtype_ok = (str(norm_float32.dtype) == "float32")
    has_nan = bool(np.isnan(norm_float32).any())
    has_inf = bool(np.isinf(norm_float32).any())

    if has_nan or has_inf or not shape_ok:
        return NormalizationSampleValidation(
            original_sample_id=original_sample_id,
            original_image_id=original_image_id,
            partition=partition,
            pipeline_id=pipeline_id,
            input_shape=f"{raw_uint8.shape[0]}x{raw_uint8.shape[1]}" if raw_uint8.ndim >= 2 else "invalid",
            output_shape=f"{norm_float32.shape[0]}x{norm_float32.shape[1]}" if norm_float32.ndim >= 2 else "invalid",
            input_channels=1 if raw_uint8.ndim == 2 else 0,
            output_channels=1 if norm_float32.ndim == 2 else 0,
            output_dtype=str(norm_float32.dtype),
            min_value=0.0,
            max_value=0.0,
            mean_value=0.0,
            std_value=0.0,
            has_nan=has_nan,
            has_inf=has_inf,
            overflow=has_inf,
            underflow=False,
            bounds_valid=False,
            clipped_pixels=clipped_pixels,
            clipped_ratio=float(clipped_pixels / max(1, norm_float32.size)),
            fallback_triggered=fallback_triggered,
            inverse_mae=float("inf"),
            inverse_max_abs_diff=float("inf"),
            passed=False,
        )

    f64 = norm_float32.astype(np.float64)
    mn = float(np.min(f64))
    mx = float(np.max(f64))
    mu = float(np.mean(f64))
    sd = float(np.std(f64, ddof=0))
    if bounded_0_1:
        bounds_valid = (mn >= -1e-6) and (mx <= 1.0 + 1e-6)
        overflow = mx > 1.0 + 1e-6
        underflow = mn < -1e-6
    else:
        bounds_valid = True
        overflow = False
        underflow = False

    inv_mae = 0.0
    inv_max = 0.0
    inv_ok = True
    if reconstructed_uint8_float is not None and not fallback_triggered:
        diff = np.abs(reconstructed_uint8_float.astype(np.float64) - raw_uint8.astype(np.float64))
        inv_mae = float(np.mean(diff))
        inv_max = float(np.max(diff))
        inv_ok = inv_max <= 1e-3

    passed = (
        shape_ok
        and dtype_ok
        and not has_nan
        and not has_inf
        and bounds_valid
        and inv_ok
    )
    return NormalizationSampleValidation(
        original_sample_id=original_sample_id,
        original_image_id=original_image_id,
        partition=partition,
        pipeline_id=pipeline_id,
        input_shape="40x24",
        output_shape="40x24",
        input_channels=1,
        output_channels=1,
        output_dtype="float32",
        min_value=round(mn, 7),
        max_value=round(mx, 7),
        mean_value=round(mu, 7),
        std_value=round(sd, 7),
        has_nan=has_nan,
        has_inf=has_inf,
        overflow=overflow,
        underflow=underflow,
        bounds_valid=bounds_valid,
        clipped_pixels=int(clipped_pixels),
        clipped_ratio=round(float(clipped_pixels / float(f64.size)), 7),
        fallback_triggered=bool(fallback_triggered),
        inverse_mae=round(inv_mae, 8),
        inverse_max_abs_diff=round(inv_max, 8),
        passed=passed,
    )
