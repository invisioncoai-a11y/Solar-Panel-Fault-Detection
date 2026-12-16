"""Numerical accuracy and overflow/underflow/clipping auditor for preprocessing outputs."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class NumericalComparisonOutcome:
    """Exact float64 comparison metrics between raw uint8 input and baseline output."""

    mae: float
    rmse: float
    max_abs_diff: float
    exact_pixel_equality_ratio: float
    has_nan: bool
    has_inf: bool
    overflow: bool
    underflow: bool
    clipped: bool
    passed: bool


def evaluate_numerical_preservation(
    original_array: np.ndarray,
    processed_array: np.ndarray,
) -> NumericalComparisonOutcome:
    """Compute MAE, RMSE, MaxAbsDiff, equality ratio, and finite/bounds flags from actual arrays."""
    has_nan = bool(np.isnan(processed_array).any()) if np.issubdtype(processed_array.dtype, np.floating) else False
    has_inf = bool(np.isinf(processed_array).any()) if np.issubdtype(processed_array.dtype, np.floating) else False

    if original_array.shape != processed_array.shape or has_nan or has_inf:
        return NumericalComparisonOutcome(
            mae=float("inf"),
            rmse=float("inf"),
            max_abs_diff=float("inf"),
            exact_pixel_equality_ratio=0.0,
            has_nan=has_nan,
            has_inf=has_inf,
            overflow=has_inf,
            underflow=False,
            clipped=True,
            passed=False,
        )

    orig_f64 = original_array.astype(np.float64)
    proc_f64 = processed_array.astype(np.float64)
    diff = proc_f64 - orig_f64
    abs_diff = np.abs(diff)

    mae = float(np.mean(abs_diff))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_abs_diff = float(np.max(abs_diff))
    exact_eq_ratio = float(np.mean(proc_f64 == orig_f64))

    overflow = bool(np.any(proc_f64 > 255.0))
    underflow = bool(np.any(proc_f64 < 0.0))
    clipped = bool(
        (np.min(proc_f64) != np.min(orig_f64)) or (np.max(proc_f64) != np.max(orig_f64))
    )

    passed = (
        not has_nan
        and not has_inf
        and not overflow
        and not underflow
        and not clipped
        and max_abs_diff == 0.0
        and exact_eq_ratio == 1.0
    )
    return NumericalComparisonOutcome(
        mae=mae,
        rmse=rmse,
        max_abs_diff=max_abs_diff,
        exact_pixel_equality_ratio=exact_eq_ratio,
        has_nan=has_nan,
        has_inf=has_inf,
        overflow=overflow,
        underflow=underflow,
        clipped=clipped,
        passed=passed,
    )
