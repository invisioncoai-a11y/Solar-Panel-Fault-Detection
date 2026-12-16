"""Overflow-safe pixel distance metrics computed on native [0, 255] intensity scale."""

from typing import List

import numpy as np

from Contracts.dataset_contracts import PixelDistanceMetrics


def compute_pixel_distance_metrics(img1_u8: np.ndarray, img2_u8: np.ndarray) -> PixelDistanceMetrics:
    """Compute RMSE, MAE, MaxAbsDiff, equality ratio, and tolerance ratios using signed int64 math."""
    if img1_u8.shape != img2_u8.shape:
        raise ValueError(f"Image shape mismatch: {img1_u8.shape} vs {img2_u8.shape}.")

    # Signed int64 prevents uint8 underflow/wraparound and int32 square overflow
    diff = img1_u8.astype(np.int64) - img2_u8.astype(np.int64)
    abs_diff = np.abs(diff)

    rmse = float(np.sqrt(np.mean(diff * diff, dtype=np.float64)))
    mae = float(np.mean(abs_diff, dtype=np.float64))
    max_abs = int(np.max(abs_diff))
    eq_ratio = float(np.mean(abs_diff == 0))
    le_1 = float(np.mean(abs_diff <= 1))
    le_2 = float(np.mean(abs_diff <= 2))
    le_5 = float(np.mean(abs_diff <= 5))

    return PixelDistanceMetrics(
        rmse=round(rmse, 6),
        mae=round(mae, 6),
        max_abs_diff=max_abs,
        pixel_equality_ratio=round(eq_ratio, 6),
        diff_le_1_ratio=round(le_1, 6),
        diff_le_2_ratio=round(le_2, 6),
        diff_le_5_ratio=round(le_5, 6),
    )


def compute_batch_pixel_distances(
    images_u8: np.ndarray,
    indices_a: np.ndarray,
    indices_b: np.ndarray,
) -> List[PixelDistanceMetrics]:
    """Compute overflow-safe exact pixel distance metrics across a batch of index pairs."""
    out: List[PixelDistanceMetrics] = []
    if len(indices_a) == 0:
        return out

    a_flat = images_u8[indices_a].reshape(len(indices_a), -1).astype(np.int64)
    b_flat = images_u8[indices_b].reshape(len(indices_b), -1).astype(np.int64)
    diff = a_flat - b_flat
    abs_diff = np.abs(diff)

    rmses = np.sqrt(np.mean(diff * diff, axis=1, dtype=np.float64))
    maes = np.mean(abs_diff, axis=1, dtype=np.float64)
    max_abs = np.max(abs_diff, axis=1)
    eq_ratios = np.mean(abs_diff == 0, axis=1)
    le1_ratios = np.mean(abs_diff <= 1, axis=1)
    le2_ratios = np.mean(abs_diff <= 2, axis=1)
    le5_ratios = np.mean(abs_diff <= 5, axis=1)

    for k in range(len(indices_a)):
        out.append(
            PixelDistanceMetrics(
                rmse=round(float(rmses[k]), 6),
                mae=round(float(maes[k]), 6),
                max_abs_diff=int(max_abs[k]),
                pixel_equality_ratio=round(float(eq_ratios[k]), 6),
                diff_le_1_ratio=round(float(le1_ratios[k]), 6),
                diff_le_2_ratio=round(float(le2_ratios[k]), 6),
                diff_le_5_ratio=round(float(le5_ratios[k]), 6),
            )
        )
    return out
