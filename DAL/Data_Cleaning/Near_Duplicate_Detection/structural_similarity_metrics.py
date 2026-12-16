"""Structural Similarity (SSIM) and Normalized Cross-Correlation (NCC) on native 24x40 images.

SSIM matches Wang et al. (2004) with uniform box window `win_size=7`, `data_range=255`,
`K1=0.01`, `K2=0.03`, `scipy.ndimage.uniform_filter(..., mode='reflect')`, and border
crop `pad = (win_size - 1) // 2 = 3` (interior 34 x 18 window map), matching scikit-image's
default non-Gaussian configuration without external scikit-image runtime dependency.
"""

from typing import List

import numpy as np
from scipy.ndimage import uniform_filter

from Contracts.dataset_contracts import StructuralSimilarityMetrics


def compute_structural_metrics(
    img1_u8: np.ndarray,
    img2_u8: np.ndarray,
    win_size: int = 7,
    data_range: int = 255,
) -> StructuralSimilarityMetrics:
    """Compute SSIM and NCC for a pair of single-channel grayscale arrays."""
    if img1_u8.shape != img2_u8.shape:
        raise ValueError(f"Image shape mismatch: {img1_u8.shape} vs {img2_u8.shape}.")
    if win_size % 2 == 0 or win_size < 3 or win_size > min(img1_u8.shape):
        raise ValueError(f"Invalid SSIM win_size={win_size} for shape {img1_u8.shape}.")

    x = img1_u8.astype(np.float64)
    y = img2_u8.astype(np.float64)

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    ux = uniform_filter(x, size=win_size, mode="reflect")
    uy = uniform_filter(y, size=win_size, mode="reflect")
    uxx = uniform_filter(x * x, size=win_size, mode="reflect")
    uyy = uniform_filter(y * y, size=win_size, mode="reflect")
    uxy = uniform_filter(x * y, size=win_size, mode="reflect")

    vx = np.maximum(uxx - ux * ux, 0.0)
    vy = np.maximum(uyy - uy * uy, 0.0)
    vxy = uxy - ux * uy

    num = (2.0 * ux * uy + c1) * (2.0 * vxy + c2)
    den = (ux * ux + uy * uy + c1) * (vx + vy + c2)
    ssim_map = num / den

    pad = (win_size - 1) // 2
    ssim_val = float(np.clip(np.mean(ssim_map[pad:-pad, pad:-pad]), -1.0, 1.0))

    # Zero-mean Normalized Cross-Correlation with constant-image safety
    fx = x - np.mean(x)
    fy = y - np.mean(y)
    ncc_den = float(np.sqrt(np.sum(fx * fx) * np.sum(fy * fy)))
    if ncc_den <= 1e-12:
        ncc_val = 1.0 if np.array_equal(img1_u8, img2_u8) else 0.0
    else:
        ncc_val = float(np.clip(np.sum(fx * fy) / ncc_den, -1.0, 1.0))

    return StructuralSimilarityMetrics(
        ssim=round(ssim_val, 6),
        ncc=round(ncc_val, 6),
        win_size=win_size,
        data_range=data_range,
    )


def compute_batch_structural_metrics(
    images_u8: np.ndarray,
    indices_a: np.ndarray,
    indices_b: np.ndarray,
    win_size: int = 7,
    data_range: int = 255,
    chunk_size: int = 1024,
) -> List[StructuralSimilarityMetrics]:
    """Compute SSIM and NCC in vectorized chunks over candidate pairs."""
    out: List[StructuralSimilarityMetrics] = []
    n_pairs = len(indices_a)
    if n_pairs == 0:
        return out

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    pad = (win_size - 1) // 2

    for start in range(0, n_pairs, chunk_size):
        end = min(start + chunk_size, n_pairs)
        ia = indices_a[start:end]
        ib = indices_b[start:end]

        x = images_u8[ia].astype(np.float64)
        y = images_u8[ib].astype(np.float64)

        ux = uniform_filter(x, size=(1, win_size, win_size), mode="reflect")
        uy = uniform_filter(y, size=(1, win_size, win_size), mode="reflect")
        uxx = uniform_filter(x * x, size=(1, win_size, win_size), mode="reflect")
        uyy = uniform_filter(y * y, size=(1, win_size, win_size), mode="reflect")
        uxy = uniform_filter(x * y, size=(1, win_size, win_size), mode="reflect")

        vx = np.maximum(uxx - ux * ux, 0.0)
        vy = np.maximum(uyy - uy * uy, 0.0)
        vxy = uxy - ux * uy

        num = (2.0 * ux * uy + c1) * (2.0 * vxy + c2)
        den = (ux * ux + uy * uy + c1) * (vx + vy + c2)
        ssim_map = num / den
        ssim_vals = np.clip(np.mean(ssim_map[:, pad:-pad, pad:-pad], axis=(1, 2)), -1.0, 1.0)

        fx = x - np.mean(x, axis=(1, 2), keepdims=True)
        fy = y - np.mean(y, axis=(1, 2), keepdims=True)
        ncc_num = np.sum(fx * fy, axis=(1, 2))
        ncc_den = np.sqrt(np.sum(fx * fx, axis=(1, 2)) * np.sum(fy * fy, axis=(1, 2)))
        eq_mask = np.all(images_u8[ia] == images_u8[ib], axis=(1, 2))

        for k in range(end - start):
            if ncc_den[k] <= 1e-12:
                ncc_val = 1.0 if bool(eq_mask[k]) else 0.0
            else:
                ncc_val = float(np.clip(ncc_num[k] / ncc_den[k], -1.0, 1.0))
            out.append(
                StructuralSimilarityMetrics(
                    ssim=round(float(ssim_vals[k]), 6),
                    ncc=round(ncc_val, 6),
                    win_size=win_size,
                    data_range=data_range,
                )
            )
    return out
