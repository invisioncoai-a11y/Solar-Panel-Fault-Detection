"""Exact 256-bin uint8 histogram statistics, quantile interpolation, and PV info metrics."""

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def compute_histogram_256(uint8_array: np.ndarray) -> np.ndarray:
    """Compute exact 256-bin frequency histogram over uint8 grayscale arrays."""
    if uint8_array.dtype != np.uint8:
        raise ValueError(f"Expected uint8 input for 256-bin histogram, got {uint8_array.dtype}.")
    return np.bincount(uint8_array.ravel(), minlength=256).astype(np.int64)


def histogram_mean_std(hist_256: np.ndarray, ddof: int = 0) -> Tuple[float, float, int]:
    """Compute exact float64 pooled mean and two-pass standard deviation from 256-bin histogram."""
    counts = np.asarray(hist_256, dtype=np.int64)
    total = int(np.sum(counts))
    if total <= 0:
        raise ValueError("Cannot compute histogram statistics over zero pixels.")
    bins = np.arange(256, dtype=np.float64)
    fcounts = counts.astype(np.float64)
    mean = float(np.sum(bins * fcounts) / float(total))
    denom = float(total - ddof)
    if denom <= 0.0:
        return mean, 0.0, total
    var = float(np.sum(((bins - mean) ** 2) * fcounts) / denom)
    return mean, float(math.sqrt(max(0.0, var))), total


def histogram_quantile(
    hist_256: np.ndarray,
    q_percent: float,
    interpolation: str = "linear",
) -> float:
    """Compute exact quantile matching NumPy percentile conventions from a 256-bin histogram."""
    if not (0.0 <= q_percent <= 100.0):
        raise ValueError(f"Percentile must be in [0, 100], got {q_percent}.")
    counts = np.asarray(hist_256, dtype=np.int64)
    total = int(np.sum(counts))
    if total <= 0:
        raise ValueError("Cannot compute quantiles from empty histogram.")
    cum = np.cumsum(counts, dtype=np.int64)

    def _val_at_rank(rank: int) -> float:
        idx = int(np.searchsorted(cum, rank, side="right"))
        return float(min(255, max(0, idx)))

    virt = (float(q_percent) / 100.0) * float(total - 1)
    lo = int(math.floor(virt))
    hi = int(math.ceil(virt))
    v_lo = _val_at_rank(lo)
    if lo == hi:
        return v_lo
    v_hi = _val_at_rank(hi)
    frac = virt - float(lo)
    if interpolation == "linear":
        return float(v_lo + frac * (v_hi - v_lo))
    if interpolation == "lower":
        return v_lo
    if interpolation == "higher":
        return v_hi
    if interpolation == "midpoint":
        return 0.5 * (v_lo + v_hi)
    if interpolation == "nearest":
        return _val_at_rank(int(np.rint(virt)))
    raise ValueError(f"Unsupported quantile interpolation method '{interpolation}'.")


def compute_float_array_statistics(
    values: np.ndarray,
    interpolation: str = "linear",
) -> Dict[str, Any]:
    """Compute bounded/unbounded partition intensity statistics using float64 accumulation."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    if flat.size == 0:
        return {
            "count": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0,
            "median": 0.0, "q25": 0.0, "q75": 0.0, "iqr": 0.0, "p2": 0.0, "p98": 0.0,
        }
    mean = float(np.mean(flat))
    std = float(np.std(flat, ddof=0))
    pcts = np.percentile(flat, [2.0, 25.0, 50.0, 75.0, 98.0], method=interpolation)
    return {
        "pixel_count": int(flat.size),
        "min": round(float(np.min(flat)), 6),
        "max": round(float(np.max(flat)), 6),
        "mean": round(mean, 6),
        "std": round(std, 6),
        "p2": round(float(pcts[0]), 6),
        "q25": round(float(pcts[1]), 6),
        "median": round(float(pcts[2]), 6),
        "q75": round(float(pcts[3]), 6),
        "p98": round(float(pcts[4]), 6),
        "iqr": round(float(pcts[3] - pcts[1]), 6),
    }


def _jaccard_topk(a: np.ndarray, b: np.ndarray, k: int = 48, highest: bool = True) -> float:
    """Compute top-k (highest) or bottom-k (lowest) spatial pixel mask overlap ratio."""
    fa = a.ravel()
    fb = b.ravel()
    if highest:
        idx_a = set(np.argpartition(fa, -k)[-k:].tolist())
        idx_b = set(np.argpartition(fb, -k)[-k:].tolist())
    else:
        idx_a = set(np.argpartition(fa, k)[:k].tolist())
        idx_b = set(np.argpartition(fb, k)[:k].tolist())
    union = len(idx_a | idx_b)
    return float(len(idx_a & idx_b) / union) if union else 1.0


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    vx = np.asarray(x, dtype=np.float64) - float(np.mean(x))
    vy = np.asarray(y, dtype=np.float64) - float(np.mean(y))
    denom = float(np.sqrt(np.sum(vx * vx) * np.sum(vy * vy)))
    if denom <= 1e-12:
        return 1.0 if (np.allclose(vx, 0.0) and np.allclose(vy, 0.0)) else 0.0
    return float(np.sum(vx * vy) / denom)


def compute_domain_information_preservation(
    pipeline_id: str,
    raw_uint8_batch: np.ndarray,
    norm_float_batch: np.ndarray,
) -> Dict[str, Any]:
    """Assess descriptive preservation of between/within-image contrast & thermal patterns on Train."""
    n = int(raw_uint8_batch.shape[0])
    raw_f = raw_uint8_batch.astype(np.float64)
    norm_f = norm_float_batch.astype(np.float64)

    raw_means = np.mean(raw_f, axis=(1, 2))
    raw_stds = np.std(raw_f, axis=(1, 2), ddof=0)
    norm_means = np.mean(norm_f, axis=(1, 2))
    norm_stds = np.std(norm_f, axis=(1, 2), ddof=0)

    # Bottom 10% contrast images in raw population
    low_c_thresh = float(np.percentile(raw_stds, 10.0))
    low_c_mask = raw_stds <= low_c_thresh

    # Spatial rank & local bright/dark preservation over deterministic sample stride (max 1500 for speed & coverage)
    step = max(1, int(np.ceil(n / 1500)))
    bright_jacc: List[float] = []
    dark_jacc: List[float] = []
    horiz_corrs: List[float] = []
    vert_corrs: List[float] = []
    pixel_corrs: List[float] = []
    rank_inversions = rank_ties = rank_pairs = 0
    for i in range(0, n, step):
        ri = raw_f[i]
        ni = norm_f[i]
        bright_jacc.append(_jaccard_topk(ri, ni, k=48, highest=True))
        dark_jacc.append(_jaccard_topk(ri, ni, k=48, highest=False))
        horiz_corrs.append(_safe_corr(np.mean(ri, axis=0), np.mean(ni, axis=0)))
        vert_corrs.append(_safe_corr(np.mean(ri, axis=1), np.mean(ni, axis=1)))
        pixel_corrs.append(_safe_corr(ri, ni))
        # Adjacent spatial pairs: monotone transforms must never reverse ordering;
        # clipping may collapse distinct input intensities into ties.
        for rd, nd in ((np.diff(ri, axis=0), np.diff(ni, axis=0)),
                       (np.diff(ri, axis=1), np.diff(ni, axis=1))):
            distinct = rd != 0
            rank_pairs += int(np.count_nonzero(distinct))
            rank_inversions += int(np.count_nonzero(rd * nd < 0))
            rank_ties += int(np.count_nonzero(distinct & (nd == 0)))

    sat_low_ratio = float(np.mean(norm_f <= float(np.min(norm_f)) + 1e-7))
    sat_high_ratio = float(np.mean(norm_f >= float(np.max(norm_f)) - 1e-7))

    return {
        "pipeline_id": pipeline_id,
        "train_samples_evaluated": n,
        "spatial_samples_evaluated": len(pixel_corrs),
        "local_distinct_pairs": rank_pairs,
        "local_rank_inversions": rank_inversions,
        "local_rank_ties_created": rank_ties,
        "local_rank_tie_ratio": round(rank_ties / max(1, rank_pairs), 6),
        "between_image_mean_std": round(float(np.std(norm_means, ddof=0)), 6),
        "raw_between_image_mean_std": round(float(np.std(raw_means, ddof=0)), 6),
        "mean_within_image_std": round(float(np.mean(norm_stds)), 6),
        "low_contrast_subset_mean_std": round(float(np.mean(norm_stds[low_c_mask])), 6),
        "bright_top5pct_jaccard_mean": round(float(np.mean(bright_jacc)), 6),
        "dark_bottom5pct_jaccard_mean": round(float(np.mean(dark_jacc)), 6),
        "horizontal_profile_corr_mean": round(float(np.mean(horiz_corrs)), 6),
        "vertical_profile_corr_mean": round(float(np.mean(vert_corrs)), 6),
        "within_image_pixel_corr_mean": round(float(np.mean(pixel_corrs)), 6),
        "boundary_min_saturation_ratio": round(sat_low_ratio, 6),
        "boundary_max_saturation_ratio": round(sat_high_ratio, 6),
    }
