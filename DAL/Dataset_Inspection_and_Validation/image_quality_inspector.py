"""Diagnostic native image quality assessment (non-destructive; no sample exclusion)."""

from typing import Dict, List, Optional

import numpy as np

from Contracts.dataset_contracts import ImageQualityRecord, ImageStatisticsRecord
from DAL.Dataset_Loading.image_loader import NativeImageLoadResult


def compute_jpeg_blockiness_ratio(arr: Optional[np.ndarray]) -> float:
    """Measure ratio of 8x8 JPEG block-boundary gradient energy to interior step energy."""
    if arr is None or arr.ndim != 2 or arr.shape[0] < 16 or arr.shape[1] < 16:
        return 1.0
    img = arr.astype(np.float64)
    dh = np.abs(np.diff(img, axis=1))
    dv = np.abs(np.diff(img, axis=0))

    b_cols = [c - 1 for c in range(8, arr.shape[1], 8)]
    b_rows = [r - 1 for r in range(8, arr.shape[0], 8)]
    if not b_cols or not b_rows:
        return 1.0

    interior_cols = [c for c in range(dh.shape[1]) if c not in b_cols]
    interior_rows = [r for r in range(dv.shape[0]) if r not in b_rows]

    b_energy = float(0.5 * (dh[:, b_cols].mean() + dv[b_rows, :].mean()))
    i_energy = float(0.5 * (dh[:, interior_cols].mean() + dv[interior_rows, :].mean()))
    if i_energy <= 1e-6:
        return 1.0
    return round(b_energy / i_energy, 6)


def assess_image_quality(
    sample_id: str,
    original_image_id: str,
    original_class_name: str,
    file_size_bytes: int,
    load_result: NativeImageLoadResult,
    stats: ImageStatisticsRecord,
    thresholds: Dict[str, float],
) -> ImageQualityRecord:
    """Evaluate all diagnostic quality indicators without altering or dropping images."""
    empty_file = file_size_bytes <= 0
    corrupted = not load_result.decoded_ok or load_result.array is None
    readable = not corrupted and not empty_file

    const_eps = thresholds.get("constant_std_eps", 1e-6)
    black_max = thresholds.get("black_max_pixel", 0.0)
    white_min = thresholds.get("white_min_pixel", 255.0)
    low_rms_t = thresholds.get("low_contrast_rms_threshold", 5.0)
    low_mich_t = thresholds.get("low_contrast_michelson_threshold", 0.10)
    high_rms_t = thresholds.get("high_contrast_rms_threshold", 50.0)
    under_mean_t = thresholds.get("underexposure_mean_threshold", 50.0)
    over_mean_t = thresholds.get("overexposure_mean_threshold", 220.0)
    clip_low_t = thresholds.get("clipping_low_prop_threshold", 0.05)
    clip_high_t = thresholds.get("clipping_high_prop_threshold", 0.05)
    low_range_t = thresholds.get("low_dynamic_range_threshold", 20.0)
    block_t = thresholds.get("jpeg_blockiness_ratio_threshold", 2.0)

    is_constant = readable and (stats.std_intensity <= const_eps)
    is_black = readable and (stats.max_intensity <= black_max)
    is_white = readable and (stats.min_intensity >= white_min)
    low_contrast = readable and ((stats.std_intensity < low_rms_t) or (stats.michelson_contrast < low_mich_t))
    high_contrast = readable and (stats.std_intensity > high_rms_t)
    underexposed = readable and (stats.mean_intensity < under_mean_t)
    overexposed = readable and (stats.mean_intensity > over_mean_t)
    low_dyn = readable and (stats.dynamic_range < low_range_t)
    high_clip = readable and (
        (stats.zero_proportion >= clip_low_t) or (stats.max255_proportion >= clip_high_t)
    )
    block_ratio = compute_jpeg_blockiness_ratio(load_result.array) if readable else 1.0
    jpeg_cand = readable and (block_ratio >= block_t) and (stats.std_intensity > const_eps)

    flags: List[str] = []
    for name, triggered in [
        ("corrupted", corrupted),
        ("empty_file", empty_file),
        ("constant", is_constant),
        ("completely_black", is_black),
        ("completely_white", is_white),
        ("low_contrast", low_contrast),
        ("high_contrast", high_contrast),
        ("underexposed_candidate", underexposed),
        ("overexposed_candidate", overexposed),
        ("low_dynamic_range", low_dyn),
        ("high_clipping_candidate", high_clip),
        ("jpeg_artifact_candidate", jpeg_cand),
    ]:
        if triggered:
            flags.append(name)

    return ImageQualityRecord(
        sample_id=sample_id,
        original_image_id=original_image_id,
        original_class_name=original_class_name,
        readable=readable,
        corrupted=corrupted,
        empty_file=empty_file,
        is_constant=is_constant,
        is_completely_black=is_black,
        is_completely_white=is_white,
        low_contrast=low_contrast,
        high_contrast=high_contrast,
        underexposed_candidate=underexposed,
        overexposed_candidate=overexposed,
        low_dynamic_range=low_dyn,
        low_clipping_ratio=stats.zero_proportion,
        high_clipping_ratio=stats.max255_proportion,
        high_clipping_candidate=high_clip,
        jpeg_blockiness_ratio=block_ratio,
        jpeg_artifact_candidate=jpeg_cand,
        quality_flags=flags,
    )
