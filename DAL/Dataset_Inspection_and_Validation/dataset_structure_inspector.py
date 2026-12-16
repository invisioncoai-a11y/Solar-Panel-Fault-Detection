"""Dataset structural audit reusing verified Phase 4.2 manifest attributes."""

from collections import Counter
from typing import Dict, List

import numpy as np

from Contracts.dataset_contracts import DatasetSampleRecord


def inspect_dataset_structure(samples: List[DatasetSampleRecord]) -> Dict[str, object]:
    """Compute structural storage, file-size, format, and shape distributions from manifest."""
    if not samples:
        return {
            "total_records": 0,
            "image_count": 0,
            "annotation_count": 0,
            "valid_record_count": 0,
            "invalid_record_count": 0,
            "total_image_storage_bytes": 0,
            "total_image_storage_mib": 0.0,
            "file_size_distribution_bytes": {},
            "image_format_distribution": {},
            "resolution_distribution": {},
            "channel_distribution": {},
            "color_mode_distribution": {},
            "dtype_distribution": {},
            "bit_depth_distribution": {},
        }

    file_sizes = np.array([s.file_size_bytes for s in samples], dtype=np.int64)
    total_bytes = int(file_sizes.sum())
    valid_records = sum(1 for s in samples if s.image_valid and s.annotation_valid)
    valid_ann = sum(1 for s in samples if s.annotation_valid)
    valid_img = sum(1 for s in samples if s.image_valid)

    return {
        "total_records": len(samples),
        "image_count": valid_img,
        "annotation_count": valid_ann,
        "valid_record_count": valid_records,
        "invalid_record_count": len(samples) - valid_records,
        "total_image_storage_bytes": total_bytes,
        "total_image_storage_mib": round(total_bytes / (1024.0 * 1024.0), 4),
        "file_size_distribution_bytes": {
            "min": int(file_sizes.min()),
            "max": int(file_sizes.max()),
            "mean": round(float(file_sizes.mean()), 4),
            "median": float(np.median(file_sizes)),
            "std": round(float(file_sizes.std(ddof=0)), 4),
            "p05": float(np.percentile(file_sizes, 5)),
            "p95": float(np.percentile(file_sizes, 95)),
        },
        "image_format_distribution": dict(Counter(s.image_format for s in samples)),
        "resolution_distribution": dict(Counter(f"{s.width}x{s.height}" for s in samples)),
        "channel_distribution": {str(k): v for k, v in Counter(s.channels for s in samples).items()},
        "color_mode_distribution": dict(Counter(s.color_mode for s in samples)),
        "dtype_distribution": dict(Counter(s.dtype for s in samples)),
        "bit_depth_distribution": {str(k): v for k, v in Counter(s.bit_depth for s in samples).items()},
    }
