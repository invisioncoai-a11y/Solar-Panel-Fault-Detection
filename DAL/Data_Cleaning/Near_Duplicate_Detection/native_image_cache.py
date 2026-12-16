"""Bounded read-only single-pass native (40, 24) uint8 image cache."""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List

import numpy as np

from Contracts.dataset_contracts import DatasetAcquisitionConfig, DatasetSampleRecord
from DAL.Dataset_Loading.image_loader import load_native_image


@dataclass
class NativeImageCache:
    """In-memory uint8 cache of native grayscale images avoiding repeated JPEG decoding."""

    images_u8: np.ndarray
    sample_ids: List[str]
    index_by_sample_id: Dict[str, int]
    image_count: int
    height: int
    width: int
    channels: int
    dtype: str
    memory_bytes: int
    load_seconds: float
    integrity_verified: bool
    errors: List[str]


def build_native_image_cache(
    samples: List[DatasetSampleRecord],
    acq_config: DatasetAcquisitionConfig,
) -> NativeImageCache:
    """Decode each image exactly once using the canonical native uint8 grayscale loader."""
    t0 = time.perf_counter()
    ext_root = Path(acq_config.extracted_dataset_path).resolve()
    n = len(samples)
    h = acq_config.expected_height
    w = acq_config.expected_width
    ch = acq_config.expected_channels

    buf = np.empty((n, h, w), dtype=np.uint8)
    sids: List[str] = []
    idx_map: Dict[str, int] = {}
    errors: List[str] = []

    for idx, sample in enumerate(samples):
        img_path = ext_root / sample.relative_image_path
        res = load_native_image(img_path)
        if not res.decoded_ok or res.array is None:
            errors.extend(res.errors or [f"Failed loading '{sample.sample_id}'."])
            continue
        if (res.width, res.height, res.channels, res.dtype) != (w, h, ch, "uint8"):
            errors.append(
                f"Sample '{sample.sample_id}' geometry/dtype mismatch: "
                f"got ({res.width}x{res.height}x{res.channels}, {res.dtype}), expected ({w}x{h}x{ch}, uint8)."
            )
            continue
        buf[idx] = res.array
        sids.append(sample.sample_id)
        idx_map[sample.sample_id] = idx

    elapsed = round(time.perf_counter() - t0, 4)
    return NativeImageCache(
        images_u8=buf,
        sample_ids=sids,
        index_by_sample_id=idx_map,
        image_count=len(sids),
        height=h,
        width=w,
        channels=ch,
        dtype="uint8",
        memory_bytes=int(buf.nbytes),
        load_seconds=elapsed,
        integrity_verified=(len(errors) == 0 and len(sids) == n),
        errors=errors,
    )
