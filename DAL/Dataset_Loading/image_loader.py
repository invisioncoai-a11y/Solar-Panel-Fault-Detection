"""Read-only native single-channel grayscale image loader (24 x 40 uint8 JPEG)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image, UnidentifiedImageError


@dataclass(frozen=True)
class NativeImageLoadResult:
    """Decoded single-image payload preserving exact native pixel representation."""

    array: Optional[np.ndarray]
    width: int
    height: int
    channels: int
    color_mode: str
    image_format: str
    dtype: str
    bit_depth: int
    decoded_ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def load_native_image(image_path: Path) -> NativeImageLoadResult:
    """Load an image read-only without conversion, resizing, or preprocessing."""
    path = Path(image_path)
    errors: List[str] = []
    warnings: List[str] = []

    if not path.exists() or not path.is_file():
        errors.append(f"Image file missing or not a regular file: {path}")
        return NativeImageLoadResult(None, 0, 0, 0, "", "", "", 0, False, errors, warnings)

    try:
        with Image.open(path) as img:
            img.load()
            img_format = str(img.format or "").upper()
            color_mode = str(img.mode or "")
            width, height = img.size
            arr = np.asarray(img)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        errors.append(f"Failed to decode image '{path}': {exc}")
        return NativeImageLoadResult(None, 0, 0, 0, "", "", "", 0, False, errors, warnings)

    if arr.ndim == 2:
        channels = 1
    elif arr.ndim == 3:
        channels = int(arr.shape[2])
    else:
        channels = 0

    dtype_str = str(arr.dtype)
    bit_depth = int(arr.dtype.itemsize * 8)

    return NativeImageLoadResult(
        array=arr,
        width=int(width),
        height=int(height),
        channels=channels,
        color_mode=color_mode,
        image_format=img_format,
        dtype=dtype_str,
        bit_depth=bit_depth,
        decoded_ok=True,
        errors=errors,
        warnings=warnings,
    )
