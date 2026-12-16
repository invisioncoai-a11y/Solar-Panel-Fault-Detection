"""Native image property inspection and cryptographic file/pixel hashing."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np

from Contracts.dataset_contracts import DatasetAcquisitionConfig
from DAL.Dataset_Loading.image_loader import load_native_image
from Utilities.hashing import compute_bytes_sha256, compute_file_sha256


@dataclass(frozen=True)
class ImageInspectionReport:
    """Complete verification record for a single original image file."""

    exists: bool
    file_size_bytes: int
    readable: bool
    image_format: str
    width: int
    height: int
    channels: int
    color_mode: str
    dtype: str
    bit_depth: int
    min_pixel_value: int
    max_pixel_value: int
    file_sha256: str
    pixel_sha256: str
    image_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def inspect_image_properties(
    image_path: Path,
    config: DatasetAcquisitionConfig,
) -> ImageInspectionReport:
    """Inspect single image properties and SHA-256 hashes without mutating pixels."""
    path = Path(image_path)
    errors: List[str] = []
    warnings: List[str] = []

    if not path.exists() or not path.is_file():
        errors.append(f"Image file missing: {path}")
        return ImageInspectionReport(
            False, 0, False, "", 0, 0, 0, "", "", 0, 0, 0, "", "", False, errors, warnings
        )

    try:
        file_size = path.stat().st_size
        file_sha = compute_file_sha256(path)
    except OSError as exc:
        errors.append(f"Image file unreadable ({path}): {exc}")
        return ImageInspectionReport(
            True, 0, False, "", 0, 0, 0, "", "", 0, 0, 0, "", "", False, errors, warnings
        )

    if file_size <= 0:
        errors.append(f"Image file is empty (0 bytes): {path}")

    loaded = load_native_image(path)
    errors.extend(loaded.errors)
    warnings.extend(loaded.warnings)
    if not loaded.decoded_ok or loaded.array is None:
        return ImageInspectionReport(
            True, file_size, False, loaded.image_format, 0, 0, 0, loaded.color_mode,
            loaded.dtype, loaded.bit_depth, 0, 0, file_sha, "", False, errors, warnings
        )

    arr = loaded.array
    min_px = int(arr.min())
    max_px = int(arr.max())
    pixel_sha = compute_bytes_sha256(np.ascontiguousarray(arr).tobytes())

    if loaded.image_format != config.expected_image_format:
        errors.append(
            f"Unexpected format '{loaded.image_format}' (expected '{config.expected_image_format}') in {path.name}."
        )
    if loaded.width != config.expected_width or loaded.height != config.expected_height:
        errors.append(
            f"Unexpected dimensions ({loaded.width}x{loaded.height}) in {path.name} "
            f"(expected {config.expected_width}x{config.expected_height})."
        )
    if loaded.channels != config.expected_channels or loaded.color_mode != "L":
        errors.append(
            f"Unexpected channels/mode ({loaded.channels}, '{loaded.color_mode}') in {path.name} "
            "(expected 1, 'L')."
        )
    if loaded.dtype != config.expected_dtype or loaded.bit_depth != config.bit_depth:
        errors.append(
            f"Unexpected dtype/depth ({loaded.dtype}, {loaded.bit_depth}-bit) in {path.name}."
        )
    if min_px < 0 or max_px > 255:
        errors.append(f"Pixel range [{min_px}, {max_px}] exceeds uint8 [0, 255] in {path.name}.")

    image_valid = len(errors) == 0
    return ImageInspectionReport(
        exists=True,
        file_size_bytes=file_size,
        readable=True,
        image_format=loaded.image_format,
        width=loaded.width,
        height=loaded.height,
        channels=loaded.channels,
        color_mode=loaded.color_mode,
        dtype=loaded.dtype,
        bit_depth=loaded.bit_depth,
        min_pixel_value=min_px,
        max_pixel_value=max_px,
        file_sha256=file_sha,
        pixel_sha256=pixel_sha,
        image_valid=image_valid,
        errors=errors,
        warnings=warnings,
    )
