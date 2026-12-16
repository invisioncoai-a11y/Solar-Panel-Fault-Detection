"""Extracted dataset, image directory, and annotation file discovery."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class ExtractedDatasetDiscoveryReport:
    """Discovery result for extracted benchmark folder, image dir, and annotation file."""

    extracted_dataset_path: Path
    image_directory_path: Path
    annotation_file_path: Path
    extracted_dir_exists: bool
    image_dir_exists: bool
    annotation_file_exists: bool
    is_available: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def discover_extracted_dataset(
    extracted_dataset_path: Path,
    image_directory_path: Path,
    annotation_file_path: Path,
) -> ExtractedDatasetDiscoveryReport:
    """Locate the extracted dataset directory, images folder, and metadata annotation file."""
    errors: List[str] = []
    warnings: List[str] = []

    ext_path = Path(extracted_dataset_path)
    img_dir = Path(image_directory_path)
    ann_file = Path(annotation_file_path)

    ext_ok = ext_path.exists() and ext_path.is_dir()
    if not ext_ok:
        errors.append(
            f"Extracted dataset directory missing or not a directory: {ext_path}. "
            "Automatic re-extraction is disabled unless separately authorized."
        )

    img_ok = img_dir.exists() and img_dir.is_dir()
    if not img_ok:
        errors.append(f"Image directory missing or not a directory: {img_dir}.")

    ann_ok = ann_file.exists() and ann_file.is_file()
    if not ann_ok:
        errors.append(f"Annotation file missing or not a regular file: {ann_file}.")

    is_available = ext_ok and img_ok and ann_ok
    return ExtractedDatasetDiscoveryReport(
        extracted_dataset_path=ext_path,
        image_directory_path=img_dir,
        annotation_file_path=ann_file,
        extracted_dir_exists=ext_ok,
        image_dir_exists=img_ok,
        annotation_file_exists=ann_ok,
        is_available=is_available,
        errors=errors,
        warnings=warnings,
    )
