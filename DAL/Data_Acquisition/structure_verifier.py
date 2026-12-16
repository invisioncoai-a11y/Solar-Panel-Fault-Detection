"""Dataset directory structure and readability verification (no pixel/manifest loading)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from Contracts.dataset_contracts import DatasetAcquisitionConfig
from DAL.Data_Acquisition.archive_discovery import ArchiveDiscoveryReport
from DAL.Data_Acquisition.extracted_dataset_discovery import ExtractedDatasetDiscoveryReport
from DAL.Data_Acquisition.local_dataset_discovery import LocalDatasetDiscoveryReport


@dataclass(frozen=True)
class StructureVerificationReport:
    """Verification status of required dataset directories and read-only compliance."""

    structure_valid: bool
    image_directory_readable: bool
    annotation_file_readable: bool
    read_only_status: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def verify_dataset_structure(
    config: DatasetAcquisitionConfig,
    local_report: LocalDatasetDiscoveryReport,
    archive_report: ArchiveDiscoveryReport,
    extracted_report: ExtractedDatasetDiscoveryReport,
) -> StructureVerificationReport:
    """Verify dataset layout and file readability without decoding pixels or full manifests."""
    errors: List[str] = []
    warnings: List[str] = []

    if not config.read_only_original_policy:
        errors.append("Read-only original dataset policy is disabled.")

    image_readable = False
    if extracted_report.image_dir_exists:
        try:
            first_jpg = next(extracted_report.image_directory_path.glob("*.jpg"), None)
            if first_jpg is None:
                errors.append(
                    f"No '.jpg' image files detected inside image directory: {extracted_report.image_directory_path}."
                )
            else:
                image_readable = True
        except OSError as exc:
            errors.append(f"Image directory is not readable ({extracted_report.image_directory_path}): {exc}")

    annotation_readable = False
    if extracted_report.annotation_file_exists:
        try:
            ann_path = extracted_report.annotation_file_path
            if ann_path.stat().st_size <= 0:
                errors.append(f"Annotation file is empty: {ann_path}.")
            else:
                with ann_path.open("rb") as handle:
                    prefix = handle.read(64).lstrip()
                if not prefix.startswith(b"{"):
                    errors.append(f"Annotation file does not appear to be valid JSON object: {ann_path}.")
                else:
                    annotation_readable = True
        except OSError as exc:
            errors.append(f"Annotation file is not readable ({extracted_report.annotation_file_path}): {exc}")

    if local_report.is_available:
        readme_path = local_report.dataset_root / "README.md"
        license_path = local_report.dataset_root / "LICENSE"
        if not readme_path.is_file():
            warnings.append(f"Optional dataset README.md not found in {local_report.dataset_root}.")
        if not license_path.is_file():
            warnings.append(f"Optional dataset LICENSE not found in {local_report.dataset_root}.")

    structure_valid = (
        local_report.is_available
        and archive_report.exists
        and archive_report.is_readable
        and archive_report.file_size_bytes > 0
        and extracted_report.is_available
        and image_readable
        and annotation_readable
        and config.read_only_original_policy
        and len(errors) == 0
    )

    return StructureVerificationReport(
        structure_valid=structure_valid,
        image_directory_readable=image_readable,
        annotation_file_readable=annotation_readable,
        read_only_status=bool(config.read_only_original_policy),
        errors=errors,
        warnings=warnings,
    )
