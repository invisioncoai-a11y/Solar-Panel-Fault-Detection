"""Dataset acquisition orchestration service and status reporting."""

from typing import List

from Contracts.dataset_contracts import DatasetAcquisitionConfig, DatasetAcquisitionResult
from DAL.Data_Acquisition.archive_discovery import discover_archive
from DAL.Data_Acquisition.checksum_verifier import verify_archive_checksum
from DAL.Data_Acquisition.extracted_dataset_discovery import discover_extracted_dataset
from DAL.Data_Acquisition.local_dataset_discovery import discover_local_dataset
from DAL.Data_Acquisition.path_resolver import resolve_dataset_paths
from DAL.Data_Acquisition.structure_verifier import verify_dataset_structure


def _deduplicate_messages(messages: List[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for msg in messages:
        if msg not in seen:
            seen.add(msg)
            ordered.append(msg)
    return ordered


class AcquisitionOrchestrationService:
    """Coordinates Phase 4.1 local discovery, checksum verification, and structure checks."""

    def execute(self, config: DatasetAcquisitionConfig) -> DatasetAcquisitionResult:
        """Run non-destructive Phase 4.1 acquisition verification and return structured result."""
        paths = resolve_dataset_paths(config)
        local_report = discover_local_dataset(paths.dataset_root)
        archive_report = discover_archive(paths.archive_path)
        extracted_report = discover_extracted_dataset(
            extracted_dataset_path=paths.extracted_dataset_path,
            image_directory_path=paths.image_directory_path,
            annotation_file_path=paths.annotation_file_path,
        )
        checksum_report = verify_archive_checksum(archive_report, config.expected_archive_sha256)
        structure_report = verify_dataset_structure(
            config=config,
            local_report=local_report,
            archive_report=archive_report,
            extracted_report=extracted_report,
        )

        errors = _deduplicate_messages(
            local_report.errors
            + archive_report.errors
            + extracted_report.errors
            + checksum_report.errors
            + structure_report.errors
        )
        warnings = _deduplicate_messages(
            local_report.warnings
            + archive_report.warnings
            + extracted_report.warnings
            + checksum_report.warnings
            + structure_report.warnings
        )

        available = (
            local_report.is_available
            and extracted_report.is_available
            and structure_report.structure_valid
            and checksum_report.checksum_matched
            and len(errors) == 0
        )
        availability_status = "AVAILABLE_AND_VERIFIED" if available else "UNAVAILABLE_OR_INVALID"

        return DatasetAcquisitionResult(
            dataset_name=config.dataset_name,
            dataset_source=config.dataset_source,
            repository_url=config.repository_url,
            archive_path=str(paths.archive_path),
            archive_size=archive_report.file_size_bytes,
            archive_sha256=checksum_report.actual_sha256,
            expected_sha256=checksum_report.expected_sha256,
            checksum_verification_status=checksum_report.status,
            extracted_dataset_path=str(paths.extracted_dataset_path),
            image_directory_path=str(paths.image_directory_path),
            annotation_file_path=str(paths.annotation_file_path),
            dataset_availability_status=availability_status,
            read_only_status=structure_report.read_only_status,
            errors=errors,
            warnings=warnings,
        )


def format_acquisition_summary(result: DatasetAcquisitionResult) -> str:
    """Format DatasetAcquisitionResult into a clean human-readable CLI summary."""
    lines = [
        "=== Phase 4.1 Dataset Acquisition & Integrity Summary ===",
        f"Dataset Name        : {result.dataset_name}",
        f"Dataset Source      : {result.dataset_source}",
        f"Repository URL      : {result.repository_url}",
        f"Availability Status : {result.dataset_availability_status}",
        f"Read-Only Policy    : {result.read_only_status}",
        f"Archive Path        : {result.archive_path}",
        f"Archive Size (bytes): {result.archive_size}",
        f"Expected SHA-256    : {result.expected_sha256}",
        f"Computed SHA-256    : {result.archive_sha256 or '<unavailable>'}",
        f"Checksum Status     : {result.checksum_verification_status}",
        f"Extracted Path      : {result.extracted_dataset_path}",
        f"Images Directory    : {result.image_directory_path}",
        f"Annotation File     : {result.annotation_file_path}",
        f"Warnings ({len(result.warnings)})        : {result.warnings or 'None'}",
        f"Errors ({len(result.errors)})          : {result.errors or 'None'}",
    ]
    return "\n".join(lines)
