"""Orchestration service and structured reporting for Phase 4.2 dataset loading."""

from pathlib import Path
import time
import tracemalloc
from typing import Callable, List, Optional

from Contracts.dataset_contracts import (
    DatasetAcquisitionConfig,
    DatasetAcquisitionResult,
    DatasetLoadingConfig,
    DatasetLoadingResult,
)
from DAL.Dataset_Loading.annotation_mapper import map_annotations_to_images
from DAL.Dataset_Loading.annotation_parser import parse_annotations
from DAL.Dataset_Loading.manifest_builder import build_immutable_manifest
from DAL.Dataset_Loading.manifest_repository import IncompatibleManifestError, persist_manifest_bundle
from DAL.Dataset_Loading.metadata_loader import (
    load_raw_metadata,
    verify_extracted_against_archive,
)
from DAL.Dataset_Loading.sample_builder import build_sample_records


def _deduplicate(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


class DatasetLoadingOrchestrationService:
    """Executes Phase 4.2 metadata ingestion, native inspection, and manifest persistence."""

    def execute(
        self,
        acq_config: DatasetAcquisitionConfig,
        load_config: DatasetLoadingConfig,
        acq_result: DatasetAcquisitionResult,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> DatasetLoadingResult:
        t0 = time.perf_counter()
        tracemalloc.start()
        try:
            errors: List[str] = []
            warnings: List[str] = list(acq_result.warnings)

            if acq_result.dataset_availability_status != "AVAILABLE_AND_VERIFIED":
                errors.extend(acq_result.errors or ["Phase 4.1 dataset acquisition prerequisite failed."])
                elapsed = time.perf_counter() - t0
                _, peak = tracemalloc.get_traced_memory()
                return self._failure_result(
                    acq_config, load_config, acq_result.checksum_verification_status,
                    "UNABLE_TO_VERIFY", errors, warnings, elapsed, peak / (1024.0 * 1024.0)
                )

            archive_path = Path(acq_result.archive_path)
            ext_dataset_path = Path(acq_result.extracted_dataset_path)
            img_dir_path = Path(acq_result.image_directory_path)
            ann_path = Path(acq_result.annotation_file_path)

            integrity_report = verify_extracted_against_archive(
                archive_path=archive_path,
                extracted_dataset_path=ext_dataset_path,
                annotation_path=ann_path,
                verify_images=load_config.verify_archive_members,
            )
            errors.extend(integrity_report.errors)
            warnings.extend(integrity_report.warnings)

            # Strict stop rule if semantic discrepancy exists between ZIP and extracted annotations
            if integrity_report.comparison_outcome == "SEMANTICALLY_DIFFERENT":
                elapsed = time.perf_counter() - t0
                _, peak = tracemalloc.get_traced_memory()
                return self._failure_result(
                    acq_config, load_config, acq_result.checksum_verification_status,
                    integrity_report.comparison_outcome, _deduplicate(errors), _deduplicate(warnings),
                    elapsed, peak / (1024.0 * 1024.0)
                )

            raw_meta = load_raw_metadata(ann_path)
            errors.extend(raw_meta.errors)
            warnings.extend(raw_meta.warnings)

            parse_summary = parse_annotations(raw_meta.raw_mapping, acq_config.class_taxonomy)
            errors.extend(parse_summary.errors)
            warnings.extend(parse_summary.warnings)

            mapping_report = map_annotations_to_images(
                parse_summary=parse_summary,
                extracted_dataset_path=ext_dataset_path,
                image_directory_path=img_dir_path,
            )
            errors.extend(mapping_report.errors)
            warnings.extend(mapping_report.warnings)

            samples = build_sample_records(
                mapping_report=mapping_report,
                acq_config=acq_config,
                progress_callback=progress_callback,
            )

            build_outcome = build_immutable_manifest(
                acq_config=acq_config,
                load_config=load_config,
                archive_sha256=acq_result.archive_sha256,
                annotation_file_sha256=raw_meta.annotation_sha256,
                samples=samples,
            )
            errors.extend(build_outcome.errors)
            warnings.extend(build_outcome.warnings)
            manifest = build_outcome.manifest

            try:
                generated_artifacts = persist_manifest_bundle(
                    output_dir=Path(load_config.manifest_output_dir),
                    load_cfg=load_config,
                    manifest=manifest,
                    build_outcome=build_outcome,
                    integrity_report=integrity_report,
                    raw_metadata_report=raw_meta,
                    mapping_report=mapping_report,
                    expected_class_counts=load_config.expected_class_counts,
                )
            except IncompatibleManifestError as exc:
                errors.append(str(exc))
                generated_artifacts = []

            elapsed = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            unique_errors = _deduplicate(errors)
            unique_warnings = _deduplicate(warnings)

            decoded_count = sum(1 for s in samples if s.width > 0 and s.height > 0)
            valid_img_count = sum(1 for s in samples if s.image_valid)
            status = (
                "COMPLETED_AND_VERIFIED"
                if (not unique_errors and manifest.invalid_records == 0)
                else "COMPLETED_WITH_VALIDATION_ERRORS"
            )

            return DatasetLoadingResult(
                dataset_name=manifest.dataset_name,
                dataset_version=manifest.dataset_version,
                total_annotations=parse_summary.total_records,
                valid_annotations=parse_summary.valid_records,
                total_images_discovered=mapping_report.total_disk_images,
                decoded_images=decoded_count,
                valid_images=valid_img_count,
                mapped_records=mapping_report.matched_count,
                native_grayscale_count=build_outcome.native_grayscale_count,
                resolution_distribution=build_outcome.resolution_distribution,
                original_class_distribution=manifest.original_class_distribution,
                binary_class_distribution=manifest.binary_class_distribution,
                archive_integrity_status=acq_result.checksum_verification_status,
                annotation_integrity_status=integrity_report.comparison_outcome,
                manifest_output_dir=load_config.manifest_output_dir,
                generated_artifacts=generated_artifacts,
                manifest_fingerprint=manifest.manifest_fingerprint,
                config_fingerprint=manifest.config_fingerprint,
                runtime_seconds=round(elapsed, 4),
                peak_memory_mb=round(peak / (1024.0 * 1024.0), 4),
                status=status,
                errors=unique_errors,
                warnings=unique_warnings,
            )
        finally:
            tracemalloc.stop()

    @staticmethod
    def _failure_result(
        acq_config: DatasetAcquisitionConfig,
        load_config: DatasetLoadingConfig,
        archive_status: str,
        ann_status: str,
        errors: List[str],
        warnings: List[str],
        elapsed: float,
        peak_mb: float,
    ) -> DatasetLoadingResult:
        return DatasetLoadingResult(
            dataset_name=acq_config.dataset_name,
            dataset_version=load_config.dataset_version,
            total_annotations=0,
            valid_annotations=0,
            total_images_discovered=0,
            decoded_images=0,
            valid_images=0,
            mapped_records=0,
            native_grayscale_count=0,
            resolution_distribution={},
            original_class_distribution={},
            binary_class_distribution={},
            archive_integrity_status=archive_status,
            annotation_integrity_status=ann_status,
            manifest_output_dir=load_config.manifest_output_dir,
            generated_artifacts=[],
            manifest_fingerprint="",
            config_fingerprint=load_config.config_fingerprint,
            runtime_seconds=round(elapsed, 4),
            peak_memory_mb=round(peak_mb, 4),
            status="FAILED",
            errors=errors,
            warnings=warnings,
        )


def format_loading_summary(result: DatasetLoadingResult) -> str:
    """Format DatasetLoadingResult into a clean CLI report."""
    lines = [
        "=== Phase 4.2 Dataset Loading & Immutable Manifest Summary ===",
        f"Dataset Name             : {result.dataset_name} ({result.dataset_version})",
        f"Execution Status         : {result.status}",
        f"Archive Integrity        : {result.archive_integrity_status}",
        f"Annotation Integrity     : {result.annotation_integrity_status}",
        f"Annotations (valid/total): {result.valid_annotations} / {result.total_annotations}",
        f"Disk Images Discovered   : {result.total_images_discovered}",
        f"Images Decoded / Valid   : {result.decoded_images} / {result.valid_images}",
        f"Matched Mapped Records   : {result.mapped_records}",
        f"Native Grayscale (L,1ch) : {result.native_grayscale_count}",
        f"Resolution Distribution  : {result.resolution_distribution}",
        f"Binary Distribution      : {result.binary_class_distribution}",
        f"Class Distribution       : {result.original_class_distribution}",
        f"Config Fingerprint       : {result.config_fingerprint}",
        f"Manifest Fingerprint     : {result.manifest_fingerprint}",
        f"Manifest Output Dir      : {result.manifest_output_dir}",
        f"Artifacts Written ({len(result.generated_artifacts)})   : {[Path(p).name for p in result.generated_artifacts]}",
        f"Runtime / Peak Memory    : {result.runtime_seconds:.3f} s / {result.peak_memory_mb:.2f} MB",
        f"Warnings ({len(result.warnings)})            : {result.warnings or 'None'}",
        f"Errors ({len(result.errors)})              : {result.errors or 'None'}",
    ]
    return "\n".join(lines)
