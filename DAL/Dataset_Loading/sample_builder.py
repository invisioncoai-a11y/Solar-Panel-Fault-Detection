"""Immutable DatasetSampleRecord builder preserving all original records."""

from pathlib import Path
from typing import Callable, List, Optional, Tuple

from Contracts.dataset_contracts import DatasetAcquisitionConfig, DatasetSampleRecord
from DAL.Dataset_Loading.annotation_mapper import AnnotationMappingReport, MappedSamplePair
from DAL.Dataset_Loading.image_property_inspector import ImageInspectionReport, inspect_image_properties
from DAL.Dataset_Loading.label_encoder import encode_binary_label, encode_multiclass_label


def _canonical_id_sort_key(pair: MappedSamplePair) -> Tuple[int, int, str]:
    raw_id = pair.annotation.original_image_id
    if raw_id.isdigit():
        return (0, int(raw_id), raw_id)
    return (1, 0, raw_id)


def build_sample_records(
    mapping_report: AnnotationMappingReport,
    acq_config: DatasetAcquisitionConfig,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    progress_interval: int = 5000,
) -> List[DatasetSampleRecord]:
    """Inspect all mapped images sequentially and build canonical immutable DatasetSampleRecords."""
    ordered_pairs = sorted(mapping_report.mapped_pairs, key=_canonical_id_sort_key)
    total = len(ordered_pairs)
    samples: List[DatasetSampleRecord] = []

    for idx, pair in enumerate(ordered_pairs, start=1):
        ann = pair.annotation
        path_res = pair.path_result

        if path_res.resolved_path is not None and pair.image_exists:
            img_report: ImageInspectionReport = inspect_image_properties(
                image_path=path_res.resolved_path,
                config=acq_config,
            )
        else:
            missing_errors = list(path_res.errors)
            if path_res.resolved_path is not None and not pair.image_exists:
                missing_errors.append(f"Image file missing on disk: {path_res.resolved_path}")
            img_report = ImageInspectionReport(
                exists=False, file_size_bytes=0, readable=False, image_format="",
                width=0, height=0, channels=0, color_mode="", dtype="", bit_depth=0,
                min_pixel_value=0, max_pixel_value=0, file_sha256="", pixel_sha256="",
                image_valid=False, errors=missing_errors, warnings=[],
            )

        rec_errors = list(ann.errors) + list(path_res.errors) + list(img_report.errors)
        rec_warnings = list(ann.warnings) + list(img_report.warnings)

        if ann.annotation_valid and ann.original_class_name:
            try:
                multiclass_id = encode_multiclass_label(ann.original_class_name)
                binary_id = encode_binary_label(ann.original_class_name)
            except ValueError as exc:
                multiclass_id = -1
                binary_id = -1
                rec_errors.append(str(exc))
        else:
            multiclass_id = -1
            binary_id = -1

        sample = DatasetSampleRecord(
            sample_id=f"ISM_{ann.original_image_id}",
            original_image_id=ann.original_image_id,
            relative_image_path=ann.relative_image_path,
            original_class_name=ann.original_class_name,
            multiclass_label_id=multiclass_id,
            binary_label_id=binary_id,
            width=img_report.width,
            height=img_report.height,
            channels=img_report.channels,
            color_mode=img_report.color_mode,
            image_format=img_report.image_format,
            dtype=img_report.dtype,
            bit_depth=img_report.bit_depth,
            min_pixel_value=img_report.min_pixel_value,
            max_pixel_value=img_report.max_pixel_value,
            file_size_bytes=img_report.file_size_bytes,
            file_sha256=img_report.file_sha256,
            pixel_sha256=img_report.pixel_sha256,
            image_valid=img_report.image_valid and path_res.path_valid and pair.image_exists,
            annotation_valid=ann.annotation_valid and multiclass_id >= 0,
            validation_errors=rec_errors,
            validation_warnings=rec_warnings,
        )
        samples.append(sample)

        if progress_callback is not None and (idx % progress_interval == 0 or idx == total):
            progress_callback(idx, total)

    return samples
