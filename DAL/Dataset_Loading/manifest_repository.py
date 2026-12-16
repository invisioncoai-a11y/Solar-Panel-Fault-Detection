"""Atomic repository persisting the immutable original_20000 manifest artifacts."""

import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List

from Contracts.dataset_contracts import DatasetLoadingConfig, ImmutableDatasetManifest
from DAL.Dataset_Loading.annotation_mapper import AnnotationMappingReport
from DAL.Dataset_Loading.label_encoder import (
    IMMUTABLE_CLASS_MAPPING,
    NORMAL_CLASS_NAME,
    export_class_mapping_metadata,
)
from DAL.Dataset_Loading.metadata_loader import OriginalIntegrityReport, RawMetadataLoadReport
from DAL.Dataset_Loading.manifest_builder import ManifestBuildOutcome
from Utilities.io_utils import atomic_write_json, atomic_write_text


class IncompatibleManifestError(RuntimeError):
    """Raised when an existing persisted manifest has an incompatible schema or mapping version."""


def _csv_to_string(headers: List[str], rows: List[List[Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue()


def _check_existing_compatibility(output_dir: Path, load_cfg: DatasetLoadingConfig) -> None:
    summary_file = output_dir / "dataset_summary.json"
    if not summary_file.is_file() or load_cfg.allow_incompatible_overwrite:
        return
    try:
        existing = json.loads(summary_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IncompatibleManifestError(
            f"Existing dataset_summary.json at {summary_file} could not be parsed safely: {exc}"
        ) from exc

    mismatches = []
    for field, expected in [
        ("dataset_version", load_cfg.dataset_version),
        ("manifest_schema_version", load_cfg.manifest_schema_version),
        ("label_mapping_version", load_cfg.label_mapping_version),
    ]:
        actual = existing.get(field)
        if actual != expected:
            mismatches.append(f"{field}: existing={actual!r} != current={expected!r}")
    if mismatches:
        raise IncompatibleManifestError(
            "Refusing silent overwrite of incompatible persisted manifest: " + "; ".join(mismatches)
        )


def persist_manifest_bundle(
    output_dir: Path,
    load_cfg: DatasetLoadingConfig,
    manifest: ImmutableDatasetManifest,
    build_outcome: ManifestBuildOutcome,
    integrity_report: OriginalIntegrityReport,
    raw_metadata_report: RawMetadataLoadReport,
    mapping_report: AnnotationMappingReport,
    expected_class_counts: Dict[str, int],
) -> List[str]:
    """Atomically write all 8 Phase 4.2 metadata artifacts under manifest_output_dir."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    _check_existing_compatibility(out, load_cfg)

    written: List[str] = []

    # 1. dataset_manifest.csv
    manifest_headers = [
        "sample_id", "original_image_id", "relative_image_path", "original_class_name",
        "multiclass_label_id", "binary_label_id", "width", "height", "channels",
        "color_mode", "image_format", "dtype", "bit_depth", "min_pixel_value",
        "max_pixel_value", "file_size_bytes", "file_sha256", "pixel_sha256",
        "image_valid", "annotation_valid", "validation_errors", "validation_warnings",
    ]
    manifest_rows = [
        [
            s.sample_id, s.original_image_id, s.relative_image_path, s.original_class_name,
            s.multiclass_label_id, s.binary_label_id, s.width, s.height, s.channels,
            s.color_mode, s.image_format, s.dtype, s.bit_depth, s.min_pixel_value,
            s.max_pixel_value, s.file_size_bytes, s.file_sha256, s.pixel_sha256,
            s.image_valid, s.annotation_valid,
            "; ".join(s.validation_errors), "; ".join(s.validation_warnings),
        ]
        for s in manifest.samples
    ]
    p1 = out / "dataset_manifest.csv"
    atomic_write_text(p1, _csv_to_string(manifest_headers, manifest_rows))
    written.append(str(p1))

    # 2. dataset_summary.json
    summary_payload = {
        "dataset_name": manifest.dataset_name,
        "dataset_version": manifest.dataset_version,
        "repository_url": manifest.repository_url,
        "archive_sha256": manifest.archive_sha256,
        "annotation_file_sha256": manifest.annotation_file_sha256,
        "total_records": manifest.total_records,
        "valid_records": manifest.valid_records,
        "invalid_records": manifest.invalid_records,
        "native_grayscale_count": build_outcome.native_grayscale_count,
        "resolution_distribution": build_outcome.resolution_distribution,
        "original_class_distribution": manifest.original_class_distribution,
        "binary_class_distribution": manifest.binary_class_distribution,
        "distribution_matches_expected": build_outcome.distribution_matches_expected,
        "distribution_diffs": build_outcome.distribution_diffs,
        "label_mapping_version": manifest.label_mapping_version,
        "manifest_schema_version": manifest.manifest_schema_version,
        "config_fingerprint": manifest.config_fingerprint,
        "manifest_fingerprint": manifest.manifest_fingerprint,
        "acquisition_provenance": manifest.acquisition_provenance,
        "known_limitations": manifest.known_limitations,
    }
    p2 = out / "dataset_summary.json"
    atomic_write_json(p2, summary_payload)
    written.append(str(p2))

    # 3. class_mapping.json
    p3 = out / "class_mapping.json"
    atomic_write_json(p3, export_class_mapping_metadata(manifest.label_mapping_version))
    written.append(str(p3))

    # 4. class_distribution.csv
    dist_headers = [
        "class_id", "original_class_name", "binary_label", "actual_count",
        "expected_phase1_count", "delta", "percentage",
    ]
    total_n = max(1, manifest.total_records)
    dist_rows = []
    for cls_name, cls_id in IMMUTABLE_CLASS_MAPPING.items():
        actual = manifest.original_class_distribution.get(cls_name, 0)
        expected = expected_class_counts.get(cls_name, actual)
        binary_str = "Normal (0)" if cls_name == NORMAL_CLASS_NAME else "Anomaly (1)"
        pct = round((actual / total_n) * 100.0, 4)
        dist_rows.append([cls_id, cls_name, binary_str, actual, expected, actual - expected, pct])
    p4 = out / "class_distribution.csv"
    atomic_write_text(p4, _csv_to_string(dist_headers, dist_rows))
    written.append(str(p4))

    # 5. annotation_validation.csv
    ann_headers = [
        "sample_id", "original_image_id", "relative_image_path", "original_class_name",
        "annotation_valid", "validation_errors", "validation_warnings",
    ]
    ann_rows = [
        [
            s.sample_id, s.original_image_id, s.relative_image_path, s.original_class_name,
            s.annotation_valid, "; ".join(s.validation_errors), "; ".join(s.validation_warnings),
        ]
        for s in manifest.samples
    ]
    p5 = out / "annotation_validation.csv"
    atomic_write_text(p5, _csv_to_string(ann_headers, ann_rows))
    written.append(str(p5))

    # 6. image_validation.csv
    img_headers = [
        "sample_id", "original_image_id", "relative_image_path", "width", "height",
        "channels", "color_mode", "image_format", "dtype", "bit_depth",
        "min_pixel_value", "max_pixel_value", "file_size_bytes", "file_sha256",
        "pixel_sha256", "image_valid", "validation_errors",
    ]
    img_rows = [
        [
            s.sample_id, s.original_image_id, s.relative_image_path, s.width, s.height,
            s.channels, s.color_mode, s.image_format, s.dtype, s.bit_depth,
            s.min_pixel_value, s.max_pixel_value, s.file_size_bytes, s.file_sha256,
            s.pixel_sha256, s.image_valid, "; ".join(s.validation_errors),
        ]
        for s in manifest.samples
    ]
    p6 = out / "image_validation.csv"
    atomic_write_text(p6, _csv_to_string(img_headers, img_rows))
    written.append(str(p6))

    # 7. integrity_verification.json
    integrity_payload = {
        "archive_annotation_member": integrity_report.archive_annotation_member,
        "archive_annotation_bytes": integrity_report.archive_annotation_bytes,
        "extracted_annotation_bytes": integrity_report.extracted_annotation_bytes,
        "archive_annotation_sha256": integrity_report.archive_annotation_sha256,
        "extracted_annotation_sha256": integrity_report.extracted_annotation_sha256,
        "binary_equal": integrity_report.binary_equal,
        "utf8_valid": integrity_report.utf8_valid,
        "archive_has_bom": integrity_report.archive_has_bom,
        "extracted_has_bom": integrity_report.extracted_has_bom,
        "archive_line_endings": integrity_report.archive_line_endings,
        "extracted_line_endings": integrity_report.extracted_line_endings,
        "json_parse_valid": integrity_report.json_parse_valid,
        "semantic_json_equal": integrity_report.semantic_json_equal,
        "comparison_outcome": integrity_report.comparison_outcome,
        "archive_image_count": integrity_report.archive_image_count,
        "matched_image_count": integrity_report.matched_image_count,
        "mismatched_images_count": len(integrity_report.mismatched_images),
        "missing_extracted_images_count": len(integrity_report.missing_extracted_images),
        "duplicate_json_keys_count": len(raw_metadata_report.duplicate_json_keys),
        "images_without_annotations_count": len(mapping_report.images_without_annotations),
        "annotations_without_images_count": len(mapping_report.annotations_without_images),
    }
    p7 = out / "integrity_verification.json"
    atomic_write_json(p7, integrity_payload)
    written.append(str(p7))

    # 8. manifest_fingerprint.sha256
    p8 = out / "manifest_fingerprint.sha256"
    atomic_write_text(p8, f"{manifest.manifest_fingerprint}  dataset_manifest.csv\n")
    written.append(str(p8))

    return written
