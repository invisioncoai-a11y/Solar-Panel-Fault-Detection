"""ImmutableDatasetManifest builder and deterministic manifest fingerprinter."""

from dataclasses import dataclass, field
from typing import Dict, List

from Contracts.dataset_contracts import (
    DatasetAcquisitionConfig,
    DatasetLoadingConfig,
    DatasetSampleRecord,
    ImmutableDatasetManifest,
)
from DAL.Dataset_Loading.label_encoder import IMMUTABLE_CLASS_MAPPING
from Utilities.hashing import compute_canonical_json_sha256


@dataclass(frozen=True)
class ManifestBuildOutcome:
    """Bundled ImmutableDatasetManifest plus distribution comparison diagnostics."""

    manifest: ImmutableDatasetManifest
    distribution_matches_expected: bool
    distribution_diffs: Dict[str, Dict[str, int]] = field(default_factory=dict)
    resolution_distribution: Dict[str, int] = field(default_factory=dict)
    native_grayscale_count: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def compute_manifest_fingerprint(
    dataset_name: str,
    dataset_version: str,
    repository_url: str,
    archive_sha256: str,
    annotation_file_sha256: str,
    label_mapping_version: str,
    manifest_schema_version: str,
    config_fingerprint: str,
    samples: List[DatasetSampleRecord],
) -> str:
    """Compute timestamp-free, machine-independent deterministic SHA-256 fingerprint."""
    canonical_payload = {
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "repository_url": repository_url,
        "archive_sha256": archive_sha256,
        "annotation_file_sha256": annotation_file_sha256,
        "label_mapping_version": label_mapping_version,
        "manifest_schema_version": manifest_schema_version,
        "config_fingerprint": config_fingerprint,
        "samples": [
            [
                s.sample_id,
                s.original_image_id,
                s.relative_image_path,
                s.original_class_name,
                s.multiclass_label_id,
                s.binary_label_id,
                s.width,
                s.height,
                s.channels,
                s.color_mode,
                s.image_format,
                s.dtype,
                s.bit_depth,
                s.file_size_bytes,
                s.file_sha256,
                s.pixel_sha256,
                s.image_valid,
                s.annotation_valid,
            ]
            for s in samples
        ],
    }
    return compute_canonical_json_sha256(canonical_payload)


def build_immutable_manifest(
    acq_config: DatasetAcquisitionConfig,
    load_config: DatasetLoadingConfig,
    archive_sha256: str,
    annotation_file_sha256: str,
    samples: List[DatasetSampleRecord],
) -> ManifestBuildOutcome:
    """Construct the immutable original_20000 manifest and validate class distributions."""
    orig_dist: Dict[str, int] = {cls_name: 0 for cls_name in IMMUTABLE_CLASS_MAPPING.keys()}
    bin_dist: Dict[str, int] = {"Normal": 0, "Anomaly": 0}
    res_dist: Dict[str, int] = {}
    native_gray_count = 0
    valid_count = 0

    for s in samples:
        if s.original_class_name in orig_dist:
            orig_dist[s.original_class_name] += 1
        elif s.original_class_name:
            orig_dist[s.original_class_name] = orig_dist.get(s.original_class_name, 0) + 1

        if s.binary_label_id == 0:
            bin_dist["Normal"] += 1
        elif s.binary_label_id == 1:
            bin_dist["Anomaly"] += 1

        res_key = f"{s.width}x{s.height}"
        res_dist[res_key] = res_dist.get(res_key, 0) + 1
        if s.channels == 1 and s.color_mode == "L":
            native_gray_count += 1
        if s.image_valid and s.annotation_valid:
            valid_count += 1

    invalid_count = len(samples) - valid_count

    diffs: Dict[str, Dict[str, int]] = {}
    for cls_name, expected_cnt in load_config.expected_class_counts.items():
        actual_cnt = orig_dist.get(cls_name, 0)
        if actual_cnt != expected_cnt:
            diffs[cls_name] = {
                "expected": expected_cnt,
                "actual": actual_cnt,
                "delta": actual_cnt - expected_cnt,
            }

    errors: List[str] = []
    warnings: List[str] = []
    if diffs:
        warnings.append(f"Observed class distribution differs from reference on {len(diffs)} class(es): {diffs}")
    if invalid_count > 0:
        errors.append(f"Dataset manifest contains {invalid_count} invalid sample record(s).")
        sample_error_msgs = [
            f"[{s.original_image_id}] {msg}"
            for s in samples
            if s.validation_errors
            for msg in s.validation_errors
        ]
        errors.extend(sample_error_msgs[:10])

    fingerprint = compute_manifest_fingerprint(
        dataset_name=acq_config.dataset_name,
        dataset_version=load_config.dataset_version,
        repository_url=acq_config.repository_url,
        archive_sha256=archive_sha256,
        annotation_file_sha256=annotation_file_sha256,
        label_mapping_version=load_config.label_mapping_version,
        manifest_schema_version=load_config.manifest_schema_version,
        config_fingerprint=load_config.config_fingerprint,
        samples=samples,
    )

    manifest = ImmutableDatasetManifest(
        dataset_name=acq_config.dataset_name,
        dataset_version=load_config.dataset_version,
        repository_url=acq_config.repository_url,
        archive_sha256=archive_sha256,
        annotation_file_sha256=annotation_file_sha256,
        total_records=len(samples),
        valid_records=valid_count,
        invalid_records=invalid_count,
        original_class_distribution=orig_dist,
        binary_class_distribution=bin_dist,
        label_mapping_version=load_config.label_mapping_version,
        manifest_schema_version=load_config.manifest_schema_version,
        config_fingerprint=load_config.config_fingerprint,
        manifest_fingerprint=fingerprint,
        acquisition_provenance=acq_config.acquisition_provenance,
        known_limitations=list(load_config.known_limitations),
        samples=samples,
    )

    return ManifestBuildOutcome(
        manifest=manifest,
        distribution_matches_expected=len(diffs) == 0,
        distribution_diffs=diffs,
        resolution_distribution=res_dist,
        native_grayscale_count=native_gray_count,
        errors=errors,
        warnings=warnings,
    )
