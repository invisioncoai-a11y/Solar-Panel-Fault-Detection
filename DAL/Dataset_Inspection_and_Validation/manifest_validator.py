"""Integrity validator for the immutable original_20000 manifest bundle."""

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Set

from Contracts.dataset_contracts import (
    DatasetAcquisitionConfig,
    DatasetInspectionConfig,
    DatasetSampleRecord,
    ManifestValidationResult,
)
from DAL.Dataset_Loading.label_encoder import (
    IMMUTABLE_CLASS_MAPPING,
    encode_binary_label,
    encode_multiclass_label,
)
from DAL.Dataset_Loading.manifest_builder import compute_manifest_fingerprint

_REQUIRED_MANIFEST_FILES = (
    "dataset_manifest.csv",
    "dataset_summary.json",
    "class_mapping.json",
    "class_distribution.csv",
    "annotation_validation.csv",
    "image_validation.csv",
    "integrity_verification.json",
    "manifest_fingerprint.sha256",
)

_REQUIRED_CSV_COLUMNS = (
    "sample_id",
    "original_image_id",
    "relative_image_path",
    "original_class_name",
    "multiclass_label_id",
    "binary_label_id",
    "width",
    "height",
    "channels",
    "color_mode",
    "image_format",
    "dtype",
    "bit_depth",
    "min_pixel_value",
    "max_pixel_value",
    "file_size_bytes",
    "file_sha256",
    "pixel_sha256",
    "image_valid",
    "annotation_valid",
)


@dataclass(frozen=True)
class LoadedManifestBundle:
    """Validated manifest records plus parsed summary metadata."""

    validation: ManifestValidationResult
    samples: List[DatasetSampleRecord]
    summary_json: Dict[str, Any]


def _parse_bool(val: str) -> bool:
    return val.strip().lower() == "true"


def validate_and_load_manifest(
    acq_config: DatasetAcquisitionConfig,
    insp_config: DatasetInspectionConfig,
) -> LoadedManifestBundle:
    """Validate original_20000 manifest bundle read-only without regenerating it."""
    manifest_dir = Path(insp_config.manifest_dir).resolve()
    ext_root = Path(acq_config.extracted_dataset_path).resolve()
    errors: List[str] = []
    warnings: List[str] = []

    if not manifest_dir.is_dir():
        errors.append(f"Manifest directory missing: {manifest_dir}")
        empty_res = ManifestValidationResult(
            str(manifest_dir), False, "", "", "", 0, False, False, False, False, False,
            False, False, "", "", False, False, False, False, errors, warnings
        )
        return LoadedManifestBundle(empty_res, [], {})

    missing_files = [f for f in _REQUIRED_MANIFEST_FILES if not (manifest_dir / f).is_file()]
    if missing_files:
        errors.append(f"Missing required manifest artifact files: {missing_files}")
        res = ManifestValidationResult(
            str(manifest_dir), False, "", "", "", 0, False, False, False, False, False,
            False, False, "", "", False, False, False, False, errors, warnings
        )
        return LoadedManifestBundle(res, [], {})

    try:
        summary = json.loads((manifest_dir / "dataset_summary.json").read_text(encoding="utf-8"))
        mapping_json = json.loads((manifest_dir / "class_mapping.json").read_text(encoding="utf-8"))
        fp_line = (manifest_dir / "manifest_fingerprint.sha256").read_text(encoding="utf-8").strip()
        recorded_fp = fp_line.split()[0].lower() if fp_line else ""
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"Failed reading manifest JSON/fingerprint files: {exc}")
        res = ManifestValidationResult(
            str(manifest_dir), True, "", "", "", 0, False, False, False, False, False,
            False, False, "", "", False, False, False, False, errors, warnings
        )
        return LoadedManifestBundle(res, [], {})

    ds_version = str(summary.get("dataset_version", ""))
    schema_ver = str(summary.get("manifest_schema_version", ""))
    map_ver = str(summary.get("label_mapping_version", ""))
    if ds_version != insp_config.expected_dataset_version:
        errors.append(
            f"Dataset version mismatch: expected '{insp_config.expected_dataset_version}', got '{ds_version}'."
        )
    if schema_ver != "1.0.0":
        errors.append(f"Unexpected manifest_schema_version: '{schema_ver}'.")

    arch_sha = str(summary.get("archive_sha256", "")).lower()
    ann_sha = str(summary.get("annotation_file_sha256", "")).lower()
    arch_ok = arch_sha == insp_config.expected_archive_sha256
    ann_ok = ann_sha == insp_config.expected_annotation_sha256
    if not arch_ok:
        errors.append(f"Archive SHA-256 mismatch in manifest summary: {arch_sha} != {insp_config.expected_archive_sha256}")
    if not ann_ok:
        errors.append(f"Annotation SHA-256 mismatch in manifest summary: {ann_sha} != {insp_config.expected_annotation_sha256}")

    cls_map_ok = mapping_json.get("multiclass_name_to_id") == IMMUTABLE_CLASS_MAPPING

    samples: List[DatasetSampleRecord] = []
    sample_ids: Set[str] = set()
    orig_ids: Set[str] = set()
    rel_paths: Set[str] = set()
    dup_sids, dup_oids, dup_paths = 0, 0, 0
    bin_map_ok = True
    all_imgs_exist = True
    missing_img_count = 0

    csv_path = manifest_dir / "dataset_manifest.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        cols = tuple(reader.fieldnames or ())
        missing_cols = [c for c in _REQUIRED_CSV_COLUMNS if c not in cols]
        if missing_cols:
            errors.append(f"dataset_manifest.csv missing required columns: {missing_cols}")
            res = ManifestValidationResult(
                str(manifest_dir), True, ds_version, schema_ver, map_ver, 0, False, False,
                False, cls_map_ok, False, arch_ok, ann_ok, "", recorded_fp, False, False, False, False, errors, warnings
            )
            return LoadedManifestBundle(res, [], summary)

        for row in reader:
            sid = row["sample_id"].strip()
            oid = row["original_image_id"].strip()
            rpath = row["relative_image_path"].strip()
            cname = row["original_class_name"].strip()
            mc_id = int(row["multiclass_label_id"])
            bin_id = int(row["binary_label_id"])

            if sid in sample_ids:
                dup_sids += 1
            sample_ids.add(sid)
            if oid in orig_ids:
                dup_oids += 1
            orig_ids.add(oid)
            if rpath in rel_paths:
                dup_paths += 1
            rel_paths.add(rpath)

            if cname in IMMUTABLE_CLASS_MAPPING:
                if mc_id != encode_multiclass_label(cname) or bin_id != encode_binary_label(cname):
                    bin_map_ok = False
                    cls_map_ok = False
            else:
                cls_map_ok = False

            img_file = (ext_root / rpath).resolve()
            if not img_file.is_file():
                all_imgs_exist = False
                missing_img_count += 1

            err_list = [e.strip() for e in row.get("validation_errors", "").split(";") if e.strip()]
            warn_list = [w.strip() for w in row.get("validation_warnings", "").split(";") if w.strip()]
            samples.append(
                DatasetSampleRecord(
                    sample_id=sid,
                    original_image_id=oid,
                    relative_image_path=rpath,
                    original_class_name=cname,
                    multiclass_label_id=mc_id,
                    binary_label_id=bin_id,
                    width=int(row["width"]),
                    height=int(row["height"]),
                    channels=int(row["channels"]),
                    color_mode=row["color_mode"].strip(),
                    image_format=row["image_format"].strip(),
                    dtype=row["dtype"].strip(),
                    bit_depth=int(row["bit_depth"]),
                    min_pixel_value=int(row["min_pixel_value"]),
                    max_pixel_value=int(row["max_pixel_value"]),
                    file_size_bytes=int(row["file_size_bytes"]),
                    file_sha256=row["file_sha256"].strip(),
                    pixel_sha256=row["pixel_sha256"].strip(),
                    image_valid=_parse_bool(row["image_valid"]),
                    annotation_valid=_parse_bool(row["annotation_valid"]),
                    validation_errors=err_list,
                    validation_warnings=warn_list,
                )
            )

    if len(samples) != acq_config.expected_image_count:
        errors.append(f"Sample count mismatch: manifest has {len(samples)}, expected {acq_config.expected_image_count}.")
    if dup_sids > 0 or dup_oids > 0 or dup_paths > 0:
        errors.append(f"Manifest identifier uniqueness failure (sample={dup_sids}, img_id={dup_oids}, path={dup_paths}).")
    if missing_img_count > 0:
        errors.append(f"{missing_img_count} referenced images missing from {ext_root}.")

    computed_fp = compute_manifest_fingerprint(
        dataset_name=str(summary.get("dataset_name", acq_config.dataset_name)),
        dataset_version=ds_version,
        repository_url=str(summary.get("repository_url", acq_config.repository_url)),
        archive_sha256=arch_sha,
        annotation_file_sha256=ann_sha,
        label_mapping_version=map_ver,
        manifest_schema_version=schema_ver,
        config_fingerprint=str(summary.get("config_fingerprint", "")),
        samples=samples,
    )

    fp_match = (
        computed_fp == recorded_fp
        and computed_fp == str(summary.get("manifest_fingerprint", "")).lower()
        and computed_fp == insp_config.expected_manifest_fingerprint
    )
    if not fp_match:
        errors.append(
            f"Canonical manifest fingerprint mismatch: computed={computed_fp}, recorded={recorded_fp}, "
            f"expected={insp_config.expected_manifest_fingerprint}."
        )

    csv_class_counts: Dict[str, int] = {c: 0 for c in IMMUTABLE_CLASS_MAPPING.keys()}
    for s in samples:
        csv_class_counts[s.original_class_name] = csv_class_counts.get(s.original_class_name, 0) + 1
    csv_json_ok = (
        summary.get("total_records") == len(samples)
        and summary.get("valid_records") == sum(1 for s in samples if s.image_valid and s.annotation_valid)
        and summary.get("original_class_distribution") == csv_class_counts
    )
    if not csv_json_ok:
        errors.append("Inconsistency detected between dataset_manifest.csv and dataset_summary.json.")

    valid = len(errors) == 0
    validation = ManifestValidationResult(
        manifest_dir=str(manifest_dir),
        manifest_exists=True,
        dataset_version=ds_version,
        manifest_schema_version=schema_ver,
        label_mapping_version=map_ver,
        sample_count=len(samples),
        unique_sample_ids=dup_sids == 0,
        unique_image_ids=dup_oids == 0,
        unique_filepaths=dup_paths == 0,
        class_mapping_consistent=cls_map_ok,
        binary_mapping_consistent=bin_map_ok,
        archive_sha256_matched=arch_ok,
        annotation_sha256_matched=ann_ok,
        computed_manifest_fingerprint=computed_fp,
        recorded_manifest_fingerprint=recorded_fp,
        fingerprint_matched=fp_match,
        csv_json_consistent=csv_json_ok,
        all_referenced_images_exist=all_imgs_exist,
        valid=valid,
        errors=errors,
        warnings=warnings,
    )
    return LoadedManifestBundle(validation=validation, samples=samples, summary_json=summary)
