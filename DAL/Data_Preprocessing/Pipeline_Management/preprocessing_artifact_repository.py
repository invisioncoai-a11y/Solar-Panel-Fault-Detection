"""Atomic artifact repository persisting all 11 Phase 5.1 preprocessing manifests and validation reports."""

import csv
from dataclasses import asdict
import io
import json
from pathlib import Path
from typing import Any, Dict, List

from Contracts.feature_contracts import PipelineRegistryEntry, PreprocessingConfig
from DAL.Data_Preprocessing.Pipeline_Management.pipeline_executor import PipelineExecutionStats
from Utilities.io_utils import atomic_write_json, atomic_write_text


def _csv_str(headers: List[str], rows: List[List[Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue()


def _check_existing_compatibility(
    out_dir: Path,
    pre_config: PreprocessingConfig,
    preprocessing_fingerprint: str,
) -> None:
    if pre_config.allow_incompatible_overwrite:
        return
    meta_p = out_dir / "preprocessing_metadata.json"
    if not meta_p.is_file():
        return
    try:
        prev = json.loads(meta_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Existing preprocessing metadata '{meta_p}' is unreadable: {exc}") from exc

    mismatches: List[str] = []
    for key, old_v, new_v in (
        ("dataset_version", prev.get("dataset_version"), pre_config.dataset_version),
        ("split_version", prev.get("split_version"), pre_config.split_version),
        ("pipeline_id", prev.get("pipeline_id"), pre_config.active_pipeline),
        ("preprocessing_fingerprint", prev.get("preprocessing_fingerprint"), preprocessing_fingerprint),
    ):
        if old_v is not None and str(old_v) != str(new_v):
            mismatches.append(f"{key}: existing='{old_v}' vs current='{new_v}'")
    if mismatches:
        raise RuntimeError(
            f"Incompatible existing preprocessing artifacts at '{out_dir}' ({'; '.join(mismatches)}). "
            "Refusing silent overwrite."
        )


def persist_preprocessing_artifacts(
    pre_config: PreprocessingConfig,
    entry: PipelineRegistryEntry,
    registry_entries: List[PipelineRegistryEntry],
    exec_stats: PipelineExecutionStats,
    source_fingerprints: Dict[str, str],
    fit_scope_report: Dict[str, Any],
    test_access_report: Dict[str, Any],
    integrity_checks: Dict[str, bool],
    preprocessing_fingerprint: str,
    visualizations: List[str],
) -> List[str]:
    """Persist all 11 Phase 5.1 artifacts deterministically (zero test outputs or image copies)."""
    out_dir = Path(pre_config.output_pipeline_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_existing_compatibility(out_dir, pre_config, preprocessing_fingerprint)

    written: List[str] = []

    def _w_text(fname: str, txt: str) -> None:
        p = out_dir / fname
        atomic_write_text(p, txt)
        written.append(str(p))

    def _w_json(fname: str, obj: Any) -> None:
        p = out_dir / fname
        atomic_write_json(p, obj)
        written.append(str(p))

    manifest_headers = [
        "original_sample_id", "original_image_id", "partition", "original_filepath",
        "original_class_name", "multiclass_label_id", "binary_label_id", "similarity_group_id",
        "pipeline_id", "input_shape", "output_shape", "input_channels", "output_channels",
        "input_dtype", "output_dtype", "intensity_scale", "file_sha256", "pixel_sha256",
        "validation_passed",
    ]
    # 1. preprocessing_manifest.csv (authorized train + validation ONLY)
    _w_text(
        "preprocessing_manifest.csv",
        _csv_str(manifest_headers, [[r[h] for h in manifest_headers] for r in exec_stats.manifest_rows]),
    )
    # 2. train_manifest.csv
    _w_text(
        "train_manifest.csv",
        _csv_str(manifest_headers, [[r[h] for h in manifest_headers] for r in exec_stats.train_manifest_rows]),
    )
    # 3. validation_manifest.csv
    _w_text(
        "validation_manifest.csv",
        _csv_str(manifest_headers, [[r[h] for h in manifest_headers] for r in exec_stats.validation_manifest_rows]),
    )

    # 4. numerical_validation.csv
    num_headers = [
        "original_sample_id", "original_image_id", "partition", "input_shape", "output_shape",
        "input_channels", "output_channels", "input_dtype", "output_dtype",
        "min_pixel_value", "max_pixel_value", "mae", "rmse", "max_abs_diff",
        "exact_pixel_equality_ratio", "has_nan", "has_inf", "overflow", "underflow",
        "clipped", "identity_preserved", "label_preserved", "passed",
    ]
    _w_text(
        "numerical_validation.csv",
        _csv_str(
            num_headers,
            [[getattr(rec, h) for h in num_headers] for rec in exec_stats.numerical_records],
        ),
    )

    # 5. preprocessing_metadata.json
    _w_json(
        "preprocessing_metadata.json",
        {
            "dataset_version": pre_config.dataset_version,
            "split_version": pre_config.split_version,
            "pipeline_id": pre_config.active_pipeline,
            "authorized_phase": "5.1",
            "authorized_partitions": [
                p for p, ok in (("train", pre_config.train_partition_enabled), ("validation", pre_config.validation_partition_enabled)) if ok
            ],
            "train_processed_count": exec_stats.train_processed_count,
            "validation_processed_count": exec_stats.validation_processed_count,
            "total_authorized_processed": exec_stats.train_processed_count + exec_stats.validation_processed_count,
            "test_images_accessed_for_preprocessing": 0,
            "pipeline_fingerprint": entry.pipeline_fingerprint,
            "preprocessing_fingerprint": preprocessing_fingerprint,
            "config_fingerprint": pre_config.config_fingerprint,
            "visualizations_generated": [Path(v).name for v in visualizations],
        },
    )

    # 6. pipeline_config_snapshot.json
    _w_json(
        "pipeline_config_snapshot.json",
        {
            "active_pipeline": asdict(entry),
            "pipeline_registry": [asdict(e) for e in registry_entries],
            "reconciliation_note": (
                "Earlier Phase 3 draft defined P0 as raw_float with scale=255.0 ([0,1]). "
                "Phase 5.1 specifies P0 preserves raw 0-255 pixel intensity values exactly "
                "(uint8 -> float32 cast with scale=1.0; [0,1]/Z-score normalization deferred to Phase 5.2)."
            ),
        },
    )

    # 7. preprocessing_summary.json
    _w_json(
        "preprocessing_summary.json",
        {
            "status": "COMPLETED_AND_VERIFIED" if all(integrity_checks.values()) else "FAILED",
            "pipeline_id": pre_config.active_pipeline,
            "dataset_version": pre_config.dataset_version,
            "split_version": pre_config.split_version,
            "train_processed_count": exec_stats.train_processed_count,
            "validation_processed_count": exec_stats.validation_processed_count,
            "total_authorized_processed": exec_stats.train_processed_count + exec_stats.validation_processed_count,
            "test_images_accessed_for_preprocessing": exec_stats.test_images_accessed,
            "input_shape_distribution": exec_stats.input_shape_distribution,
            "output_shape_distribution": exec_stats.output_shape_distribution,
            "input_channel_distribution": exec_stats.input_channel_distribution,
            "output_channel_distribution": exec_stats.output_channel_distribution,
            "input_dtype": pre_config.input_dtype,
            "output_dtype": pre_config.output_dtype,
            "max_observed_mae": exec_stats.max_observed_mae,
            "max_observed_rmse": exec_stats.max_observed_rmse,
            "max_observed_abs_diff": exec_stats.max_observed_abs_diff,
            "min_pixel_equality_ratio": exec_stats.min_pixel_equality_ratio,
            "invalid_samples_count": exec_stats.invalid_samples_count,
            "train_intensity_stats": exec_stats.train_intensity_stats,
            "validation_intensity_stats": exec_stats.validation_intensity_stats,
            "integrity_checks": integrity_checks,
            "pipeline_fingerprint": entry.pipeline_fingerprint,
            "preprocessing_fingerprint": preprocessing_fingerprint,
        },
    )

    # 8. fit_scope_validation.json
    _w_json("fit_scope_validation.json", fit_scope_report)

    # 9. test_access_validation.json
    _w_json("test_access_validation.json", test_access_report)

    # 10. source_artifact_fingerprints.json
    _w_json("source_artifact_fingerprints.json", source_fingerprints)

    # 11. preprocessing_fingerprint.sha256
    _w_text("preprocessing_fingerprint.sha256", f"{preprocessing_fingerprint}  preprocessing_manifest.csv\n")

    return written
