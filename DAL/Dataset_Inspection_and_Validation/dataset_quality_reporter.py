"""Atomic artifact persistence and consolidated markdown report generator for Phase 4.3."""

import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from Contracts.dataset_contracts import (
    ClassDistributionRecord,
    DatasetInspectionConfig,
    DatasetQualityIssue,
    ImageQualityRecord,
    ImageStatisticsRecord,
    ManifestValidationResult,
)
from DAL.Dataset_Loading.label_encoder import IMMUTABLE_CLASS_MAPPING
from Utilities.io_utils import atomic_write_json, atomic_write_text


def _csv_str(headers: List[str], rows: List[List[Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue()


def persist_inspection_artifacts(
    insp_config: DatasetInspectionConfig,
    manifest_validation: ManifestValidationResult,
    structure_summary: Dict[str, object],
    annotation_audit: Dict[str, object],
    quality_records: List[ImageQualityRecord],
    stat_records: List[ImageStatisticsRecord],
    stats_summary: Dict[str, object],
    class_distribution: List[ClassDistributionRecord],
    imbalance_analysis: Dict[str, object],
    spatial_results: Dict[str, object],
    ordering_analysis: Dict[str, object],
    quality_issues: List[DatasetQualityIssue],
    inspection_fingerprint: str,
    visualizations: List[str],
    inspection_summary_payload: Dict[str, object],
) -> List[str]:
    """Persist all Phase 4.3 tables, JSON reports, spatial arrays, and consolidated MD report."""
    out = Path(insp_config.inspection_output_dir).resolve()
    spatial_dir = out / "spatial_statistics"
    viz_dir = out / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    spatial_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    written: List[str] = []

    # 1. dataset_inspection_summary.json
    p_sum = out / "dataset_inspection_summary.json"
    atomic_write_json(p_sum, inspection_summary_payload)
    written.append(str(p_sum))

    # 2. manifest_validation.json
    p_man = out / "manifest_validation.json"
    atomic_write_json(p_man, manifest_validation.__dict__)
    written.append(str(p_man))

    # 3. image_quality_report.csv
    q_headers = [
        "sample_id", "original_image_id", "original_class_name", "readable", "corrupted",
        "empty_file", "is_constant", "is_completely_black", "is_completely_white",
        "low_contrast", "high_contrast", "underexposed_candidate", "overexposed_candidate",
        "low_dynamic_range", "low_clipping_ratio", "high_clipping_ratio",
        "high_clipping_candidate", "jpeg_blockiness_ratio", "jpeg_artifact_candidate",
        "quality_flags",
    ]
    q_rows = [
        [
            q.sample_id, q.original_image_id, q.original_class_name, q.readable, q.corrupted,
            q.empty_file, q.is_constant, q.is_completely_black, q.is_completely_white,
            q.low_contrast, q.high_contrast, q.underexposed_candidate, q.overexposed_candidate,
            q.low_dynamic_range, q.low_clipping_ratio, q.high_clipping_ratio,
            q.high_clipping_candidate, q.jpeg_blockiness_ratio, q.jpeg_artifact_candidate,
            ";".join(q.quality_flags),
        ]
        for q in quality_records
    ]
    p_qual = out / "image_quality_report.csv"
    atomic_write_text(p_qual, _csv_str(q_headers, q_rows))
    written.append(str(p_qual))

    # 4. image_statistics.csv
    pct_keys = [f"p{p}" for p in insp_config.percentiles]
    s_headers = [
        "sample_id", "original_image_id", "original_class_name", "binary_label_id",
        "min_intensity", "max_intensity", "mean_intensity", "median_intensity",
        "std_intensity", "var_intensity", "dynamic_range", "iqr",
    ] + pct_keys + [
        "mad", "skewness", "kurtosis", "entropy_bits", "michelson_contrast",
        "rms_contrast", "zero_proportion", "max255_proportion",
    ]
    s_rows = [
        [
            s.sample_id, s.original_image_id, s.original_class_name, s.binary_label_id,
            s.min_intensity, s.max_intensity, s.mean_intensity, s.median_intensity,
            s.std_intensity, s.var_intensity, s.dynamic_range, s.iqr,
        ] + [s.percentiles.get(pk, 0.0) for pk in pct_keys] + [
            s.mad, s.skewness, s.kurtosis, s.entropy_bits, s.michelson_contrast,
            s.rms_contrast, s.zero_proportion, s.max255_proportion,
        ]
        for s in stat_records
    ]
    p_istats = out / "image_statistics.csv"
    atomic_write_text(p_istats, _csv_str(s_headers, s_rows))
    written.append(str(p_istats))

    # 5. dataset_statistics.json
    p_dstats = out / "dataset_statistics.json"
    atomic_write_json(p_dstats, {
        "structure": structure_summary,
        "annotation_quality": annotation_audit,
        "pixel_statistics": {k: v for k, v in stats_summary.items() if k != "per_class_statistics"},
    })
    written.append(str(p_dstats))

    # 6. per_class_statistics.csv
    pcs = stats_summary.get("per_class_statistics", [])
    pcs_headers = list(pcs[0].keys()) if pcs else ["original_class_name"]
    pcs_rows = [[row.get(h, "") for h in pcs_headers] for row in pcs]
    p_pcs = out / "per_class_statistics.csv"
    atomic_write_text(p_pcs, _csv_str(pcs_headers, pcs_rows))
    written.append(str(p_pcs))

    # 7. class_distribution.csv
    cd_headers = [
        "class_id", "original_class_name", "binary_label", "count", "expected_count",
        "delta", "percentage_of_total", "percentage_of_anomalies",
    ]
    cd_rows = [
        [
            c.class_id, c.original_class_name, c.binary_label, c.count, c.expected_count,
            c.delta, c.percentage_of_total, "" if c.percentage_of_anomalies is None else c.percentage_of_anomalies,
        ]
        for c in class_distribution
    ]
    p_cd = out / "class_distribution.csv"
    atomic_write_text(p_cd, _csv_str(cd_headers, cd_rows))
    written.append(str(p_cd))

    # 8. class_imbalance_report.json
    p_imb = out / "class_imbalance_report.json"
    atomic_write_json(p_imb, imbalance_analysis)
    written.append(str(p_imb))

    # 9. class_id_ranges.csv
    id_ranges = ordering_analysis.get("class_id_ranges", [])
    idr_headers = ["class_id", "original_class_name", "count", "min_id", "max_id", "span", "num_contiguous_blocks", "contiguous_blocks"]
    idr_rows = [[r[h] for h in idr_headers] for r in id_ranges]
    p_idr = out / "class_id_ranges.csv"
    atomic_write_text(p_idr, _csv_str(idr_headers, idr_rows))
    written.append(str(p_idr))

    # 10. quality_issues.csv
    qi_headers = [
        "issue_id", "dataset_version", "sample_id", "original_class_name", "issue_category",
        "severity", "description", "observed_value", "expected_value", "detection_method",
        "confirmation_status", "recommended_future_action",
    ]
    qi_rows = [
        [
            q.issue_id, q.dataset_version, q.sample_id or "", q.original_class_name or "",
            q.issue_category, q.severity, q.description, q.observed_value, q.expected_value,
            q.detection_method, q.confirmation_status, q.recommended_future_action,
        ]
        for q in quality_issues
    ]
    p_qi = out / "quality_issues.csv"
    atomic_write_text(p_qi, _csv_str(qi_headers, qi_rows))
    written.append(str(p_qi))

    # 11. spatial_statistics/ outputs
    p_sp_json = spatial_dir / "spatial_summary.json"
    atomic_write_json(p_sp_json, {
        "descriptive_only_note": spatial_results.get("descriptive_only_note", ""),
        "global_sample_count": spatial_results.get("global_sample_count", 0),
        "global_spatial_summary": spatial_results.get("global_spatial_summary", {}),
        "horizontal_profiles": spatial_results.get("horizontal_profiles", {}),
        "vertical_profiles": spatial_results.get("vertical_profiles", {}),
        "per_class_spatial_summary": spatial_results.get("per_class_spatial_summary", {}),
    })
    written.append(str(p_sp_json))

    p_sp_npz = spatial_dir / "spatial_maps_40x24.npz"
    npz_payload: Dict[str, np.ndarray] = {
        "global_mean_map": spatial_results["global_mean_map"],
        "global_std_map": spatial_results["global_std_map"],
    }
    for cls_name in IMMUTABLE_CLASS_MAPPING.keys():
        safe_cls = cls_name.replace("-", "_")
        npz_payload[f"mean_{safe_cls}"] = spatial_results["class_mean_maps"][cls_name]
        npz_payload[f"std_{safe_cls}"] = spatial_results["class_std_maps"][cls_name]
    np.savez_compressed(p_sp_npz, **npz_payload)
    written.append(str(p_sp_npz))

    # 12. inspection_config_snapshot.json
    p_cfg = out / "inspection_config_snapshot.json"
    atomic_write_json(p_cfg, {
        "expected_dataset_version": insp_config.expected_dataset_version,
        "strict_integrity_verification": insp_config.strict_integrity_verification,
        "random_seed": insp_config.random_seed,
        "quality_thresholds": insp_config.quality_thresholds,
        "percentiles": insp_config.percentiles,
        "histogram_bins": insp_config.histogram_bins,
        "visualization_settings": insp_config.visualization_settings,
        "config_fingerprint": insp_config.config_fingerprint,
    })
    written.append(str(p_cfg))

    # 13. inspection_fingerprint.sha256
    p_fp = out / "inspection_fingerprint.sha256"
    atomic_write_text(p_fp, f"{inspection_fingerprint}  dataset_inspection_summary.json\n")
    written.append(str(p_fp))

    # 14. Consolidated Markdown report
    pooled = stats_summary.get("pooled_dataset_pixels", {})
    p_md = out / "Dataset_Inspection_and_Validation_Report.md"
    md_lines = [
        "# Dataset Inspection and Validation Report (`original_20000`)",
        "",
        f"- **Dataset Version:** `{insp_config.expected_dataset_version}`",
        f"- **Manifest Valid:** `{manifest_validation.valid}` (`sample_count={manifest_validation.sample_count}`)",
        f"- **Manifest Fingerprint Verified:** `{manifest_validation.computed_manifest_fingerprint}`",
        f"- **Total Storage:** `{structure_summary.get('total_image_storage_bytes', 0):,}` bytes (`{structure_summary.get('total_image_storage_mib', 0)} MiB`)",
        f"- **Pooled Pixel Mean / Std / Entropy:** `{pooled.get('mean', 0)}` / `{pooled.get('std', 0)}` / `{pooled.get('entropy_bits', 0)} bits` (non-radiometric DN `[0, 255]`)",
        f"- **Multiclass Imbalance Ratio:** `{imbalance_analysis.get('multiclass_imbalance_ratio', 0)}:1` | **Anomaly-Only Ratio:** `{imbalance_analysis.get('anomaly_only_imbalance_ratio', 0)}:1`",
        f"- **Sequential ID Ordering Leakage Risk:** `{ordering_analysis.get('sequential_order_label_leakage_risk', False)}`",
        f"- **Quality Issues Registered:** `{len(quality_issues)}`",
        f"- **EDA Visualizations Generated:** `{len(visualizations)}` files in `visualizations/`",
    ]
    atomic_write_text(p_md, "\n".join(md_lines) + "\n")
    written.append(str(p_md))

    return written
