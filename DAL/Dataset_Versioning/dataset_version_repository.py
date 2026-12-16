"""Atomic repository persisting all 16 artifacts of clean_19972 without copying images."""

import csv
from dataclasses import asdict
import io
import json
from pathlib import Path
from typing import Any, Dict, List

from Contracts.dataset_contracts import (
    CleanSampleRecord,
    DatasetVersioningConfig,
    DatasetVersionValidationResult,
)
from DAL.Dataset_Loading.label_encoder import export_class_mapping_metadata
from DAL.Dataset_Versioning.similarity_group_integrator import IntegratedSimilarityGroups
from Utilities.io_utils import atomic_write_json, atomic_write_text


def _csv_str(headers: List[str], rows: List[List[Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue()


def _check_existing_compatibility(
    out_dir: Path,
    ver_config: DatasetVersioningConfig,
    version_fingerprint: str,
) -> None:
    """Prevent silent overwrite of incompatible dataset version manifests."""
    if ver_config.allow_incompatible_overwrite:
        return
    meta_p = out_dir / "dataset_version_metadata.json"
    if not meta_p.is_file():
        return
    try:
        prev = json.loads(meta_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Existing version metadata '{meta_p}' is unreadable: {exc}") from exc

    mismatches: List[str] = []
    for key, old_v, new_v in (
        ("target_dataset_version", prev.get("target_dataset_version"), ver_config.target_dataset_version),
        ("approved_grouping_policy_name", prev.get("approved_grouping_policy_name"), ver_config.approved_grouping_policy_name),
        ("dataset_version_fingerprint", prev.get("dataset_version_fingerprint"), version_fingerprint),
    ):
        if old_v is not None and str(old_v) != str(new_v):
            mismatches.append(f"{key}: existing='{old_v}' vs current='{new_v}'")
    if mismatches:
        raise RuntimeError(
            f"Incompatible existing dataset version at '{out_dir}' ({'; '.join(mismatches)}). "
            "Refusing silent overwrite."
        )


def persist_dataset_version_artifacts(
    ver_config: DatasetVersioningConfig,
    clean_records: List[CleanSampleRecord],
    clean_cls_counts: Dict[str, int],
    clean_bin_counts: Dict[str, int],
    comparison_rows: List[Dict[str, object]],
    exclusion_lineage: List[Dict[str, Any]],
    groups: IntegratedSimilarityGroups,
    validation: DatasetVersionValidationResult,
    source_fingerprints: Dict[str, str],
    version_fingerprint: str,
    version_report_md: str,
) -> List[str]:
    """Atomically write all 16 immutable version files under dataset/processed/clean_19972/."""
    out = Path(ver_config.output_version_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    _check_existing_compatibility(out, ver_config, version_fingerprint)

    written: List[str] = []

    def _w_csv(name: str, headers: List[str], rows: List[List[Any]]) -> None:
        dest = out / name
        atomic_write_text(dest, _csv_str(headers, rows))
        written.append(str(dest))

    def _w_json(name: str, payload: Any) -> None:
        dest = out / name
        atomic_write_json(dest, payload)
        written.append(str(dest))

    def _w_text(name: str, content: str) -> None:
        dest = out / name
        atomic_write_text(dest, content)
        written.append(str(dest))

    # 1. dataset_manifest.csv
    _w_csv(
        "dataset_manifest.csv",
        [
            "original_sample_id", "original_image_id", "original_filepath",
            "original_class_name", "multiclass_label_id", "binary_label_id",
            "width", "height", "channels", "image_format", "color_mode", "dtype", "bit_depth",
            "file_sha256", "pixel_sha256", "retention_decision", "retention_reason_code",
            "exact_duplicate_group_id", "similarity_group_id", "similarity_group_size",
            "similarity_group_category", "similarity_grouping_policy", "source_dataset_version",
            "source_manifest_fingerprint", "source_cleaning_policy_fingerprint", "source_grouping_fingerprint",
        ],
        [
            [
                r.original_sample_id, r.original_image_id, r.original_filepath,
                r.original_class_name, r.multiclass_label_id, r.binary_label_id,
                r.width, r.height, r.channels, r.image_format, r.color_mode, r.dtype, r.bit_depth,
                r.file_sha256, r.pixel_sha256, r.retention_decision, r.retention_reason_code,
                r.exact_duplicate_group_id, r.similarity_group_id, r.similarity_group_size,
                r.similarity_group_category, r.similarity_grouping_policy, r.source_dataset_version,
                r.source_manifest_fingerprint, r.source_cleaning_policy_fingerprint, r.source_grouping_fingerprint,
            ]
            for r in clean_records
        ],
    )

    # 2. dataset_version_metadata.json
    _w_json(
        "dataset_version_metadata.json",
        {
            "dataset_name": "InfraredSolarModules",
            "target_dataset_version": ver_config.target_dataset_version,
            "source_dataset_version": ver_config.source_dataset_version,
            "approved_grouping_policy_name": ver_config.approved_grouping_policy_name,
            "grouping_policy_version": ver_config.grouping_policy_version,
            "materialization_mode": "logical_manifest_only_zero_image_copy",
            "retained_samples": len(clean_records),
            "excluded_samples": len(exclusion_lineage),
            "dataset_version_fingerprint": version_fingerprint,
            "config_fingerprint": ver_config.config_fingerprint,
        },
    )

    # 3. dataset_summary.json
    _w_json(
        "dataset_summary.json",
        {
            "target_dataset_version": ver_config.target_dataset_version,
            "total_original_samples": len(clean_records) + len(exclusion_lineage),
            "retained_samples": len(clean_records),
            "excluded_samples": len(exclusion_lineage),
            "class_distribution": clean_cls_counts,
            "binary_distribution": clean_bin_counts,
            "similarity_groups_count": groups.total_groups,
            "singleton_groups_count": groups.singleton_groups,
            "multi_member_groups_count": groups.multi_member_groups,
            "mixed_label_groups_count": groups.mixed_label_groups,
            "accepted_edges_count": len(groups.accepted_edge_rows),
            "dataset_version_fingerprint": version_fingerprint,
        },
    )

    # 4. class_mapping.json
    _w_json("class_mapping.json", export_class_mapping_metadata("ism_12class_v1"))

    # 5. class_distribution.csv
    _w_csv(
        "class_distribution.csv",
        ["class_id", "original_class_name", "clean_count", "clean_share_percentage"],
        [
            [r["class_id"], r["original_class_name"], r["clean_count"], r["clean_share_percentage"]]
            for r in comparison_rows
        ],
    )

    # 6. binary_distribution.json
    tot = len(clean_records)
    _w_json(
        "binary_distribution.json",
        {
            "Normal": {
                "binary_label_id": 0,
                "count": clean_bin_counts["Normal"],
                "share_percentage": round((clean_bin_counts["Normal"] / tot * 100.0) if tot else 0.0, 4),
            },
            "Anomaly": {
                "binary_label_id": 1,
                "count": clean_bin_counts["Anomaly"],
                "share_percentage": round((clean_bin_counts["Anomaly"] / tot * 100.0) if tot else 0.0, 4),
            },
        },
    )

    # 7. exclusion_lineage.csv
    exc_headers = [
        "original_sample_id", "original_image_id", "original_filepath",
        "original_class_name", "original_multiclass_label_id", "original_binary_label_id",
        "exact_duplicate_group_id", "conflict_category", "retained_representative_sample_id",
        "exclusion_decision", "reason_code", "policy_version", "evidence_reference",
        "target_dataset_version", "target_version_status",
    ]
    _w_csv("exclusion_lineage.csv", exc_headers, [[r[h] for h in exc_headers] for r in exclusion_lineage])

    # 8. similarity_groups.csv
    if groups.group_rows:
        g_hdrs = list(groups.group_rows[0].keys())
        _w_csv("similarity_groups.csv", g_hdrs, [[r[h] for h in g_hdrs] for r in groups.group_rows])
    else:
        _w_csv("similarity_groups.csv", ["similarity_group_id", "member_count"], [])

    # 9. similarity_group_members.csv
    if groups.group_member_rows:
        m_hdrs = list(groups.group_member_rows[0].keys())
        _w_csv("similarity_group_members.csv", m_hdrs, [[r[h] for h in m_hdrs] for r in groups.group_member_rows])
    else:
        _w_csv("similarity_group_members.csv", ["similarity_group_id", "original_sample_id"], [])

    # 10. similarity_group_assignments.csv
    a_hdrs = list(groups.assignment_rows[0].keys())
    _w_csv("similarity_group_assignments.csv", a_hdrs, [[r[h] for h in a_hdrs] for r in groups.assignment_rows])

    # 11. accepted_similarity_edges.csv
    if groups.accepted_edge_rows:
        e_hdrs = list(groups.accepted_edge_rows[0].keys())
        _w_csv("accepted_similarity_edges.csv", e_hdrs, [[r[h] for h in e_hdrs] for r in groups.accepted_edge_rows])
    else:
        _w_csv("accepted_similarity_edges.csv", ["edge_id", "canonical_pair_id"], [])

    # 12. dataset_version_validation.json
    _w_json("dataset_version_validation.json", asdict(validation))

    # 13. original_vs_clean_comparison.csv
    cmp_headers = [
        "class_id", "original_class_name", "original_count", "excluded_count",
        "clean_count", "retention_percentage", "original_share_percentage", "clean_share_percentage",
    ]
    _w_csv("original_vs_clean_comparison.csv", cmp_headers, [[r[h] for h in cmp_headers] for r in comparison_rows])

    # 14. source_artifact_fingerprints.json
    _w_json("source_artifact_fingerprints.json", source_fingerprints)

    # 15. dataset_version_fingerprint.sha256
    _w_text("dataset_version_fingerprint.sha256", f"{version_fingerprint}  dataset_manifest.csv\n")

    # 16. Clean_Dataset_Version_Report.md
    _w_text("Clean_Dataset_Version_Report.md", version_report_md)

    return written
