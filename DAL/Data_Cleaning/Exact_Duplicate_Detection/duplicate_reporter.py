"""Atomic artifact repository writing all 18 Phase 4.4 reports and CSV tables."""

import csv
import io
from pathlib import Path
from typing import Any, Dict, List, Tuple

from Contracts.dataset_contracts import (
    BinaryDuplicateGroup,
    DatasetSampleRecord,
    DuplicateDistributionSummary,
    DuplicateLabelConflict,
    DuplicatePolicyPreview,
    ExactDuplicateDetectionConfig,
    ExactMatchVerificationResult,
    PixelDuplicateGroup,
    UnifiedExactDuplicateGroup,
)
from DAL.Dataset_Loading.label_encoder import IMMUTABLE_CLASS_MAPPING
from Utilities.io_utils import atomic_write_json, atomic_write_text


def _csv_str(headers: List[str], rows: List[List[Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue()


def persist_exact_duplicate_artifacts(
    dup_config: ExactDuplicateDetectionConfig,
    binary_groups: List[BinaryDuplicateGroup],
    pixel_groups: List[PixelDuplicateGroup],
    unified_groups: List[UnifiedExactDuplicateGroup],
    duplicate_pairs: List[Tuple[str, DatasetSampleRecord, DatasetSampleRecord]],
    samples_by_id: Dict[str, DatasetSampleRecord],
    multiclass_conflicts: List[DuplicateLabelConflict],
    binary_conflicts: List[DuplicateLabelConflict],
    verification_results: List[ExactMatchVerificationResult],
    distribution_summary: DuplicateDistributionSummary,
    policy_previews: List[DuplicatePolicyPreview],
    policy_summary: Dict[str, object],
    leakage_risk_md: str,
    summary_json_payload: Dict[str, object],
    audit_fingerprint: str,
    visualizations: List[str],
) -> List[str]:
    """Atomically save all Phase 4.4 exact duplicate audit tables, JSONs, and MDs."""
    out = Path(dup_config.output_report_dir).resolve()
    viz_dir = out / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    written: List[str] = []

    def _w_csv(name: str, headers: List[str], rows: List[List[Any]]) -> None:
        p = out / name
        atomic_write_text(p, _csv_str(headers, rows))
        written.append(str(p))

    def _w_json(name: str, payload: Any) -> None:
        p = out / name
        atomic_write_json(p, payload)
        written.append(str(p))

    def _w_text(name: str, content: str) -> None:
        p = out / name
        atomic_write_text(p, content)
        written.append(str(p))

    # 1. exact_duplicate_summary.json
    _w_json("exact_duplicate_summary.json", summary_json_payload)

    # 2. binary_duplicate_groups.csv
    _w_csv(
        "binary_duplicate_groups.csv",
        [
            "group_id", "file_sha256", "member_count", "sample_ids", "original_image_ids",
            "relative_image_paths", "original_class_labels", "multiclass_label_ids",
            "binary_label_ids", "file_sizes", "distinct_multiclass_label_count",
            "distinct_binary_label_count", "duplicate_classification", "verification_status",
        ],
        [
            [
                g.group_id, g.file_sha256, g.member_count, ";".join(g.sample_ids),
                ";".join(g.original_image_ids), ";".join(g.relative_image_paths),
                ";".join(g.original_class_labels), ";".join(map(str, g.multiclass_label_ids)),
                ";".join(map(str, g.binary_label_ids)), ";".join(map(str, g.file_sizes)),
                g.distinct_multiclass_label_count, g.distinct_binary_label_count,
                g.duplicate_classification, g.verification_status,
            ]
            for g in binary_groups
        ],
    )

    # 3. pixel_duplicate_groups.csv
    _w_csv(
        "pixel_duplicate_groups.csv",
        [
            "group_id", "pixel_sha256", "member_count", "sample_ids", "original_class_labels",
            "file_sha256_values", "width", "height", "channels", "dtype",
            "binary_hashes_match", "verification_status",
        ],
        [
            [
                g.group_id, g.pixel_sha256, g.member_count, ";".join(g.sample_ids),
                ";".join(g.original_class_labels), ";".join(g.file_sha256_values),
                g.width, g.height, g.channels, g.dtype, g.binary_hashes_match, g.verification_status,
            ]
            for g in pixel_groups
        ],
    )

    # 4. unified_duplicate_groups.csv
    _w_csv(
        "unified_duplicate_groups.csv",
        [
            "unified_group_id", "relationship_type", "member_count", "pair_count", "excess_copy_count",
            "sample_ids", "original_image_ids", "relative_image_paths", "original_class_labels",
            "multiclass_label_ids", "binary_label_ids", "binary_group_id", "pixel_group_id",
            "distinct_multiclass_label_count", "distinct_binary_label_count",
            "multiclass_consistent", "binary_consistent", "conflict_category",
            "affected_tasks", "evaluation_risk", "verification_status",
        ],
        [
            [
                u.unified_group_id, u.relationship_type, u.member_count, u.pair_count, u.excess_copy_count,
                ";".join(u.sample_ids), ";".join(u.original_image_ids), ";".join(u.relative_image_paths),
                ";".join(u.original_class_labels), ";".join(map(str, u.multiclass_label_ids)),
                ";".join(map(str, u.binary_label_ids)), u.binary_group_id or "", u.pixel_group_id or "",
                u.distinct_multiclass_label_count, u.distinct_binary_label_count,
                u.multiclass_consistent, u.binary_consistent, u.conflict_category,
                u.affected_tasks, u.evaluation_risk, u.verification_status,
            ]
            for u in unified_groups
        ],
    )

    # 5. duplicate_group_members.csv
    mem_rows = []
    for u in unified_groups:
        for sid in u.sample_ids:
            s = samples_by_id[sid]
            mem_rows.append([
                u.unified_group_id, u.conflict_category, u.relationship_type,
                s.sample_id, s.original_image_id, s.relative_image_path,
                s.original_class_name, s.multiclass_label_id, s.binary_label_id,
                s.file_size_bytes, s.file_sha256, s.pixel_sha256, u.verification_status,
            ])
    _w_csv(
        "duplicate_group_members.csv",
        [
            "unified_group_id", "conflict_category", "relationship_type", "sample_id",
            "original_image_id", "relative_image_path", "original_class_name",
            "multiclass_label_id", "binary_label_id", "file_size_bytes",
            "file_sha256", "pixel_sha256", "verification_status",
        ],
        mem_rows,
    )

    # 6. duplicate_pairs.csv
    _w_csv(
        "duplicate_pairs.csv",
        [
            "unified_group_id", "image_id_a", "image_id_b", "sample_id_a", "sample_id_b",
            "class_a", "class_b", "binary_a", "binary_b", "multiclass_conflict", "binary_conflict",
            "file_sha256_equal", "pixel_sha256_equal",
        ],
        [
            [
                ugid, s1.original_image_id, s2.original_image_id, s1.sample_id, s2.sample_id,
                s1.original_class_name, s2.original_class_name, s1.binary_label_id, s2.binary_label_id,
                s1.original_class_name != s2.original_class_name,
                s1.binary_label_id != s2.binary_label_id,
                s1.file_sha256 == s2.file_sha256, s1.pixel_sha256 == s2.pixel_sha256,
            ]
            for ugid, s1, s2 in duplicate_pairs
        ],
    )

    # 7. same_class_duplicate_groups.csv
    same_groups = [u for u in unified_groups if u.conflict_category == "Category_A_Same_Class"]
    _w_csv(
        "same_class_duplicate_groups.csv",
        [
            "unified_group_id", "original_class_name", "binary_label_id", "member_count",
            "pair_count", "excess_copy_count", "original_image_ids", "sample_ids",
            "relationship_type", "verification_status",
        ],
        [
            [
                u.unified_group_id, u.original_class_labels[0], u.binary_label_ids[0],
                u.member_count, u.pair_count, u.excess_copy_count,
                ";".join(u.original_image_ids), ";".join(u.sample_ids),
                u.relationship_type, u.verification_status,
            ]
            for u in same_groups
        ],
    )

    # 8. multiclass_label_conflicts.csv & 9. binary_label_conflicts.csv
    conflict_headers = [
        "unified_group_id", "conflict_category", "member_count", "pair_count",
        "original_image_ids", "sample_ids", "original_class_labels",
        "multiclass_label_ids", "binary_label_ids", "affected_tasks", "description",
    ]
    def _conf_rows(items: List[DuplicateLabelConflict]) -> List[List[Any]]:
        return [
            [
                c.unified_group_id, c.conflict_category, c.member_count, c.pair_count,
                ";".join(c.original_image_ids), ";".join(c.sample_ids),
                ";".join(c.original_class_labels), ";".join(map(str, c.multiclass_label_ids)),
                ";".join(map(str, c.binary_label_ids)), c.affected_tasks, c.description,
            ]
            for c in items
        ]
    _w_csv("multiclass_label_conflicts.csv", conflict_headers, _conf_rows(multiclass_conflicts))
    _w_csv("binary_label_conflicts.csv", conflict_headers, _conf_rows(binary_conflicts))

    # 10. per_class_duplicate_distribution.csv
    pcd_headers = [
        "class_id", "original_class_name", "total_class_samples",
        "duplicate_records_involved", "duplicate_groups_involved", "duplicate_percentage_of_class",
    ]
    _w_csv(
        "per_class_duplicate_distribution.csv",
        pcd_headers,
        [[r[h] for h in pcd_headers] for r in distribution_summary.per_class_distribution],
    )

    # 11. class_conflict_matrix.csv
    cls_names = list(IMMUTABLE_CLASS_MAPPING.keys())
    mat_headers = ["class_name"] + cls_names
    _w_csv(
        "class_conflict_matrix.csv",
        mat_headers,
        [[r[h] for h in mat_headers] for r in distribution_summary.conflict_matrix],
    )

    # 12. duplicate_verification_results.csv
    _w_csv(
        "duplicate_verification_results.csv",
        [
            "candidate_group_id", "candidate_type", "member_count", "file_size_equal",
            "byte_equal", "shape_equal", "dtype_equal", "pixel_array_equal", "passed", "failure_reason",
        ],
        [
            [
                v.candidate_group_id, v.candidate_type, v.member_count,
                "" if v.file_size_equal is None else v.file_size_equal,
                "" if v.byte_equal is None else v.byte_equal,
                "" if v.shape_equal is None else v.shape_equal,
                "" if v.dtype_equal is None else v.dtype_equal,
                "" if v.pixel_array_equal is None else v.pixel_array_equal,
                v.passed, v.failure_reason,
            ]
            for v in verification_results
        ],
    )

    # 13 & 14. duplicate_policy_preview.csv & summary json
    _w_csv(
        "duplicate_policy_preview.csv",
        [
            "unified_group_id", "sample_id", "original_image_id", "original_class_name",
            "binary_label_id", "conflict_category", "shared_multiclass_action",
            "shared_reason", "binary_alternative_action", "binary_alternative_reason",
        ],
        [
            [
                p.unified_group_id, p.sample_id, p.original_image_id, p.original_class_name,
                p.binary_label_id, p.conflict_category, p.shared_multiclass_action,
                p.shared_reason, p.binary_alternative_action, p.binary_alternative_reason,
            ]
            for p in policy_previews
        ],
    )
    _w_json("duplicate_policy_preview_summary.json", policy_summary)

    # 15 & 16. markdown reports
    _w_text("duplicate_leakage_risk_report.md", leakage_risk_md)
    audit_md_lines = [
        f"# Exact Duplicate Audit Report (`{dup_config.expected_dataset_version}`)",
        "",
        f"- **Unified Duplicate Groups:** `{distribution_summary.unified_exact_duplicate_group_count}`",
        f"- **Binary / Pixel Groups:** `{distribution_summary.binary_duplicate_group_count}` / `{distribution_summary.pixel_duplicate_group_count}`",
        f"- **Images Involved / Pairs / Excess:** `{distribution_summary.images_involved_in_duplicates}` / `{distribution_summary.exact_duplicate_pairs_count}` / `{distribution_summary.excess_duplicate_copies_count}`",
        f"- **Same-Class (Cat A):** `{distribution_summary.same_class_group_count}` groups",
        f"- **Cross-Class Same-Binary (Cat B):** `{distribution_summary.cross_class_same_binary_group_count}` groups",
        f"- **Cross-Class Cross-Binary (Cat C):** `{distribution_summary.cross_class_cross_binary_group_count}` groups",
        f"- **Hypothetical Shared Clean Count:** `{policy_summary['shared_multiclass_binary_policy']['hypothetical_remaining_count']}`",
        f"- **Hypothetical Binary Alternative Count:** `{policy_summary['binary_specific_alternative_policy']['hypothetical_remaining_count']}`",
        f"- **Visualizations Generated:** `{len(visualizations)}` PNG files under `visualizations/`",
    ]
    _w_text("Exact_Duplicate_Audit_Report.md", "\n".join(audit_md_lines) + "\n")

    # 17 & 18. snapshot & fingerprint
    _w_json("audit_config_snapshot.json", {
        "expected_dataset_version": dup_config.expected_dataset_version,
        "enable_binary_hash_grouping": dup_config.enable_binary_hash_grouping,
        "enable_pixel_hash_grouping": dup_config.enable_pixel_hash_grouping,
        "verify_exact_bytes": dup_config.verify_exact_bytes,
        "verify_exact_pixels": dup_config.verify_exact_pixels,
        "group_id_strategy": dup_config.group_id_strategy,
        "representative_preview_strategy": dup_config.representative_preview_strategy,
        "audit_only": dup_config.audit_only,
        "config_fingerprint": dup_config.config_fingerprint,
    })
    _w_text("audit_fingerprint.sha256", f"{audit_fingerprint}  exact_duplicate_summary.json\n")

    return written
