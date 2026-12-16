"""Atomic artifact writer with compatibility guard for all 14 Phase 4.5 cleaning decision outputs."""

import csv
from dataclasses import asdict
import io
import json
from pathlib import Path
from typing import Any, Dict, List

from Contracts.dataset_contracts import (
    AmbiguousAnnotationRecord,
    ClassDistributionReconciliation,
    CleaningPolicyValidationResult,
    DuplicateResolutionSummary,
    ExactDuplicateResolutionConfig,
    ExclusionDecision,
    RepresentativeSelectionResult,
    SampleRetentionDecision,
    UnifiedExactDuplicateGroup,
)
from Utilities.io_utils import atomic_write_json, atomic_write_text


def _csv_str(headers: List[str], rows: List[List[Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue()


def _check_existing_compatibility(
    out_dir: Path,
    res_config: ExactDuplicateResolutionConfig,
    manifest_fingerprint: str,
    audit_fingerprint: str,
) -> None:
    """Prevent silent overwrite of incompatible policy artifacts from another policy/dataset version."""
    existing_summary = out_dir / "duplicate_resolution_summary.json"
    if not existing_summary.is_file():
        return
    try:
        with existing_summary.open("r", encoding="utf-8") as handle:
            prev = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Existing Phase 4.5 summary '{existing_summary}' is unreadable: {exc}") from exc

    mismatches: List[str] = []
    checks = (
        ("policy_version", prev.get("policy_version"), res_config.policy_version),
        ("dataset_version", prev.get("dataset_version"), res_config.expected_dataset_version),
        ("original_manifest_fingerprint", prev.get("original_manifest_fingerprint"), manifest_fingerprint),
        ("duplicate_audit_fingerprint", prev.get("duplicate_audit_fingerprint"), audit_fingerprint),
    )
    for key, old_val, new_val in checks:
        if old_val is not None and str(old_val) != str(new_val):
            mismatches.append(f"{key}: existing='{old_val}' vs current='{new_val}'")
    if mismatches:
        raise RuntimeError(
            "Incompatible existing Phase 4.5 policy artifacts detected at "
            f"'{out_dir}' ({'; '.join(mismatches)}). Refusing silent overwrite."
        )


def persist_exact_resolution_artifacts(
    res_config: ExactDuplicateResolutionConfig,
    summary_payload: Dict[str, Any],
    summary: DuplicateResolutionSummary,
    selections: List[RepresentativeSelectionResult],
    all_decisions: List[SampleRetentionDecision],
    retained_decisions: List[SampleRetentionDecision],
    exclusion_decisions: List[ExclusionDecision],
    ambiguous_records: List[AmbiguousAnnotationRecord],
    class_reconciliation: List[ClassDistributionReconciliation],
    policy_validation: CleaningPolicyValidationResult,
    unified_groups: List[UnifiedExactDuplicateGroup],
    exclusions_md: str,
    manifest_fingerprint: str,
    audit_fingerprint: str,
    policy_fingerprint: str,
    visualizations: List[str],
) -> List[str]:
    """Persist all 14 top-level Phase 4.5 decision artifacts atomically."""
    out = Path(res_config.output_decision_dir).resolve()
    viz_dir = out / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    _check_existing_compatibility(
        out_dir=out,
        res_config=res_config,
        manifest_fingerprint=manifest_fingerprint,
        audit_fingerprint=audit_fingerprint,
    )

    written: List[str] = []

    def _w_csv(name: str, headers: List[str], rows: List[List[Any]]) -> None:
        path = out / name
        atomic_write_text(path, _csv_str(headers, rows))
        written.append(str(path))

    def _w_json(name: str, payload: Any) -> None:
        path = out / name
        atomic_write_json(path, payload)
        written.append(str(path))

    def _w_text(name: str, content: str) -> None:
        path = out / name
        atomic_write_text(path, content)
        written.append(str(path))

    # 1. duplicate_resolution_summary.json
    _w_json("duplicate_resolution_summary.json", summary_payload)

    # 2. cleaning_policy_config_snapshot.json
    _w_json(
        "cleaning_policy_config_snapshot.json",
        {
            "policy_version": res_config.policy_version,
            "dataset_version": res_config.expected_dataset_version,
            "shared_benchmark_policy": res_config.shared_benchmark_policy,
            "same_class_representative_strategy": res_config.same_class_representative_strategy,
            "cross_class_quarantine_policy": res_config.cross_class_quarantine_policy,
            "cross_binary_quarantine_policy": res_config.cross_binary_quarantine_policy,
            "original_data_immutable": res_config.original_data_immutable,
            "strict_integrity_verification": res_config.strict_integrity_verification,
            "config_fingerprint": res_config.config_fingerprint,
            "original_manifest_fingerprint": manifest_fingerprint,
            "duplicate_audit_fingerprint": audit_fingerprint,
            "policy_fingerprint": policy_fingerprint,
            "visualizations_generated": [Path(v).name for v in visualizations],
        },
    )

    # 3. sample_retention_decisions.csv (all 20,000 decisions)
    retention_headers = [
        "original_sample_id", "original_image_id", "original_filepath",
        "original_class_name", "original_multiclass_label_id", "original_binary_label_id",
        "file_sha256", "pixel_sha256", "duplicate_group_id", "representative_sample_id",
        "eligibility_decision", "reason_code", "policy_version", "evidence_reference",
    ]
    _w_csv(
        "sample_retention_decisions.csv",
        retention_headers,
        [
            [
                d.original_sample_id, d.original_image_id, d.original_filepath,
                d.original_class_name, d.original_multiclass_label_id, d.original_binary_label_id,
                d.file_sha256, d.pixel_sha256, d.duplicate_group_id or "",
                d.representative_sample_id or "", d.eligibility_decision, d.reason_code,
                d.policy_version, d.evidence_reference,
            ]
            for d in all_decisions
        ],
    )

    # 4. eligible_samples_manifest.csv (19,972 retained rows; same schema, only RETAIN)
    _w_csv(
        "eligible_samples_manifest.csv",
        retention_headers,
        [
            [
                d.original_sample_id, d.original_image_id, d.original_filepath,
                d.original_class_name, d.original_multiclass_label_id, d.original_binary_label_id,
                d.file_sha256, d.pixel_sha256, d.duplicate_group_id or "",
                d.representative_sample_id or "", d.eligibility_decision, d.reason_code,
                d.policy_version, d.evidence_reference,
            ]
            for d in retained_decisions
        ],
    )

    # 5. same_class_representative_selections.csv
    _w_csv(
        "same_class_representative_selections.csv",
        [
            "unified_group_id", "original_class_name", "binary_label_id", "member_count",
            "representative_sample_id", "representative_image_id", "representative_filepath",
            "excluded_sample_ids", "excluded_image_ids", "selection_strategy", "selection_rationale",
        ],
        [
            [
                s.unified_group_id, s.original_class_name, s.binary_label_id, s.member_count,
                s.representative_sample_id, s.representative_image_id, s.representative_filepath,
                ";".join(s.excluded_sample_ids), ";".join(s.excluded_image_ids),
                s.selection_strategy, s.selection_rationale,
            ]
            for s in selections
        ],
    )

    # 6. excluded_samples_manifest.csv (all 28 excluded rows)
    exclusion_headers = [
        "original_sample_id", "original_image_id", "original_filepath",
        "original_class_name", "original_multiclass_label_id", "original_binary_label_id",
        "duplicate_group_id", "conflict_category", "representative_sample_id",
        "exclusion_decision", "reason_code", "policy_version", "evidence_reference",
    ]
    _w_csv(
        "excluded_samples_manifest.csv",
        exclusion_headers,
        [
            [
                e.original_sample_id, e.original_image_id, e.original_filepath,
                e.original_class_name, e.original_multiclass_label_id, e.original_binary_label_id,
                e.duplicate_group_id, e.conflict_category, e.representative_sample_id or "",
                e.exclusion_decision, e.reason_code, e.policy_version, e.evidence_reference,
            ]
            for e in exclusion_decisions
        ],
    )

    # 7. redundant_exact_copies_excluded.csv (16 redundant Category A copies)
    redundant_only = [e for e in exclusion_decisions if e.reason_code == "EXCLUDE_REDUNDANT_EXACT_COPY"]
    _w_csv(
        "redundant_exact_copies_excluded.csv",
        exclusion_headers,
        [
            [
                e.original_sample_id, e.original_image_id, e.original_filepath,
                e.original_class_name, e.original_multiclass_label_id, e.original_binary_label_id,
                e.duplicate_group_id, e.conflict_category, e.representative_sample_id or "",
                e.exclusion_decision, e.reason_code, e.policy_version, e.evidence_reference,
            ]
            for e in redundant_only
        ],
    )

    # 8. ambiguous_annotations_quarantine.csv (12 quarantined conflict samples)
    _w_csv(
        "ambiguous_annotations_quarantine.csv",
        [
            "original_sample_id", "original_image_id", "original_filepath",
            "original_class_name", "original_multiclass_label_id", "original_binary_label_id",
            "file_sha256", "pixel_sha256", "duplicate_group_id", "conflict_type",
            "peer_image_ids", "peer_class_labels", "affected_tasks",
            "verification_evidence", "exclusion_reason", "annotation_provenance",
            "semantic_resolution_status",
        ],
        [
            [
                r.original_sample_id, r.original_image_id, r.original_filepath,
                r.original_class_name, r.original_multiclass_label_id, r.original_binary_label_id,
                r.file_sha256, r.pixel_sha256, r.duplicate_group_id, r.conflict_type,
                ";".join(r.peer_image_ids), ";".join(r.peer_class_labels), r.affected_tasks,
                r.verification_evidence, r.exclusion_reason, r.annotation_provenance,
                r.semantic_resolution_status,
            ]
            for r in ambiguous_records
        ],
    )

    # 9. class_distribution_reconciliation.csv
    _w_csv(
        "class_distribution_reconciliation.csv",
        [
            "class_id", "original_class_name", "original_count",
            "same_class_excluded", "conflict_excluded", "total_excluded",
            "eligible_count", "retention_percentage",
        ],
        [
            [
                c.class_id, c.original_class_name, c.original_count,
                c.same_class_excluded, c.conflict_excluded, c.total_excluded,
                c.eligible_count, f"{c.retention_percentage:.4f}",
            ]
            for c in class_reconciliation
        ],
    )

    # 10. binary_distribution_reconciliation.csv
    orig_total = summary.original_samples
    elig_total = summary.total_eligible_retained
    bin_rows: List[List[Any]] = []
    for bin_id, bin_name in ((0, "Normal"), (1, "Anomaly")):
        orig_n = int(summary.original_binary_distribution.get(bin_name, 0))
        elig_n = int(summary.eligible_binary_distribution.get(bin_name, 0))
        excl_n = orig_n - elig_n
        ret_pct = (elig_n / orig_n * 100.0) if orig_n else 0.0
        orig_share = (orig_n / orig_total * 100.0) if orig_total else 0.0
        elig_share = (elig_n / elig_total * 100.0) if elig_total else 0.0
        bin_rows.append([
            bin_id, bin_name, orig_n, excl_n, elig_n,
            f"{ret_pct:.4f}", f"{orig_share:.4f}", f"{elig_share:.4f}",
        ])
    _w_csv(
        "binary_distribution_reconciliation.csv",
        [
            "binary_label_id", "binary_class_name", "original_count", "excluded_count",
            "eligible_count", "retention_percentage", "original_share_percentage", "eligible_share_percentage",
        ],
        bin_rows,
    )

    # 11. cleaning_policy_validation.json
    _w_json("cleaning_policy_validation.json", asdict(policy_validation))

    # 12. exclusions_summary.md
    _w_text("exclusions_summary.md", exclusions_md)

    # 13. resolved_audit_crosswalk.csv
    sel_by_group = {s.unified_group_id: s for s in selections}
    crosswalk_rows: List[List[Any]] = []
    for ug in sorted(unified_groups, key=lambda g: g.unified_group_id):
        if ug.conflict_category == "Category_A_Same_Class":
            sel = sel_by_group[ug.unified_group_id]
            action = "RETAIN_LOWEST_NUMERIC_ID_EXCLUDE_REDUNDANT_COPIES"
            retained_ids = sel.representative_image_id
            excluded_ids = ";".join(sel.excluded_image_ids)
            ret_cnt = 1
            exc_cnt = len(sel.excluded_image_ids)
        else:
            action = "QUARANTINE_ALL_MEMBERS_UNRESOLVED_CONFLICT"
            retained_ids = ""
            sorted_ids = sorted(ug.original_image_ids, key=lambda x: int(x))
            excluded_ids = ";".join(sorted_ids)
            ret_cnt = 0
            exc_cnt = len(sorted_ids)
        crosswalk_rows.append([
            ug.unified_group_id, ug.conflict_category, ug.relationship_type,
            ug.member_count, ";".join(ug.original_class_labels), action,
            ret_cnt, exc_cnt, retained_ids, excluded_ids,
        ])
    _w_csv(
        "resolved_audit_crosswalk.csv",
        [
            "unified_group_id", "conflict_category", "relationship_type",
            "member_count", "original_class_labels", "resolution_action",
            "retained_count", "excluded_count", "retained_image_ids", "excluded_image_ids",
        ],
        crosswalk_rows,
    )

    # 14. policy_fingerprint.sha256
    _w_text("policy_fingerprint.sha256", f"{policy_fingerprint}  duplicate_resolution_summary.json\n")

    return written
