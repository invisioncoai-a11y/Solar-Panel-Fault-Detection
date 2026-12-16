"""Exclusion manifest collector and human-readable Markdown audit summary generator."""

from typing import List

from Contracts.dataset_contracts import (
    AmbiguousAnnotationRecord,
    ClassDistributionReconciliation,
    DuplicateResolutionSummary,
    ExclusionDecision,
    ExactDuplicateResolutionConfig,
    RepresentativeSelectionResult,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.cross_binary_conflict_handler import (
    CrossBinaryConflictOutput,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.cross_class_conflict_handler import (
    CrossClassConflictOutput,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.same_class_duplicate_resolver import (
    SameClassResolutionOutput,
)


def collect_exclusion_decisions(
    same_class_out: SameClassResolutionOutput,
    cross_class_out: CrossClassConflictOutput,
    cross_binary_out: CrossBinaryConflictOutput,
) -> List[ExclusionDecision]:
    """Combine and deterministically sort all excluded samples across duplicate resolution categories."""
    records = (
        list(same_class_out.exclusion_records)
        + list(cross_class_out.exclusion_records)
        + list(cross_binary_out.exclusion_records)
    )
    records.sort(key=lambda r: (int(r.original_image_id), r.original_sample_id))
    return records


def build_exclusions_summary_markdown(
    res_config: ExactDuplicateResolutionConfig,
    summary: DuplicateResolutionSummary,
    selections: List[RepresentativeSelectionResult],
    ambiguous_records: List[AmbiguousAnnotationRecord],
    class_reconciliation: List[ClassDistributionReconciliation],
    manifest_fingerprint: str,
    audit_fingerprint: str,
    policy_fingerprint: str,
) -> str:
    """Render concise audit markdown describing Phase 4.5 cleaning decisions and rationale."""
    lines: List[str] = [
        "# Exact Duplicate Resolution and Label Conflict Quarantine Summary",
        "",
        "## 1. Policy Overview and Provenance",
        "",
        f"- **Dataset Version:** `{summary.dataset_version}`",
        f"- **Cleaning Policy Version:** `{summary.policy_version}`",
        f"- **Shared Benchmark Policy (Multiclass + Binary):** `{res_config.shared_benchmark_policy}`",
        f"- **Same-Class Representative Strategy:** `{res_config.same_class_representative_strategy}`",
        f"- **Cross-Class Conflict Policy:** `{res_config.cross_class_quarantine_policy}`",
        f"- **Cross-Binary Conflict Policy:** `{res_config.cross_binary_quarantine_policy}`",
        f"- **Phase 4.2 Manifest Fingerprint:** `{manifest_fingerprint}`",
        f"- **Phase 4.4 Audit Fingerprint:** `{audit_fingerprint}`",
        f"- **Phase 4.5 Policy Fingerprint:** `{policy_fingerprint}`",
        "",
        "## 2. Dataset Count Reconciliation",
        "",
        "| Metric | Count | Percentage of Original |",
        "| --- | ---: | ---: |",
        f"| Original Immutable Samples | {summary.original_samples} | 100.00% |",
        f"| Unaffected Samples Retained (`RETAIN_UNAFFECTED`) | {summary.unaffected_retained} | "
        f"{(summary.unaffected_retained / summary.original_samples * 100.0) if summary.original_samples else 0.0:.2f}% |",
        f"| Same-Class Representatives Retained (`RETAIN_EXACT_REPRESENTATIVE`) | {summary.same_class_representatives_retained} | "
        f"{(summary.same_class_representatives_retained / summary.original_samples * 100.0) if summary.original_samples else 0.0:.2f}% |",
        f"| Redundant Exact Copies Excluded (`EXCLUDE_REDUNDANT_EXACT_COPY`) | {summary.redundant_exact_copies_excluded} | "
        f"{(summary.redundant_exact_copies_excluded / summary.original_samples * 100.0) if summary.original_samples else 0.0:.2f}% |",
        f"| Multiclass Conflict Samples Quarantined (`EXCLUDE_MULTICLASS_LABEL_CONFLICT`) | {summary.multiclass_conflict_samples_quarantined} | "
        f"{(summary.multiclass_conflict_samples_quarantined / summary.original_samples * 100.0) if summary.original_samples else 0.0:.2f}% |",
        f"| Binary Conflict Samples Quarantined (`EXCLUDE_BINARY_LABEL_CONFLICT`) | {summary.binary_conflict_samples_quarantined} | "
        f"{(summary.binary_conflict_samples_quarantined / summary.original_samples * 100.0) if summary.original_samples else 0.0:.2f}% |",
        f"| **Total Eligible Samples Retained** | **{summary.total_eligible_retained}** | **{summary.dataset_retention_percentage:.2f}%** |",
        f"| **Total Samples Logically Excluded** | **{summary.total_excluded}** | **{100.0 - summary.dataset_retention_percentage:.2f}%** |",
        "",
        "## 3. Category A — Same-Class Exact Duplicate Representative Selections",
        "",
        f"Processed `{len(selections)}` Category A groups using deterministic lowest numeric `original_image_id` retention.",
        "",
        "| Group ID | Class | Binary ID | Members | Retained ID | Excluded ID(s) |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]

    for sel in selections:
        lines.append(
            f"| `{sel.unified_group_id}` | {sel.original_class_name} | {sel.binary_label_id} | "
            f"{sel.member_count} | `{sel.representative_image_id}` | `{';'.join(sel.excluded_image_ids)}` |"
        )

    lines.extend([
        "",
        "## 4. Category B & C — Conflicting-Label Quarantine Registry",
        "",
        f"Quarantined `{len(ambiguous_records)}` ambiguous samples across "
        f"`{summary.cross_class_same_binary_quarantined}` Category B groups and "
        f"`{summary.cross_class_cross_binary_quarantined}` Category C groups "
        "(status: `UNRESOLVED_ORIGINAL_LABEL_CONFLICT`; zero automatic relabeling).",
        "",
        "| Group ID | Image ID | Original Class | Peer Image ID(s) | Peer Class(es) | Conflict Type | Reason Code |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])

    for rec in ambiguous_records:
        lines.append(
            f"| `{rec.duplicate_group_id}` | `{rec.original_image_id}` | {rec.original_class_name} | "
            f"`{';'.join(rec.peer_image_ids)}` | {';'.join(rec.peer_class_labels)} | "
            f"`{rec.conflict_type}` | `{rec.exclusion_reason}` |"
        )

    lines.extend([
        "",
        "## 5. Class-Level Distribution Reconciliation",
        "",
        "| ID | Class Name | Original | Same-Class Excluded | Conflict Excluded | Total Excluded | Eligible Retained | Retention % |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for cr in class_reconciliation:
        lines.append(
            f"| {cr.class_id} | {cr.original_class_name} | {cr.original_count} | "
            f"{cr.same_class_excluded} | {cr.conflict_excluded} | {cr.total_excluded} | "
            f"{cr.eligible_count} | {cr.retention_percentage:.2f}% |"
        )

    lines.extend([
        "",
        "## 6. Immutability and Scope Guarantee",
        "",
        "- Original archive, extracted images, `module_metadata.json`, `original_20000` manifest, "
        "and Phase 4.4 audit outputs remain completely unchanged.",
        "- All exclusions are strictly logical (`eligibility_decision=EXCLUDE`); zero files were deleted, moved, or relabeled.",
        "- Cleaned dataset version materialization (`clean_19972`) is deferred to Phase 4.7; "
        "near-duplicate analysis to Phase 4.6; dataset splitting to Phase 4.8.",
        "",
    ])
    return "\n".join(lines)
