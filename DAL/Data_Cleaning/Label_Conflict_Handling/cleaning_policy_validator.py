"""Comprehensive invariant validator guaranteeing zero remaining verified exact duplicates."""

from typing import Dict, List, Set, Tuple

from Contracts.dataset_contracts import (
    AmbiguousAnnotationRecord,
    ClassDistributionReconciliation,
    CleaningPolicyValidationResult,
    DatasetSampleRecord,
    DuplicateResolutionSummary,
    RepresentativeSelectionResult,
    SampleRetentionDecision,
    UnifiedExactDuplicateGroup,
)

_ALLOWED_EXCLUSION_REASONS = frozenset({
    "EXCLUDE_REDUNDANT_EXACT_COPY",
    "EXCLUDE_MULTICLASS_LABEL_CONFLICT",
    "EXCLUDE_BINARY_LABEL_CONFLICT",
})


def validate_cleaning_policy(
    samples: List[DatasetSampleRecord],
    samples_by_id: Dict[str, DatasetSampleRecord],
    unified_groups: List[UnifiedExactDuplicateGroup],
    selections: List[RepresentativeSelectionResult],
    all_decisions: List[SampleRetentionDecision],
    retained_decisions: List[SampleRetentionDecision],
    excluded_decisions: List[SampleRetentionDecision],
    ambiguous_records: List[AmbiguousAnnotationRecord],
    class_reconciliation: List[ClassDistributionReconciliation],
    summary: DuplicateResolutionSummary,
) -> CleaningPolicyValidationResult:
    """Validate all mathematical, deterministic, provenance, and zero-duplicate policy invariants."""
    violations: List[str] = []

    decision_by_sid: Dict[str, SampleRetentionDecision] = {}
    for dec in all_decisions:
        if dec.original_sample_id in decision_by_sid:
            violations.append(f"Duplicate sample_id '{dec.original_sample_id}' in all_decisions.")
        decision_by_sid[dec.original_sample_id] = dec

    manifest_sids = set(samples_by_id.keys())
    decision_sids = set(decision_by_sid.keys())
    total_decisions_match_original = len(all_decisions) == len(samples)
    if not total_decisions_match_original:
        violations.append(f"Decision count ({len(all_decisions)}) != original samples ({len(samples)}).")

    unique_sample_coverage = (len(all_decisions) == len(decision_sids)) and (decision_sids == manifest_sids)
    if not unique_sample_coverage:
        violations.append("Decisions do not provide exact 1-to-1 unique coverage of manifest sample IDs.")

    ret_sids = {d.original_sample_id for d in retained_decisions}
    exc_sids = {d.original_sample_id for d in excluded_decisions}
    retained_excluded_disjoint = (
        len(ret_sids & exc_sids) == 0
        and len(retained_decisions) == len(ret_sids)
        and len(excluded_decisions) == len(exc_sids)
        and (ret_sids | exc_sids) == manifest_sids
    )
    if not retained_excluded_disjoint:
        violations.append("Retained and excluded manifests are not mutually exclusive and exhaustive.")

    selections_by_group = {s.unified_group_id: s for s in selections}
    all_same_class_one_rep = True
    all_conflicts_zero_ret = True
    reps_belong_to_groups = True
    all_grouped_sids: Set[str] = set()
    conflict_member_sids: Set[str] = set()

    for group in unified_groups:
        group_sids = set(group.sample_ids)
        all_grouped_sids.update(group_sids)

        if group.conflict_category == "Category_A_Same_Class":
            group_ret = [decision_by_sid[sid] for sid in group.sample_ids if decision_by_sid[sid].eligibility_decision == "RETAIN"]
            group_exc = [decision_by_sid[sid] for sid in group.sample_ids if decision_by_sid[sid].eligibility_decision == "EXCLUDE"]
            expected_min_sid = min(
                group.sample_ids,
                key=lambda sid: (int(samples_by_id[sid].original_image_id), sid),
            )
            if len(group_ret) != 1 or len(group_exc) != (group.member_count - 1):
                all_same_class_one_rep = False
                violations.append(
                    f"Group '{group.unified_group_id}' retained {len(group_ret)} != 1 or excluded {len(group_exc)}."
                )
            elif group_ret[0].original_sample_id != expected_min_sid:
                all_same_class_one_rep = False
                violations.append(
                    f"Group '{group.unified_group_id}' retained '{group_ret[0].original_sample_id}' "
                    f"instead of lowest numeric ID '{expected_min_sid}'."
                )

            sel = selections_by_group.get(group.unified_group_id)
            if sel is None or sel.representative_sample_id not in group_sids:
                reps_belong_to_groups = False
                violations.append(f"Representative for '{group.unified_group_id}' invalid or not in group.")
            for dec in group_ret + group_exc:
                if dec.representative_sample_id not in group_sids:
                    reps_belong_to_groups = False
                    violations.append(
                        f"Decision representative '{dec.representative_sample_id}' for '{dec.original_sample_id}' "
                        f"not in group '{group.unified_group_id}'."
                    )
        else:
            conflict_member_sids.update(group_sids)
            expected_reason = (
                "EXCLUDE_BINARY_LABEL_CONFLICT"
                if group.conflict_category == "Category_C_Cross_Class_Cross_Binary"
                else "EXCLUDE_MULTICLASS_LABEL_CONFLICT"
            )
            for sid in group.sample_ids:
                dec = decision_by_sid[sid]
                if dec.eligibility_decision != "EXCLUDE" or dec.reason_code != expected_reason:
                    all_conflicts_zero_ret = False
                    violations.append(
                        f"Conflict member '{sid}' in '{group.unified_group_id}' had "
                        f"decision={dec.eligibility_decision}, reason={dec.reason_code}, expected EXCLUDE/{expected_reason}."
                    )

    no_unaffected_excluded = True
    for sid in manifest_sids - all_grouped_sids:
        dec = decision_by_sid[sid]
        if dec.eligibility_decision != "RETAIN" or dec.reason_code != "RETAIN_UNAFFECTED":
            no_unaffected_excluded = False
            violations.append(
                f"Unaffected sample '{sid}' received {dec.eligibility_decision}/{dec.reason_code}."
            )

    all_exclusions_have_reasons = all(
        d.eligibility_decision == "EXCLUDE" and d.reason_code in _ALLOWED_EXCLUSION_REASONS
        for d in excluded_decisions
    )
    if not all_exclusions_have_reasons:
        violations.append("One or more excluded samples have invalid or missing exclusion reason codes.")

    ambig_sids = {r.original_sample_id for r in ambiguous_records}
    all_conflicts_in_ambiguity = (
        len(ambiguous_records) == len(ambig_sids)
        and ambig_sids == conflict_member_sids
        and all(r.semantic_resolution_status == "UNRESOLVED_ORIGINAL_LABEL_CONFLICT" for r in ambiguous_records)
    )
    if not all_conflicts_in_ambiguity:
        violations.append(
            f"Ambiguous registry mismatch: expected {len(conflict_member_sids)} conflict members, "
            f"got {len(ambiguous_records)} rows."
        )

    original_labels_and_paths_preserved = True
    for dec in all_decisions:
        src = samples_by_id.get(dec.original_sample_id)
        if src is None:
            original_labels_and_paths_preserved = False
            continue
        if (
            dec.original_image_id != src.original_image_id
            or dec.original_filepath != src.relative_image_path
            or dec.original_class_name != src.original_class_name
            or dec.original_multiclass_label_id != src.multiclass_label_id
            or dec.original_binary_label_id != src.binary_label_id
            or dec.file_sha256 != src.file_sha256
            or dec.pixel_sha256 != src.pixel_sha256
        ):
            original_labels_and_paths_preserved = False
            violations.append(f"Sample '{dec.original_sample_id}' drifted from original manifest metadata/labels.")

    all_classes_represented = len(class_reconciliation) == 12 and all(c.eligible_count > 0 for c in class_reconciliation)
    if not all_classes_represented:
        violations.append("Not all 12 classes retain > 0 eligible samples after duplicate resolution.")

    counts_reconcile = (
        summary.total_eligible_retained + summary.total_excluded == summary.original_samples
        and summary.unaffected_retained + summary.same_class_representatives_retained == summary.total_eligible_retained
        and (
            summary.redundant_exact_copies_excluded
            + summary.multiclass_conflict_samples_quarantined
            + summary.binary_conflict_samples_quarantined
        )
        == summary.total_excluded
    )
    if not counts_reconcile:
        violations.append("Global summary counts failed reconciliation.")

    class_counts_reconcile = (
        sum(c.original_count for c in class_reconciliation) == summary.original_samples
        and sum(c.same_class_excluded for c in class_reconciliation) == summary.redundant_exact_copies_excluded
        and sum(c.conflict_excluded for c in class_reconciliation)
        == (summary.multiclass_conflict_samples_quarantined + summary.binary_conflict_samples_quarantined)
        and sum(c.total_excluded for c in class_reconciliation) == summary.total_excluded
        and sum(c.eligible_count for c in class_reconciliation) == summary.total_eligible_retained
    )
    if not class_counts_reconcile:
        violations.append("Per-class reconciliation sums failed to match global totals.")

    # Direct verification of ZERO remaining exact binary or decoded pixel duplicates in retained set
    seen_file_hashes: Dict[str, str] = {}
    seen_pixel_keys: Dict[Tuple[int, int, int, str, str], str] = {}
    remaining_dups = 0
    for dec in retained_decisions:
        src = samples_by_id[dec.original_sample_id]
        if src.file_sha256 in seen_file_hashes:
            remaining_dups += 1
            violations.append(
                f"Retained file_sha256 collision between '{seen_file_hashes[src.file_sha256]}' and '{src.sample_id}'."
            )
        else:
            seen_file_hashes[src.file_sha256] = src.sample_id

        pix_key = (src.width, src.height, src.channels, src.dtype, src.pixel_sha256)
        if pix_key in seen_pixel_keys:
            remaining_dups += 1
            violations.append(
                f"Retained pixel signature collision between '{seen_pixel_keys[pix_key]}' and '{src.sample_id}'."
            )
        else:
            seen_pixel_keys[pix_key] = src.sample_id

    for group in unified_groups:
        if sum(1 for sid in group.sample_ids if sid in ret_sids) > 1:
            remaining_dups += 1
            violations.append(f"Unified duplicate group '{group.unified_group_id}' retains multiple members.")

    passed = (len(violations) == 0) and (remaining_dups == 0)
    return CleaningPolicyValidationResult(
        total_decisions_match_original=total_decisions_match_original,
        unique_sample_coverage=unique_sample_coverage,
        retained_excluded_disjoint=retained_excluded_disjoint,
        all_same_class_one_representative=all_same_class_one_rep,
        all_conflicts_zero_retained=all_conflicts_zero_ret,
        representatives_belong_to_groups=reps_belong_to_groups,
        no_unaffected_excluded=no_unaffected_excluded,
        all_exclusions_have_reasons=all_exclusions_have_reasons,
        all_conflicts_in_ambiguity_manifest=all_conflicts_in_ambiguity,
        original_labels_and_paths_preserved=original_labels_and_paths_preserved,
        all_classes_represented=all_classes_represented,
        counts_reconcile=counts_reconcile,
        class_counts_reconcile=class_counts_reconcile,
        remaining_exact_duplicates_in_eligible=remaining_dups,
        passed=passed,
        violations=violations,
    )
