"""Reconciliation of multiclass (12-class) and binary class distributions pre- and post-resolution."""

from typing import Dict, List, Tuple

from Contracts.dataset_contracts import (
    ClassDistributionReconciliation,
    DuplicateResolutionSummary,
    ExactDuplicateResolutionConfig,
    SampleRetentionDecision,
    UnifiedExactDuplicateGroup,
)
from DAL.Dataset_Loading.label_encoder import ID_TO_CLASS_NAME, IMMUTABLE_CLASS_MAPPING


def reconcile_class_distributions(
    all_decisions: List[SampleRetentionDecision],
    unified_groups: List[UnifiedExactDuplicateGroup],
    res_config: ExactDuplicateResolutionConfig,
) -> Tuple[List[ClassDistributionReconciliation], DuplicateResolutionSummary]:
    """Reconcile per-class and binary distributions from original samples to eligible retained samples."""
    orig_counts: Dict[str, int] = {cls_name: 0 for cls_name in IMMUTABLE_CLASS_MAPPING}
    same_cls_excl: Dict[str, int] = {cls_name: 0 for cls_name in IMMUTABLE_CLASS_MAPPING}
    conflict_excl: Dict[str, int] = {cls_name: 0 for cls_name in IMMUTABLE_CLASS_MAPPING}
    eligible_counts: Dict[str, int] = {cls_name: 0 for cls_name in IMMUTABLE_CLASS_MAPPING}

    unaffected_retained = 0
    same_class_reps = 0
    redundant_copies = 0
    multiclass_conflict_samples = 0
    binary_conflict_samples = 0

    orig_binary = {"Normal": 0, "Anomaly": 0}
    eligible_binary = {"Normal": 0, "Anomaly": 0}

    for dec in all_decisions:
        cls_name = dec.original_class_name
        if cls_name not in orig_counts:
            raise ValueError(f"Unknown class name '{cls_name}' in decision manifest.")
        orig_counts[cls_name] += 1
        bin_key = "Normal" if dec.original_binary_label_id == 0 else "Anomaly"
        orig_binary[bin_key] += 1

        if dec.eligibility_decision == "RETAIN":
            eligible_counts[cls_name] += 1
            eligible_binary[bin_key] += 1
            if dec.reason_code == "RETAIN_UNAFFECTED":
                unaffected_retained += 1
            elif dec.reason_code == "RETAIN_EXACT_REPRESENTATIVE":
                same_class_reps += 1
            else:
                raise ValueError(f"Unexpected retain reason_code '{dec.reason_code}'.")
        elif dec.eligibility_decision == "EXCLUDE":
            if dec.reason_code == "EXCLUDE_REDUNDANT_EXACT_COPY":
                same_cls_excl[cls_name] += 1
                redundant_copies += 1
            elif dec.reason_code == "EXCLUDE_MULTICLASS_LABEL_CONFLICT":
                conflict_excl[cls_name] += 1
                multiclass_conflict_samples += 1
            elif dec.reason_code == "EXCLUDE_BINARY_LABEL_CONFLICT":
                conflict_excl[cls_name] += 1
                binary_conflict_samples += 1
            else:
                raise ValueError(f"Unexpected exclude reason_code '{dec.reason_code}'.")

    reconciliations: List[ClassDistributionReconciliation] = []
    affected_classes_count = 0
    for cid in sorted(ID_TO_CLASS_NAME.keys()):
        cls_name = ID_TO_CLASS_NAME[cid]
        orig_n = orig_counts[cls_name]
        s_excl = same_cls_excl[cls_name]
        c_excl = conflict_excl[cls_name]
        tot_excl = s_excl + c_excl
        elig_n = eligible_counts[cls_name]
        if orig_n - tot_excl != elig_n:
            raise RuntimeError(
                f"Class count reconciliation error for '{cls_name}': "
                f"{orig_n} - {tot_excl} != {elig_n}."
            )
        if tot_excl > 0:
            affected_classes_count += 1
        retention_pct = round((elig_n / orig_n * 100.0) if orig_n > 0 else 0.0, 4)
        reconciliations.append(
            ClassDistributionReconciliation(
                class_id=cid,
                original_class_name=cls_name,
                original_count=orig_n,
                same_class_excluded=s_excl,
                conflict_excluded=c_excl,
                total_excluded=tot_excl,
                eligible_count=elig_n,
                retention_percentage=retention_pct,
            )
        )

    cat_a_groups = sum(1 for g in unified_groups if g.conflict_category == "Category_A_Same_Class")
    cat_b_groups = sum(1 for g in unified_groups if g.conflict_category == "Category_B_Cross_Class_Same_Binary")
    cat_c_groups = sum(1 for g in unified_groups if g.conflict_category == "Category_C_Cross_Class_Cross_Binary")

    orig_nonzero = [v for v in orig_counts.values() if v > 0]
    elig_nonzero = [v for v in eligible_counts.values() if v > 0]
    orig_imbalance = round(max(orig_nonzero) / min(orig_nonzero), 4) if orig_nonzero else 0.0
    elig_imbalance = round(max(elig_nonzero) / min(elig_nonzero), 4) if elig_nonzero else 0.0

    total_original = len(all_decisions)
    total_eligible = unaffected_retained + same_class_reps
    total_excluded = redundant_copies + multiclass_conflict_samples + binary_conflict_samples
    retention_pct_overall = round((total_eligible / total_original * 100.0) if total_original > 0 else 0.0, 4)

    summary = DuplicateResolutionSummary(
        dataset_version=res_config.expected_dataset_version,
        policy_version=res_config.policy_version,
        original_samples=total_original,
        exact_duplicate_groups_processed=len(unified_groups),
        same_class_groups_resolved=cat_a_groups,
        cross_class_same_binary_quarantined=cat_b_groups,
        cross_class_cross_binary_quarantined=cat_c_groups,
        unaffected_retained=unaffected_retained,
        same_class_representatives_retained=same_class_reps,
        redundant_exact_copies_excluded=redundant_copies,
        multiclass_conflict_samples_quarantined=multiclass_conflict_samples,
        binary_conflict_samples_quarantined=binary_conflict_samples,
        total_eligible_retained=total_eligible,
        total_excluded=total_excluded,
        dataset_retention_percentage=retention_pct_overall,
        original_binary_distribution=orig_binary,
        eligible_binary_distribution=eligible_binary,
        original_multiclass_imbalance_ratio=orig_imbalance,
        eligible_multiclass_imbalance_ratio=elig_imbalance,
        affected_classes_count=affected_classes_count,
    )
    return reconciliations, summary
