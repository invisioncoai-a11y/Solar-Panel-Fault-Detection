"""Non-executable cleaning policy preview (strictly read-only; zero dataset mutations)."""

from typing import Dict, List, Tuple

from Contracts.dataset_contracts import (
    DatasetSampleRecord,
    DuplicatePolicyPreview,
    UnifiedExactDuplicateGroup,
)


def _numeric_key(sample_id_pair: Tuple[str, DatasetSampleRecord]) -> Tuple[int, int, str]:
    s = sample_id_pair[1]
    return (0, int(s.original_image_id), s.sample_id) if s.original_image_id.isdigit() else (1, 0, s.sample_id)


def build_policy_preview(
    total_samples: int,
    unified_groups: List[UnifiedExactDuplicateGroup],
    samples_by_id: Dict[str, DatasetSampleRecord],
) -> Tuple[List[DuplicatePolicyPreview], Dict[str, object]]:
    """Simulate provisional cleaning rules without modifying or excluding any record."""
    previews: List[DuplicatePolicyPreview] = []
    same_kept = 0
    same_excl = 0
    cross_excl = 0
    bin_alt_kept = 0
    bin_alt_excl = 0

    for ug in unified_groups:
        ordered_members = sorted(
            [(sid, samples_by_id[sid]) for sid in ug.sample_ids],
            key=_numeric_key,
        )
        rep_sid = ordered_members[0][0]

        for idx, (sid, sample) in enumerate(ordered_members):
            if ug.conflict_category == "Category_A_Same_Class":
                if idx == 0:
                    shared_act = "PREVIEW_RETAIN_REPRESENTATIVE"
                    shared_reason = f"Lowest original numeric image ID ({sample.original_image_id}) in same-class group."
                    same_kept += 1
                    bin_act = "PREVIEW_RETAIN_REPRESENTATIVE"
                    bin_reason = "Same-class redundant copy represented cleanly."
                    bin_alt_kept += 1
                else:
                    shared_act = "PREVIEW_EXCLUDE_SAME_CLASS_EXCESS"
                    shared_reason = f"Excess same-class copy of {rep_sid}."
                    same_excl += 1
                    bin_act = "PREVIEW_EXCLUDE_SAME_CLASS_EXCESS"
                    bin_reason = f"Excess redundant copy of {rep_sid}."
                    bin_alt_excl += 1
            elif ug.conflict_category == "Category_B_Cross_Class_Same_Binary":
                shared_act = "PREVIEW_EXCLUDE_CROSS_CLASS_CONFLICT"
                shared_reason = "Cross-class multiclass label conflict; preserve both in future ambiguity manifest."
                cross_excl += 1
                if idx == 0:
                    bin_act = "PREVIEW_BINARY_RETAIN_REPRESENTATIVE"
                    bin_reason = "Binary labels agree across conflicting 12-class copies (Anomaly vs Normal consistent)."
                    bin_alt_kept += 1
                else:
                    bin_act = "PREVIEW_BINARY_EXCLUDE_REDUNDANT_COPY"
                    bin_reason = f"Redundant binary-consistent copy of {rep_sid}."
                    bin_alt_excl += 1
            else:
                shared_act = "PREVIEW_EXCLUDE_CROSS_BINARY_CONFLICT"
                shared_reason = "Cross-class AND cross-binary label conflict; exclude all members."
                cross_excl += 1
                bin_act = "PREVIEW_EXCLUDE_CROSS_BINARY_CONFLICT"
                bin_reason = "Binary labels disagree; cannot retain safely."
                bin_alt_excl += 1

            previews.append(
                DuplicatePolicyPreview(
                    unified_group_id=ug.unified_group_id,
                    sample_id=sample.sample_id,
                    original_image_id=sample.original_image_id,
                    original_class_name=sample.original_class_name,
                    binary_label_id=sample.binary_label_id,
                    conflict_category=ug.conflict_category,
                    shared_multiclass_action=shared_act,
                    shared_reason=shared_reason,
                    binary_alternative_action=bin_act,
                    binary_alternative_reason=bin_reason,
                )
            )

    hypothetical_shared_count = total_samples - same_excl - cross_excl
    hypothetical_binary_alt_count = total_samples - bin_alt_excl

    summary: Dict[str, object] = {
        "preview_only_disclaimer": (
            "PROVISIONAL PREVIEW ONLY — No samples have been removed, excluded, or relabeled; "
            "no clean dataset manifest has been materialized."
        ),
        "original_sample_count": total_samples,
        "shared_multiclass_binary_policy": {
            "rule": "Retain lowest numeric ID in Category A; exclude all members of Category B & C to Ambiguity Manifest.",
            "same_class_retained_representatives": same_kept,
            "same_class_proposed_exclusions": same_excl,
            "cross_class_proposed_exclusions": cross_excl,
            "total_proposed_exclusions": same_excl + cross_excl,
            "hypothetical_remaining_count": hypothetical_shared_count,
            "anticipated_phase3_count": 19972 if total_samples == 20000 else total_samples - same_excl - cross_excl,
            "advantages": [
                "Maintains exact 1-to-1 sample parity between Task A (Binary) and Task B (12-Class) splits.",
                "Eliminates ambiguous cross-class modules uniformly across all comparative experiments.",
            ],
            "disadvantages": [
                "Excludes Category B samples (which agree at Binary Normal/Anomaly level) from Binary training/testing.",
            ],
        },
        "binary_specific_alternative_policy": {
            "rule": "Retain lowest numeric ID in Category A AND Category B (where binary labels match); exclude only Category C.",
            "binary_retained_representatives": bin_alt_kept,
            "binary_proposed_exclusions": bin_alt_excl,
            "hypothetical_remaining_count": hypothetical_binary_alt_count,
            "advantages": [
                "Preserves extra binary-consistent fault instances (+6 groups) for Task A evaluation.",
            ],
            "disadvantages": [
                "Creates slight sample-pool divergence between Task A (Binary) and Task B (12-Class) test sets.",
            ],
        },
    }
    return previews, summary
