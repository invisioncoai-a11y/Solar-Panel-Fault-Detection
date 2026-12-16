"""Deterministic resolver for Category A verified same-class exact duplicate groups."""

from dataclasses import dataclass
from typing import Dict, List

from Contracts.dataset_contracts import (
    DatasetSampleRecord,
    ExclusionDecision,
    ExactDuplicateResolutionConfig,
    RepresentativeSelectionResult,
    SampleRetentionDecision,
    UnifiedExactDuplicateGroup,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.representative_selector import (
    select_deterministic_representative,
)


@dataclass(frozen=True)
class SameClassResolutionOutput:
    """Outputs produced by resolving all Category A same-class duplicate groups."""

    selections: List[RepresentativeSelectionResult]
    retained_decisions: Dict[str, SampleRetentionDecision]
    excluded_decisions: Dict[str, SampleRetentionDecision]
    exclusion_records: List[ExclusionDecision]


def _evidence_ref(group: UnifiedExactDuplicateGroup, evidence_map: Dict[str, str]) -> str:
    refs: List[str] = []
    if group.binary_group_id and group.binary_group_id in evidence_map:
        refs.append(evidence_map[group.binary_group_id])
    if group.pixel_group_id and group.pixel_group_id in evidence_map:
        refs.append(evidence_map[group.pixel_group_id])
    if not refs:
        refs.append(f"{group.unified_group_id}:{group.verification_status}")
    return " | ".join(refs)


def resolve_same_class_duplicates(
    unified_groups: List[UnifiedExactDuplicateGroup],
    samples_by_id: Dict[str, DatasetSampleRecord],
    res_config: ExactDuplicateResolutionConfig,
    verification_evidence_by_group: Dict[str, str],
) -> SameClassResolutionOutput:
    """Retain the lowest numeric ID representative and logically exclude redundant copies."""
    same_class_groups = sorted(
        (g for g in unified_groups if g.conflict_category == "Category_A_Same_Class"),
        key=lambda g: g.unified_group_id,
    )

    selections: List[RepresentativeSelectionResult] = []
    retained_decisions: Dict[str, SampleRetentionDecision] = {}
    excluded_decisions: Dict[str, SampleRetentionDecision] = {}
    exclusion_records: List[ExclusionDecision] = []

    for group in same_class_groups:
        member_samples = [samples_by_id[sid] for sid in group.sample_ids]
        distinct_classes = {s.original_class_name for s in member_samples}
        distinct_binary = {s.binary_label_id for s in member_samples}
        if len(distinct_classes) != 1 or len(distinct_binary) != 1 or not group.multiclass_consistent:
            raise ValueError(
                f"Category A group '{group.unified_group_id}' contains inconsistent labels "
                f"(classes={distinct_classes}, binary={distinct_binary}); cannot apply representative retention."
            )

        selection = select_deterministic_representative(
            group=group,
            samples_by_id=samples_by_id,
            selection_strategy=res_config.same_class_representative_strategy,
        )
        selections.append(selection)
        evidence_ref = _evidence_ref(group, verification_evidence_by_group)

        rep_sample = samples_by_id[selection.representative_sample_id]
        retained_decisions[rep_sample.sample_id] = SampleRetentionDecision(
            original_sample_id=rep_sample.sample_id,
            original_image_id=rep_sample.original_image_id,
            original_filepath=rep_sample.relative_image_path,
            original_class_name=rep_sample.original_class_name,
            original_multiclass_label_id=rep_sample.multiclass_label_id,
            original_binary_label_id=rep_sample.binary_label_id,
            file_sha256=rep_sample.file_sha256,
            pixel_sha256=rep_sample.pixel_sha256,
            duplicate_group_id=group.unified_group_id,
            representative_sample_id=selection.representative_sample_id,
            eligibility_decision="RETAIN",
            reason_code="RETAIN_EXACT_REPRESENTATIVE",
            policy_version=res_config.policy_version,
            evidence_reference=evidence_ref,
        )

        for ex_sid in selection.excluded_sample_ids:
            ex_sample = samples_by_id[ex_sid]
            excluded_decisions[ex_sample.sample_id] = SampleRetentionDecision(
                original_sample_id=ex_sample.sample_id,
                original_image_id=ex_sample.original_image_id,
                original_filepath=ex_sample.relative_image_path,
                original_class_name=ex_sample.original_class_name,
                original_multiclass_label_id=ex_sample.multiclass_label_id,
                original_binary_label_id=ex_sample.binary_label_id,
                file_sha256=ex_sample.file_sha256,
                pixel_sha256=ex_sample.pixel_sha256,
                duplicate_group_id=group.unified_group_id,
                representative_sample_id=selection.representative_sample_id,
                eligibility_decision="EXCLUDE",
                reason_code="EXCLUDE_REDUNDANT_EXACT_COPY",
                policy_version=res_config.policy_version,
                evidence_reference=evidence_ref,
            )
            exclusion_records.append(
                ExclusionDecision(
                    original_sample_id=ex_sample.sample_id,
                    original_image_id=ex_sample.original_image_id,
                    original_filepath=ex_sample.relative_image_path,
                    original_class_name=ex_sample.original_class_name,
                    original_multiclass_label_id=ex_sample.multiclass_label_id,
                    original_binary_label_id=ex_sample.binary_label_id,
                    duplicate_group_id=group.unified_group_id,
                    conflict_category=group.conflict_category,
                    representative_sample_id=selection.representative_sample_id,
                    exclusion_decision="EXCLUDE",
                    reason_code="EXCLUDE_REDUNDANT_EXACT_COPY",
                    policy_version=res_config.policy_version,
                    evidence_reference=evidence_ref,
                )
            )

    return SameClassResolutionOutput(
        selections=selections,
        retained_decisions=retained_decisions,
        excluded_decisions=excluded_decisions,
        exclusion_records=exclusion_records,
    )
