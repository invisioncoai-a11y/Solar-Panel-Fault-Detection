"""Quarantine handler for Category B cross-class same-binary exact duplicate label conflicts."""

from dataclasses import dataclass
from typing import Dict, List

from Contracts.dataset_contracts import (
    DatasetSampleRecord,
    ExclusionDecision,
    ExactDuplicateResolutionConfig,
    SampleRetentionDecision,
    UnifiedExactDuplicateGroup,
)


@dataclass(frozen=True)
class CrossClassConflictOutput:
    """Outputs produced by quarantining all Category B multiclass conflict groups."""

    conflict_groups: List[UnifiedExactDuplicateGroup]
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


_SUPPORTED_POLICIES = frozenset({
    "exclude_all_to_ambiguity_manifest",
    "exclude_all_group_members_shared_benchmark",
})


def resolve_cross_class_conflicts(
    unified_groups: List[UnifiedExactDuplicateGroup],
    samples_by_id: Dict[str, DatasetSampleRecord],
    res_config: ExactDuplicateResolutionConfig,
    verification_evidence_by_group: Dict[str, str],
) -> CrossClassConflictOutput:
    """Quarantine all members of Category B groups without automatic relabeling."""
    if res_config.cross_class_quarantine_policy not in _SUPPORTED_POLICIES:
        raise ValueError(
            f"Unsupported cross_class_quarantine_policy '{res_config.cross_class_quarantine_policy}'."
        )

    conflict_groups = sorted(
        (g for g in unified_groups if g.conflict_category == "Category_B_Cross_Class_Same_Binary"),
        key=lambda g: g.unified_group_id,
    )

    excluded_decisions: Dict[str, SampleRetentionDecision] = {}
    exclusion_records: List[ExclusionDecision] = []

    for group in conflict_groups:
        member_samples = sorted(
            (samples_by_id[sid] for sid in group.sample_ids),
            key=lambda s: (int(s.original_image_id), s.sample_id),
        )
        distinct_classes = {s.original_class_name for s in member_samples}
        distinct_binary = {s.binary_label_id for s in member_samples}
        if len(distinct_classes) <= 1 or len(distinct_binary) != 1:
            raise ValueError(
                f"Category B group '{group.unified_group_id}' expected >1 multiclass label and 1 binary label, "
                f"got classes={distinct_classes}, binary={distinct_binary}."
            )

        evidence_ref = _evidence_ref(group, verification_evidence_by_group)
        for sample in member_samples:
            excluded_decisions[sample.sample_id] = SampleRetentionDecision(
                original_sample_id=sample.sample_id,
                original_image_id=sample.original_image_id,
                original_filepath=sample.relative_image_path,
                original_class_name=sample.original_class_name,
                original_multiclass_label_id=sample.multiclass_label_id,
                original_binary_label_id=sample.binary_label_id,
                file_sha256=sample.file_sha256,
                pixel_sha256=sample.pixel_sha256,
                duplicate_group_id=group.unified_group_id,
                representative_sample_id=None,
                eligibility_decision="EXCLUDE",
                reason_code="EXCLUDE_MULTICLASS_LABEL_CONFLICT",
                policy_version=res_config.policy_version,
                evidence_reference=evidence_ref,
            )
            exclusion_records.append(
                ExclusionDecision(
                    original_sample_id=sample.sample_id,
                    original_image_id=sample.original_image_id,
                    original_filepath=sample.relative_image_path,
                    original_class_name=sample.original_class_name,
                    original_multiclass_label_id=sample.multiclass_label_id,
                    original_binary_label_id=sample.binary_label_id,
                    duplicate_group_id=group.unified_group_id,
                    conflict_category=group.conflict_category,
                    representative_sample_id=None,
                    exclusion_decision="EXCLUDE",
                    reason_code="EXCLUDE_MULTICLASS_LABEL_CONFLICT",
                    policy_version=res_config.policy_version,
                    evidence_reference=evidence_ref,
                )
            )

    return CrossClassConflictOutput(
        conflict_groups=conflict_groups,
        excluded_decisions=excluded_decisions,
        exclusion_records=exclusion_records,
    )
