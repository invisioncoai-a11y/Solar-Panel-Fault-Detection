"""Deterministic builder producing a retention/exclusion decision for every original sample."""

from typing import Dict, List, Tuple

from Contracts.dataset_contracts import (
    DatasetSampleRecord,
    ExactDuplicateResolutionConfig,
    SampleRetentionDecision,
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


def build_complete_retention_decisions(
    samples: List[DatasetSampleRecord],
    same_class_out: SameClassResolutionOutput,
    cross_class_out: CrossClassConflictOutput,
    cross_binary_out: CrossBinaryConflictOutput,
    res_config: ExactDuplicateResolutionConfig,
    manifest_fingerprint: str,
) -> Tuple[List[SampleRetentionDecision], List[SampleRetentionDecision], List[SampleRetentionDecision]]:
    """Build mutually exclusive, complete retention and exclusion manifests over all original samples."""
    special_decisions: Dict[str, SampleRetentionDecision] = {}

    for bucket_name, mapping in (
        ("same_class_retained", same_class_out.retained_decisions),
        ("same_class_excluded", same_class_out.excluded_decisions),
        ("cross_class_excluded", cross_class_out.excluded_decisions),
        ("cross_binary_excluded", cross_binary_out.excluded_decisions),
    ):
        for sid, decision in mapping.items():
            if sid in special_decisions:
                raise RuntimeError(
                    f"Sample '{sid}' received overlapping duplicate-resolution decisions "
                    f"({special_decisions[sid].reason_code} and {bucket_name}:{decision.reason_code})."
                )
            special_decisions[sid] = decision

    ordered_samples = sorted(samples, key=lambda s: (int(s.original_image_id), s.sample_id))
    all_decisions: List[SampleRetentionDecision] = []
    retained_decisions: List[SampleRetentionDecision] = []
    excluded_decisions: List[SampleRetentionDecision] = []

    unaffected_evidence = f"manifest:{manifest_fingerprint[:16]}:not_in_exact_duplicate_group"

    for sample in ordered_samples:
        decision = special_decisions.get(sample.sample_id)
        if decision is None:
            decision = SampleRetentionDecision(
                original_sample_id=sample.sample_id,
                original_image_id=sample.original_image_id,
                original_filepath=sample.relative_image_path,
                original_class_name=sample.original_class_name,
                original_multiclass_label_id=sample.multiclass_label_id,
                original_binary_label_id=sample.binary_label_id,
                file_sha256=sample.file_sha256,
                pixel_sha256=sample.pixel_sha256,
                duplicate_group_id=None,
                representative_sample_id=None,
                eligibility_decision="RETAIN",
                reason_code="RETAIN_UNAFFECTED",
                policy_version=res_config.policy_version,
                evidence_reference=unaffected_evidence,
            )

        all_decisions.append(decision)
        if decision.eligibility_decision == "RETAIN":
            retained_decisions.append(decision)
        elif decision.eligibility_decision == "EXCLUDE":
            excluded_decisions.append(decision)
        else:
            raise RuntimeError(f"Unsupported eligibility_decision '{decision.eligibility_decision}'.")

    return all_decisions, retained_decisions, excluded_decisions
