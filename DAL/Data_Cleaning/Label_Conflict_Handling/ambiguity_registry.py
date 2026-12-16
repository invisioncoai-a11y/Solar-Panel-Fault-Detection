"""Ambiguous annotation registry builder preserving provenance of quarantined label conflicts."""

from typing import Dict, List

from Contracts.dataset_contracts import (
    AmbiguousAnnotationRecord,
    DatasetSampleRecord,
    UnifiedExactDuplicateGroup,
)

UNRESOLVED_STATUS = "UNRESOLVED_ORIGINAL_LABEL_CONFLICT"
PROVENANCE_NOTE = "RaptorMaps/InfraredSolarModules/module_metadata.json (preserved immutable original)"


def _evidence_ref(group: UnifiedExactDuplicateGroup, evidence_map: Dict[str, str]) -> str:
    refs: List[str] = []
    if group.binary_group_id and group.binary_group_id in evidence_map:
        refs.append(evidence_map[group.binary_group_id])
    if group.pixel_group_id and group.pixel_group_id in evidence_map:
        refs.append(evidence_map[group.pixel_group_id])
    if not refs:
        refs.append(f"{group.unified_group_id}:{group.verification_status}")
    return " | ".join(refs)


def build_ambiguous_annotations_registry(
    cross_class_groups: List[UnifiedExactDuplicateGroup],
    cross_binary_groups: List[UnifiedExactDuplicateGroup],
    samples_by_id: Dict[str, DatasetSampleRecord],
    verification_evidence_by_group: Dict[str, str],
) -> List[AmbiguousAnnotationRecord]:
    """Create immutable quarantine records for all Category B and Category C conflicting samples."""
    all_conflict_groups = sorted(
        list(cross_class_groups) + list(cross_binary_groups),
        key=lambda g: g.unified_group_id,
    )

    records: List[AmbiguousAnnotationRecord] = []
    for group in all_conflict_groups:
        members = sorted(
            (samples_by_id[sid] for sid in group.sample_ids),
            key=lambda s: (int(s.original_image_id), s.sample_id),
        )
        is_binary_conflict = group.conflict_category == "Category_C_Cross_Class_Cross_Binary"
        conflict_type = (
            "binary_and_multiclass_label_conflict"
            if is_binary_conflict
            else "multiclass_label_conflict"
        )
        affected_tasks = (
            "multiclass_classification;binary_anomaly_detection"
            if is_binary_conflict
            else "multiclass_classification"
        )
        exclusion_reason = (
            "EXCLUDE_BINARY_LABEL_CONFLICT"
            if is_binary_conflict
            else "EXCLUDE_MULTICLASS_LABEL_CONFLICT"
        )
        evidence_ref = _evidence_ref(group, verification_evidence_by_group)

        for sample in members:
            peers = [m for m in members if m.sample_id != sample.sample_id]
            records.append(
                AmbiguousAnnotationRecord(
                    original_sample_id=sample.sample_id,
                    original_image_id=sample.original_image_id,
                    original_filepath=sample.relative_image_path,
                    original_class_name=sample.original_class_name,
                    original_multiclass_label_id=sample.multiclass_label_id,
                    original_binary_label_id=sample.binary_label_id,
                    file_sha256=sample.file_sha256,
                    pixel_sha256=sample.pixel_sha256,
                    duplicate_group_id=group.unified_group_id,
                    conflict_type=conflict_type,
                    peer_image_ids=[p.original_image_id for p in peers],
                    peer_class_labels=[p.original_class_name for p in peers],
                    affected_tasks=affected_tasks,
                    verification_evidence=evidence_ref,
                    exclusion_reason=exclusion_reason,
                    annotation_provenance=PROVENANCE_NOTE,
                    semantic_resolution_status=UNRESOLVED_STATUS,
                )
            )

    records.sort(key=lambda r: (r.duplicate_group_id, int(r.original_image_id), r.original_sample_id))
    return records
