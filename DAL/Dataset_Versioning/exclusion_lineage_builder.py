"""Exclusion lineage builder tracing all 28 logically excluded Phase 4.5 samples."""

from typing import Any, Dict, List

from DAL.Dataset_Versioning.eligibility_resolver import ResolvedEligibilitySet


def build_exclusion_lineage(
    eligibility: ResolvedEligibilitySet,
    target_dataset_version: str,
) -> List[Dict[str, Any]]:
    """Build immutable audit table recording every excluded sample's provenance and reason."""
    lineage: List[Dict[str, Any]] = []
    for sid in eligibility.excluded_sample_ids:
        row = eligibility.exclusion_by_sid[sid]
        lineage.append({
            "original_sample_id": row["original_sample_id"].strip(),
            "original_image_id": row["original_image_id"].strip(),
            "original_filepath": row["original_filepath"].strip(),
            "original_class_name": row["original_class_name"].strip(),
            "original_multiclass_label_id": int(row["original_multiclass_label_id"]),
            "original_binary_label_id": int(row["original_binary_label_id"]),
            "exact_duplicate_group_id": row["duplicate_group_id"].strip(),
            "conflict_category": row["conflict_category"].strip(),
            "retained_representative_sample_id": row.get("representative_sample_id", "").strip(),
            "exclusion_decision": row["exclusion_decision"].strip(),
            "reason_code": row["reason_code"].strip(),
            "policy_version": row["policy_version"].strip(),
            "evidence_reference": row["evidence_reference"].strip(),
            "target_dataset_version": target_dataset_version,
            "target_version_status": "EXCLUDED_LOGICAL_ONLY",
        })
    return lineage
