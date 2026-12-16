"""Canonical timestamp-free SHA-256 version fingerprint calculator for Phase 4.7."""

from typing import Any, Dict, List

from Contracts.dataset_contracts import CleanSampleRecord
from Utilities.hashing import compute_canonical_json_sha256


def compute_dataset_version_fingerprint(
    target_dataset_version: str,
    source_dataset_version: str,
    approved_grouping_policy_name: str,
    manifest_fingerprint: str,
    exact_audit_fingerprint: str,
    cleaning_policy_fingerprint: str,
    near_audit_fingerprint: str,
    candidate_grouping_fingerprint: str,
    clean_records: List[CleanSampleRecord],
    exclusion_lineage: List[Dict[str, Any]],
    accepted_edge_rows: List[Dict[str, str]],
) -> str:
    """Compute a deterministic, machine-agnostic SHA-256 fingerprint for `clean_19972`."""
    payload = {
        "target_dataset_version": target_dataset_version,
        "source_dataset_version": source_dataset_version,
        "approved_grouping_policy_name": approved_grouping_policy_name,
        "source_fingerprints": {
            "manifest_fingerprint": manifest_fingerprint,
            "exact_audit_fingerprint": exact_audit_fingerprint,
            "cleaning_policy_fingerprint": cleaning_policy_fingerprint,
            "near_audit_fingerprint": near_audit_fingerprint,
            "candidate_grouping_fingerprint": candidate_grouping_fingerprint,
        },
        "retained_records": [
            [
                r.original_sample_id,
                r.original_image_id,
                r.original_filepath,
                r.original_class_name,
                r.multiclass_label_id,
                r.binary_label_id,
                r.file_sha256,
                r.pixel_sha256,
                r.similarity_group_id,
                r.retention_reason_code,
            ]
            for r in clean_records
        ],
        "excluded_records": [
            [e["original_sample_id"], e["reason_code"], e["exact_duplicate_group_id"]]
            for e in exclusion_lineage
        ],
        "accepted_similarity_edges": [
            [
                ed["edge_id"],
                ed["canonical_pair_id"],
                ed["sample_id_a"],
                ed["sample_id_b"],
            ]
            for ed in accepted_edge_rows
        ],
    }
    return compute_canonical_json_sha256(payload)
