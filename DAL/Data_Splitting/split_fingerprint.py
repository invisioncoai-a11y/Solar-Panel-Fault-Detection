"""Deterministic timestamp-free SHA-256 calculators for splits and training CV folds."""

from typing import Any, Dict, List

from Utilities.hashing import compute_canonical_json_sha256


def compute_split_fingerprint(
    split_version: str,
    source_dataset_version: str,
    dataset_version_fingerprint: str,
    approved_grouping_policy_name: str,
    algorithm_name: str,
    random_seed: int,
    combined_split_rows: List[Dict[str, str]],
) -> str:
    """Compute canonical SHA-256 fingerprint over all partition assignments."""
    ordered = sorted(
        combined_split_rows,
        key=lambda r: (int(r["original_image_id"]), r["original_sample_id"]),
    )
    return compute_canonical_json_sha256({
        "split_version": split_version,
        "source_dataset_version": source_dataset_version,
        "dataset_version_fingerprint": dataset_version_fingerprint,
        "approved_grouping_policy_name": approved_grouping_policy_name,
        "algorithm_name": algorithm_name,
        "random_seed": random_seed,
        "assignments": [
            [
                r["original_sample_id"],
                r["partition"],
                r["similarity_group_id"],
                int(r["multiclass_label_id"]),
                int(r["binary_label_id"]),
            ]
            for r in ordered
        ],
    })


def compute_cv_fingerprint(
    split_version: str,
    cv_n_splits: int,
    cv_random_seed: int,
    fold_assignments_rows: List[Dict[str, Any]],
) -> str:
    """Compute canonical SHA-256 fingerprint over training-only cross-validation fold assignments."""
    ordered = sorted(
        fold_assignments_rows,
        key=lambda r: (int(r["original_image_id"]), str(r["original_sample_id"])),
    )
    return compute_canonical_json_sha256({
        "split_version": split_version,
        "cv_n_splits": cv_n_splits,
        "cv_random_seed": cv_random_seed,
        "fold_assignments": [
            [
                r["original_sample_id"],
                int(r["cv_fold_id"]),
                r["similarity_group_id"],
                int(r["multiclass_label_id"]),
            ]
            for r in ordered
        ],
    })
