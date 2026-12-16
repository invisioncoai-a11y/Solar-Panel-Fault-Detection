"""Immutable held-out test-set protection lock and runtime access guard."""

import json
from pathlib import Path
from typing import Iterable, List, Optional

from Contracts.dataset_contracts import TestSetLock
from Utilities.hashing import compute_canonical_json_sha256
from Utilities.phase_guard import assert_phase_approved

FORBIDDEN_TEST_OPERATIONS = [
    "preprocessing_parameter_fitting",
    "feature_scaler_fitting",
    "pca_fitting",
    "lda_fitting",
    "feature_selection",
    "hyperparameter_optimization",
    "model_selection",
    "early_stopping",
    "checkpoint_selection",
    "threshold_tuning",
    "class_weight_calculation",
    "oversampling_or_smote",
    "undersampling",
    "data_augmentation",
    "model_training",
]


def create_test_set_lock(
    split_version: str,
    split_fingerprint: str,
    dataset_version_fingerprint: str,
    test_rows: List[dict],
) -> TestSetLock:
    """Create immutable lock artifact specifying prohibited uses of test partition samples."""
    test_sids = sorted(r["original_sample_id"].strip() for r in test_rows)
    test_ids_hash = compute_canonical_json_sha256({"test_sample_ids": test_sids})
    return TestSetLock(
        split_version=split_version,
        split_fingerprint=split_fingerprint,
        dataset_version_fingerprint=dataset_version_fingerprint,
        test_sample_count=len(test_sids),
        test_sample_ids_sha256=test_ids_hash,
        locked=True,
        forbidden_operations=list(FORBIDDEN_TEST_OPERATIONS),
        authorized_evaluation_phase="10",
        eda_limitation_note=(
            "Pre-split Exploratory Data Analysis (Phases 1 and 4.3) inspected aggregate statistics over "
            "all 20,000 raw images prior to partitioning; no supervised model, preprocessing fit, or HPO "
            "ever accessed test samples."
        ),
    )


def assert_test_set_protected(
    operation_name: str,
    candidate_sample_ids: Optional[Iterable[str]] = None,
    test_sample_ids: Optional[Iterable[str]] = None,
    split_dir: Optional[Path] = None,
) -> None:
    """Reject any fitting/tuning/augmentation operation that touches held-out test samples or bypasses lock."""
    op = operation_name.strip()
    if op in FORBIDDEN_TEST_OPERATIONS:
        if split_dir is not None:
            lock_p = Path(split_dir) / "test_set_lock.json"
            if lock_p.is_file():
                lock_obj = json.loads(lock_p.read_text(encoding="utf-8"))
                if bool(lock_obj.get("locked", False)) and candidate_sample_ids is None:
                    raise PermissionError(
                        f"Test set protection violation: operation '{op}' cannot target held-out test set "
                        f"({lock_obj.get('split_version')})."
                    )

        if candidate_sample_ids is not None and test_sample_ids is not None:
            overlap = set(candidate_sample_ids) & set(test_sample_ids)
            if overlap:
                raise PermissionError(
                    f"Test set protection violation during '{op}': {len(overlap)} test sample(s) "
                    f"(e.g. {sorted(overlap)[:5]}) are prohibited from non-evaluation workflows."
                )

    if op == "final_test_evaluation":
        assert_phase_approved("10")
