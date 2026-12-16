"""Run-level preprocessing integrity checks for Phase 5.1 P0 baseline."""

from typing import Dict, List, Tuple


def validate_preprocessing_run_integrity(
    train_count: int,
    val_count: int,
    test_accessed_count: int,
    expected_train_count: int,
    expected_val_count: int,
    invalid_samples_count: int,
    max_observed_abs_diff: float,
    min_equality_ratio: float,
    fit_scope_verified: bool,
    test_lock_verified: bool,
) -> Tuple[bool, List[str], Dict[str, bool]]:
    """Verify aggregate run invariants before declaring Phase 5.1 baseline completed."""
    checks = {
        "train_count_matches_manifest": train_count == expected_train_count,
        "validation_count_matches_manifest": val_count == expected_val_count,
        "zero_test_images_accessed": test_accessed_count == 0,
        "zero_invalid_samples": invalid_samples_count == 0,
        "exact_pixel_preservation_across_all_samples": (
            max_observed_abs_diff == 0.0 and min_equality_ratio == 1.0
        ),
        "fit_scope_safeguards_verified": fit_scope_verified,
        "test_set_lock_verified": test_lock_verified,
    }
    violations = [f"Integrity gate failed: {k}" for k, ok in checks.items() if not ok]
    return len(violations) == 0, violations, checks
