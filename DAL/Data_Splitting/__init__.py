"""Phase 4.8 Leakage-Aware Stratified Group Dataset Splitting & Training CV package."""

from DAL.Data_Splitting.class_target_calculator import compute_target_allocations
from DAL.Data_Splitting.cross_validation_splitter import build_training_only_cv_folds
from DAL.Data_Splitting.dataset_split_config import resolve_expected_version_fingerprint
from DAL.Data_Splitting.group_assignment_loader import load_clean_version_for_splitting
from DAL.Data_Splitting.split_assignment_builder import build_sample_split_manifests
from DAL.Data_Splitting.split_distribution_analyzer import analyze_split_distributions
from DAL.Data_Splitting.split_fingerprint import (
    compute_cv_fingerprint,
    compute_split_fingerprint,
)
from DAL.Data_Splitting.split_leakage_validator import (
    validate_split_leakage_and_diagnostics,
)
from DAL.Data_Splitting.split_repository import persist_split_artifacts
from DAL.Data_Splitting.splitting_service import (
    DatasetSplittingService,
    format_splitting_summary_console,
)
from DAL.Data_Splitting.stratified_group_splitter import assign_groups_stratified
from DAL.Data_Splitting.test_set_guard import (
    FORBIDDEN_TEST_OPERATIONS,
    assert_test_set_protected,
    create_test_set_lock,
)

__all__ = [
    "DatasetSplittingService",
    "FORBIDDEN_TEST_OPERATIONS",
    "analyze_split_distributions",
    "assert_test_set_protected",
    "assign_groups_stratified",
    "build_sample_split_manifests",
    "build_training_only_cv_folds",
    "compute_cv_fingerprint",
    "compute_split_fingerprint",
    "compute_target_allocations",
    "create_test_set_lock",
    "format_splitting_summary_console",
    "load_clean_version_for_splitting",
    "persist_split_artifacts",
    "resolve_expected_version_fingerprint",
    "validate_split_leakage_and_diagnostics",
]
