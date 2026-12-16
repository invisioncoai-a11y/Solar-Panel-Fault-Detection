"""Phase 4.5 deterministic exact duplicate resolution and label conflict quarantine package."""

from DAL.Data_Cleaning.Label_Conflict_Handling.ambiguity_registry import (
    build_ambiguous_annotations_registry,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.class_distribution_reconciler import (
    reconcile_class_distributions,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.cleaning_policy_validator import (
    validate_cleaning_policy,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.cross_binary_conflict_handler import (
    resolve_cross_binary_conflicts,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.cross_class_conflict_handler import (
    resolve_cross_class_conflicts,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.duplicate_audit_validator import (
    LoadedExactAuditBundle,
    validate_and_load_exact_audit,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.exclusion_manifest_builder import (
    build_exclusions_summary_markdown,
    collect_exclusion_decisions,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.representative_selector import (
    select_deterministic_representative,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.resolution_reporter import (
    persist_exact_resolution_artifacts,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.resolution_service import (
    ExactDuplicateResolutionService,
    format_resolution_summary_console,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.retention_decision_builder import (
    build_complete_retention_decisions,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.same_class_duplicate_resolver import (
    resolve_same_class_duplicates,
)

__all__ = [
    "ExactDuplicateResolutionService",
    "LoadedExactAuditBundle",
    "build_ambiguous_annotations_registry",
    "build_complete_retention_decisions",
    "build_exclusions_summary_markdown",
    "collect_exclusion_decisions",
    "format_resolution_summary_console",
    "persist_exact_resolution_artifacts",
    "reconcile_class_distributions",
    "resolve_cross_binary_conflicts",
    "resolve_cross_class_conflicts",
    "resolve_same_class_duplicates",
    "select_deterministic_representative",
    "validate_and_load_exact_audit",
    "validate_cleaning_policy",
]
