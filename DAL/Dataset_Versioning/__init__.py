"""Phase 4.7 Immutable Dataset Versioning & Logical Materialization package."""

from DAL.Dataset_Versioning.clean_manifest_builder import build_clean_manifest
from DAL.Dataset_Versioning.dataset_version_registry import register_dataset_version
from DAL.Dataset_Versioning.dataset_version_repository import (
    persist_dataset_version_artifacts,
)
from DAL.Dataset_Versioning.dataset_version_validator import validate_dataset_version
from DAL.Dataset_Versioning.eligibility_resolver import resolve_eligibility
from DAL.Dataset_Versioning.exclusion_lineage_builder import build_exclusion_lineage
from DAL.Dataset_Versioning.similarity_group_integrator import integrate_similarity_groups
from DAL.Dataset_Versioning.source_artifact_validator import (
    validate_and_load_versioning_sources,
)
from DAL.Dataset_Versioning.version_fingerprint import compute_dataset_version_fingerprint
from DAL.Dataset_Versioning.versioning_service import (
    DatasetVersioningService,
    format_versioning_summary_console,
)

__all__ = [
    "DatasetVersioningService",
    "build_clean_manifest",
    "build_exclusion_lineage",
    "compute_dataset_version_fingerprint",
    "format_versioning_summary_console",
    "integrate_similarity_groups",
    "persist_dataset_version_artifacts",
    "register_dataset_version",
    "resolve_eligibility",
    "validate_and_load_versioning_sources",
    "validate_dataset_version",
]
