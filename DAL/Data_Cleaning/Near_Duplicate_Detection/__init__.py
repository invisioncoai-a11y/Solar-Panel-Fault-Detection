"""Phase 4.6 Near-Duplicate Detection, Multi-Signal Verification & Leakage-Aware Grouping."""

from DAL.Data_Cleaning.Near_Duplicate_Detection.candidate_pair_discovery import (
    discover_candidate_pairs,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.connected_component_grouper import (
    build_connected_component_groups,
    detect_excluded_sample_bridges,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.group_consistency_validator import (
    validate_group_consistency,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.native_image_cache import (
    build_native_image_cache,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.near_duplicate_reporter import (
    persist_near_duplicate_artifacts,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.near_duplicate_service import (
    NearDuplicateAuditService,
    format_near_duplicate_summary_console,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.perceptual_hash_metrics import (
    compute_ahash_bits,
    compute_dhash_bits,
    compute_phash_bits,
    compute_single_pair_hash_metrics,
    hamming_distance,
    precompute_perceptual_hash_table,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.pixel_distance_metrics import (
    compute_batch_pixel_distances,
    compute_pixel_distance_metrics,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.resolution_manifest_validator import (
    validate_and_load_resolution_state,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.similarity_config_validator import (
    validate_similarity_runtime_config,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.similarity_conflict_analyzer import (
    analyze_similarity_conflicts,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.similarity_graph_builder import (
    build_similarity_graph_edges,
    policy_accepts_verification,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.similarity_pair_verifier import (
    classify_similarity_tier,
    verify_candidate_pairs,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.structural_similarity_metrics import (
    compute_batch_structural_metrics,
    compute_structural_metrics,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.threshold_sensitivity_analyzer import (
    run_threshold_sensitivity_and_policy_comparison,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.transformation_similarity_analyzer import (
    run_transformation_similarity_audit,
)

__all__ = [
    "NearDuplicateAuditService",
    "analyze_similarity_conflicts",
    "build_connected_component_groups",
    "build_native_image_cache",
    "build_similarity_graph_edges",
    "classify_similarity_tier",
    "compute_ahash_bits",
    "compute_batch_pixel_distances",
    "compute_batch_structural_metrics",
    "compute_dhash_bits",
    "compute_phash_bits",
    "compute_pixel_distance_metrics",
    "compute_single_pair_hash_metrics",
    "compute_structural_metrics",
    "detect_excluded_sample_bridges",
    "discover_candidate_pairs",
    "format_near_duplicate_summary_console",
    "hamming_distance",
    "persist_near_duplicate_artifacts",
    "policy_accepts_verification",
    "precompute_perceptual_hash_table",
    "run_threshold_sensitivity_and_policy_comparison",
    "run_transformation_similarity_audit",
    "validate_and_load_resolution_state",
    "validate_group_consistency",
    "validate_similarity_runtime_config",
    "verify_candidate_pairs",
]
