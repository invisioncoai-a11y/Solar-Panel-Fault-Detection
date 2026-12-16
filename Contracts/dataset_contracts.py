"""Dataset, duplicate group, and split manifest contracts (Contracts 1-6)."""

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    numeric_id: int
    rel_path: str
    class_name: str
    class_idx_12: int
    binary_label: int
    sha256: str
    width: int = 24
    height: int = 40
    mean_intensity: float = 0.0
    std_intensity: float = 0.0


@dataclass(frozen=True)
class DatasetManifest:
    dataset_name: str
    zip_sha256: str
    total_images: int
    records: List[ImageRecord] = field(default_factory=list)
    class_names: List[str] = field(default_factory=list)
    created_utc: str = ""


@dataclass(frozen=True)
class DuplicateGroup:
    group_id: str
    group_type: Literal["exact_within", "exact_cross_conflict", "near_dup_cluster", "singleton"]
    member_ids: List[str] = field(default_factory=list)
    canonical_keep_id: Optional[str] = None
    excluded_ids: List[str] = field(default_factory=list)
    max_internal_rmse: Optional[float] = None


@dataclass(frozen=True)
class SplitAssignment:
    image_id: str
    split_role: Literal["train", "val", "test", "excluded"]
    group_id: str
    cv_fold_id: Optional[int]
    class_idx_12: int
    binary_label: int


@dataclass(frozen=True)
class SplitManifest:
    split_name: str
    dataset_version: str
    seed: int
    near_dup_rmse_threshold: float
    split_fingerprint: str
    assignments: List[SplitAssignment] = field(default_factory=list)
    class_counts_by_split: Dict[str, Dict[str, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class SplitIntegrityReport:
    split_fingerprint: str
    zero_id_overlap: bool
    zero_group_overlap: bool
    zero_sha256_overlap: bool
    all_cross_conflicts_excluded: bool
    max_class_proportion_deviation: float
    passed: bool
    violations: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class DatasetAcquisitionConfig:
    """Validated Phase 4.1 configuration contract for local dataset acquisition."""

    project_root: str
    dataset_name: str
    dataset_source: str
    repository_url: str
    dataset_root_path: str
    archive_path: str
    extracted_dataset_path: str
    image_directory_path: str
    annotation_file_path: str
    expected_archive_sha256: str
    expected_width: int
    expected_height: int
    expected_channels: int
    color_mode: str
    expected_image_format: str
    bit_depth: int
    expected_dtype: str
    expected_image_count: int
    expected_annotation_count: int
    expected_normal_count: int
    expected_anomaly_count: int
    expected_num_classes: int
    class_taxonomy: List[str]
    modality: str
    acquisition_provenance: str
    acquisition_status: str
    read_only_original_policy: bool


@dataclass(frozen=True)
class DatasetAcquisitionResult:
    """Structured Phase 4.1 output contract for dataset acquisition verification."""

    dataset_name: str
    dataset_source: str
    repository_url: str
    archive_path: str
    archive_size: int
    archive_sha256: str
    expected_sha256: str
    checksum_verification_status: str
    extracted_dataset_path: str
    image_directory_path: str
    annotation_file_path: str
    dataset_availability_status: str
    read_only_status: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class DatasetLoadingConfig:
    """Validated Phase 4.2 configuration contract for metadata & image manifest loading."""

    project_root: str
    dataset_version: str
    manifest_output_dir: str
    label_mapping_version: str
    manifest_schema_version: str
    verify_archive_members: bool
    allow_incompatible_overwrite: bool
    expected_class_counts: Dict[str, int]
    known_limitations: List[str]
    config_fingerprint: str


@dataclass(frozen=True)
class DatasetSampleRecord:
    """Canonical immutable sample contract for every original dataset item."""

    sample_id: str
    original_image_id: str
    relative_image_path: str
    original_class_name: str
    multiclass_label_id: int
    binary_label_id: int
    width: int
    height: int
    channels: int
    color_mode: str
    image_format: str
    dtype: str
    bit_depth: int
    min_pixel_value: int
    max_pixel_value: int
    file_size_bytes: int
    file_sha256: str
    pixel_sha256: str
    image_valid: bool
    annotation_valid: bool
    validation_errors: List[str] = field(default_factory=list)
    validation_warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ImmutableDatasetManifest:
    """Immutable original dataset manifest contract (original_20000)."""

    dataset_name: str
    dataset_version: str
    repository_url: str
    archive_sha256: str
    annotation_file_sha256: str
    total_records: int
    valid_records: int
    invalid_records: int
    original_class_distribution: Dict[str, int]
    binary_class_distribution: Dict[str, int]
    label_mapping_version: str
    manifest_schema_version: str
    config_fingerprint: str
    manifest_fingerprint: str
    acquisition_provenance: str
    known_limitations: List[str]
    samples: List[DatasetSampleRecord] = field(default_factory=list)


@dataclass(frozen=True)
class DatasetLoadingResult:
    """Structured Phase 4.2 execution output contract returned by DALCore."""

    dataset_name: str
    dataset_version: str
    total_annotations: int
    valid_annotations: int
    total_images_discovered: int
    decoded_images: int
    valid_images: int
    mapped_records: int
    native_grayscale_count: int
    resolution_distribution: Dict[str, int]
    original_class_distribution: Dict[str, int]
    binary_class_distribution: Dict[str, int]
    archive_integrity_status: str
    annotation_integrity_status: str
    manifest_output_dir: str
    generated_artifacts: List[str]
    manifest_fingerprint: str
    config_fingerprint: str
    runtime_seconds: float
    peak_memory_mb: float
    status: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class DatasetInspectionConfig:
    """Validated Phase 4.3 configuration contract for dataset inspection & EDA."""

    project_root: str
    enabled: bool
    expected_dataset_version: str
    expected_archive_sha256: str
    expected_annotation_sha256: str
    expected_manifest_fingerprint: str
    manifest_dir: str
    inspection_output_dir: str
    strict_integrity_verification: bool
    random_seed: int
    generate_eda_visualizations: bool
    compute_spatial_statistics: bool
    compute_ordering_analysis: bool
    quality_thresholds: Dict[str, float]
    percentiles: List[int]
    histogram_bins: int
    progress_log_interval: int
    visualization_settings: Dict[str, object]
    config_fingerprint: str


@dataclass(frozen=True)
class ManifestValidationResult:
    """Integrity verification report for an existing persisted manifest bundle."""

    manifest_dir: str
    manifest_exists: bool
    dataset_version: str
    manifest_schema_version: str
    label_mapping_version: str
    sample_count: int
    unique_sample_ids: bool
    unique_image_ids: bool
    unique_filepaths: bool
    class_mapping_consistent: bool
    binary_mapping_consistent: bool
    archive_sha256_matched: bool
    annotation_sha256_matched: bool
    computed_manifest_fingerprint: str
    recorded_manifest_fingerprint: str
    fingerprint_matched: bool
    csv_json_consistent: bool
    all_referenced_images_exist: bool
    valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ImageQualityRecord:
    """Diagnostic image quality indicators for one native image sample."""

    sample_id: str
    original_image_id: str
    original_class_name: str
    readable: bool
    corrupted: bool
    empty_file: bool
    is_constant: bool
    is_completely_black: bool
    is_completely_white: bool
    low_contrast: bool
    high_contrast: bool
    underexposed_candidate: bool
    overexposed_candidate: bool
    low_dynamic_range: bool
    low_clipping_ratio: float
    high_clipping_ratio: float
    high_clipping_candidate: bool
    jpeg_blockiness_ratio: float
    jpeg_artifact_candidate: bool
    quality_flags: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ImageStatisticsRecord:
    """Descriptive statistical summary for one native (40, 24) uint8 grayscale image."""

    sample_id: str
    original_image_id: str
    original_class_name: str
    binary_label_id: int
    min_intensity: float
    max_intensity: float
    mean_intensity: float
    median_intensity: float
    std_intensity: float
    var_intensity: float
    dynamic_range: float
    iqr: float
    percentiles: Dict[str, float]
    mad: float
    skewness: float
    kurtosis: float
    entropy_bits: float
    michelson_contrast: float
    rms_contrast: float
    zero_proportion: float
    max255_proportion: float


@dataclass(frozen=True)
class ClassDistributionRecord:
    """Distribution metrics for one original fault/nominal category."""

    class_id: int
    original_class_name: str
    binary_label: str
    count: int
    expected_count: int
    delta: int
    percentage_of_total: float
    percentage_of_anomalies: Optional[float]


@dataclass(frozen=True)
class DatasetQualityIssue:
    """Structured issue registry entry distinguishing errors, warnings, and limitations."""

    issue_id: str
    dataset_version: str
    sample_id: Optional[str]
    original_class_name: Optional[str]
    issue_category: str
    severity: str
    description: str
    observed_value: str
    expected_value: str
    detection_method: str
    confirmation_status: str
    recommended_future_action: str


@dataclass(frozen=True)
class DatasetInspectionResult:
    """Master structured Phase 4.3 inspection & EDA report returned by DALCore."""

    dataset_name: str
    dataset_version: str
    inspected_samples: int
    valid_images: int
    valid_annotations: int
    confirmed_structural_errors: int
    image_quality_warning_count: int
    statistical_warning_count: int
    total_quality_issues: int
    dataset_level_statistics: Dict[str, object]
    class_distribution: List[ClassDistributionRecord]
    imbalance_analysis: Dict[str, object]
    ordering_analysis: Dict[str, object]
    spatial_summary: Dict[str, object]
    generated_visualizations: List[str]
    generated_artifacts: List[str]
    inspection_output_dir: str
    inspection_fingerprint: str
    config_fingerprint: str
    runtime_seconds: float
    peak_memory_mb: float
    memory_measurement_method: str
    status: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExactDuplicateDetectionConfig:
    """Validated Phase 4.4 configuration contract (strict audit-only guardrails)."""

    project_root: str
    enabled: bool
    expected_dataset_version: str
    input_manifest_dir: str
    output_report_dir: str
    enable_binary_hash_grouping: bool
    enable_pixel_hash_grouping: bool
    verify_exact_bytes: bool
    verify_exact_pixels: bool
    group_id_strategy: str
    representative_preview_strategy: str
    enable_conflict_analysis: bool
    generate_visualizations: bool
    strict_integrity_verification: bool
    audit_only: bool
    visualization_settings: Dict[str, object]
    config_fingerprint: str


@dataclass(frozen=True)
class BinaryDuplicateGroup:
    """Exact binary file duplicate group keyed by file_sha256."""

    group_id: str
    file_sha256: str
    member_count: int
    sample_ids: List[str]
    original_image_ids: List[str]
    relative_image_paths: List[str]
    original_class_labels: List[str]
    multiclass_label_ids: List[int]
    binary_label_ids: List[int]
    file_sizes: List[int]
    distinct_multiclass_label_count: int
    distinct_binary_label_count: int
    duplicate_classification: str
    verification_status: str


@dataclass(frozen=True)
class PixelDuplicateGroup:
    """Exact decoded pixel duplicate group keyed by canonical shape, dtype, and pixel_sha256."""

    group_id: str
    pixel_sha256: str
    member_count: int
    sample_ids: List[str]
    original_class_labels: List[str]
    file_sha256_values: List[str]
    width: int
    height: int
    channels: int
    dtype: str
    binary_hashes_match: bool
    verification_status: str


@dataclass(frozen=True)
class ExactMatchVerificationResult:
    """Byte-by-byte and NumPy array-equality confirmation record for one candidate group."""

    candidate_group_id: str
    candidate_type: str
    member_count: int
    file_size_equal: Optional[bool]
    byte_equal: Optional[bool]
    shape_equal: Optional[bool]
    dtype_equal: Optional[bool]
    pixel_array_equal: Optional[bool]
    passed: bool
    failure_reason: str = ""


@dataclass(frozen=True)
class UnifiedExactDuplicateGroup:
    """Deduplicated unified exact duplicate cluster merging binary & pixel equivalence."""

    unified_group_id: str
    relationship_type: str
    member_count: int
    pair_count: int
    excess_copy_count: int
    sample_ids: List[str]
    original_image_ids: List[str]
    relative_image_paths: List[str]
    original_class_labels: List[str]
    multiclass_label_ids: List[int]
    binary_label_ids: List[int]
    binary_group_id: Optional[str]
    pixel_group_id: Optional[str]
    file_sha256_values: List[str]
    pixel_sha256_values: List[str]
    distinct_multiclass_label_count: int
    distinct_binary_label_count: int
    multiclass_consistent: bool
    binary_consistent: bool
    conflict_category: str
    affected_tasks: str
    evaluation_risk: str
    verification_status: str


@dataclass(frozen=True)
class DuplicateLabelConflict:
    """Audit record for Category B (cross-class same-binary) and Category C (cross-binary) conflicts."""

    unified_group_id: str
    conflict_category: str
    member_count: int
    pair_count: int
    original_image_ids: List[str]
    sample_ids: List[str]
    original_class_labels: List[str]
    multiclass_label_ids: List[int]
    binary_label_ids: List[int]
    affected_tasks: str
    description: str


@dataclass(frozen=True)
class DuplicateDistributionSummary:
    """Aggregate exact-duplicate counts, sizes, and affected class distributions."""

    total_samples: int
    unique_file_hashes: int
    unique_pixel_hashes: int
    binary_duplicate_group_count: int
    pixel_duplicate_group_count: int
    unified_exact_duplicate_group_count: int
    images_involved_in_duplicates: int
    exact_duplicate_pairs_count: int
    excess_duplicate_copies_count: int
    hypothetical_unique_after_dedup: int
    same_class_group_count: int
    cross_class_same_binary_group_count: int
    cross_class_cross_binary_group_count: int
    cross_class_total_group_count: int
    affected_classes_count: int
    group_size_distribution: Dict[str, int]
    largest_group_size: int
    normal_duplicate_records: int
    anomaly_duplicate_records: int
    per_class_distribution: List[Dict[str, object]]
    conflict_matrix: List[Dict[str, object]]


@dataclass(frozen=True)
class DuplicatePolicyPreview:
    """Non-executable policy preview entry for a member of an exact duplicate group."""

    unified_group_id: str
    sample_id: str
    original_image_id: str
    original_class_name: str
    binary_label_id: int
    conflict_category: str
    shared_multiclass_action: str
    shared_reason: str
    binary_alternative_action: str
    binary_alternative_reason: str


@dataclass(frozen=True)
class ExactDuplicateAuditResult:
    """Master structured Phase 4.4 audit output returned by DALCore."""

    dataset_name: str
    dataset_version: str
    total_samples: int
    unique_file_hashes: int
    unique_pixel_hashes: int
    binary_duplicate_groups: int
    pixel_duplicate_groups: int
    unified_duplicate_groups: int
    images_involved: int
    exact_duplicate_pairs: int
    excess_copies: int
    same_class_groups: int
    cross_class_groups: int
    cross_binary_groups: int
    verification_failures: int
    hypothetical_cleaned_count_shared: int
    hypothetical_cleaned_count_binary_alt: int
    distribution_summary: DuplicateDistributionSummary
    generated_visualizations: List[str]
    generated_artifacts: List[str]
    output_dir: str
    audit_fingerprint: str
    config_fingerprint: str
    runtime_seconds: float
    peak_memory_mb: float
    memory_measurement_method: str
    status: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExactDuplicateResolutionConfig:
    """Validated Phase 4.5 configuration contract enforcing non-destructive manifest decisions."""

    project_root: str
    enabled: bool
    expected_dataset_version: str
    expected_manifest_fingerprint: str
    expected_duplicate_audit_fingerprint: str
    input_manifest_dir: str
    input_duplicate_audit_dir: str
    output_decision_dir: str
    policy_version: str
    same_class_representative_strategy: str
    cross_class_quarantine_policy: str
    cross_binary_quarantine_policy: str
    shared_benchmark_policy: bool
    original_data_immutable: bool
    generate_visualizations: bool
    strict_integrity_verification: bool
    visualization_settings: Dict[str, object]
    config_fingerprint: str


@dataclass(frozen=True)
class RepresentativeSelectionResult:
    """Deterministic selection outcome for a verified Category A same-class group."""

    unified_group_id: str
    original_class_name: str
    binary_label_id: int
    member_count: int
    representative_sample_id: str
    representative_image_id: str
    representative_filepath: str
    excluded_sample_ids: List[str]
    excluded_image_ids: List[str]
    selection_strategy: str
    selection_rationale: str


@dataclass(frozen=True)
class SampleRetentionDecision:
    """Authoritative Phase 4.5 decision record (exactly one per original sample)."""

    original_sample_id: str
    original_image_id: str
    original_filepath: str
    original_class_name: str
    original_multiclass_label_id: int
    original_binary_label_id: int
    file_sha256: str
    pixel_sha256: str
    duplicate_group_id: Optional[str]
    representative_sample_id: Optional[str]
    eligibility_decision: str
    reason_code: str
    policy_version: str
    evidence_reference: str


@dataclass(frozen=True)
class ExclusionDecision:
    """Focused logical exclusion manifest entry referencing original source & reason."""

    original_sample_id: str
    original_image_id: str
    original_filepath: str
    original_class_name: str
    original_multiclass_label_id: int
    original_binary_label_id: int
    duplicate_group_id: str
    conflict_category: str
    representative_sample_id: Optional[str]
    exclusion_decision: str
    reason_code: str
    policy_version: str
    evidence_reference: str


@dataclass(frozen=True)
class AmbiguousAnnotationRecord:
    """Quarantined conflicting-label sample preserving unresolved provenance."""

    original_sample_id: str
    original_image_id: str
    original_filepath: str
    original_class_name: str
    original_multiclass_label_id: int
    original_binary_label_id: int
    file_sha256: str
    pixel_sha256: str
    duplicate_group_id: str
    conflict_type: str
    peer_image_ids: List[str]
    peer_class_labels: List[str]
    affected_tasks: str
    verification_evidence: str
    exclusion_reason: str
    annotation_provenance: str
    semantic_resolution_status: str


@dataclass(frozen=True)
class ClassDistributionReconciliation:
    """Per-class sample balance across original, excluded, and eligible retained pools."""

    class_id: int
    original_class_name: str
    original_count: int
    same_class_excluded: int
    conflict_excluded: int
    total_excluded: int
    eligible_count: int
    retention_percentage: float


@dataclass(frozen=True)
class DuplicateResolutionSummary:
    """Aggregate accounting summary across all Phase 4.5 cleaning decisions."""

    dataset_version: str
    policy_version: str
    original_samples: int
    exact_duplicate_groups_processed: int
    same_class_groups_resolved: int
    cross_class_same_binary_quarantined: int
    cross_class_cross_binary_quarantined: int
    unaffected_retained: int
    same_class_representatives_retained: int
    redundant_exact_copies_excluded: int
    multiclass_conflict_samples_quarantined: int
    binary_conflict_samples_quarantined: int
    total_eligible_retained: int
    total_excluded: int
    dataset_retention_percentage: float
    original_binary_distribution: Dict[str, int]
    eligible_binary_distribution: Dict[str, int]
    original_multiclass_imbalance_ratio: float
    eligible_multiclass_imbalance_ratio: float
    affected_classes_count: int


@dataclass(frozen=True)
class CleaningPolicyValidationResult:
    """Verification report proving every invariant of the decision manifest holds."""

    total_decisions_match_original: bool
    unique_sample_coverage: bool
    retained_excluded_disjoint: bool
    all_same_class_one_representative: bool
    all_conflicts_zero_retained: bool
    representatives_belong_to_groups: bool
    no_unaffected_excluded: bool
    all_exclusions_have_reasons: bool
    all_conflicts_in_ambiguity_manifest: bool
    original_labels_and_paths_preserved: bool
    all_classes_represented: bool
    counts_reconcile: bool
    class_counts_reconcile: bool
    remaining_exact_duplicates_in_eligible: int
    passed: bool
    violations: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExactDuplicateResolutionResult:
    """Master structured Phase 4.5 output returned by DALCore."""

    dataset_name: str
    dataset_version: str
    policy_version: str
    original_samples: int
    exact_duplicate_groups_processed: int
    unaffected_retained: int
    same_class_representatives_retained: int
    redundant_exact_copies_excluded: int
    cross_class_conflict_quarantined: int
    cross_binary_conflict_quarantined: int
    total_eligible_retained: int
    total_excluded: int
    remaining_verified_exact_duplicates: int
    resolution_summary: DuplicateResolutionSummary
    class_reconciliation: List[ClassDistributionReconciliation]
    policy_validation: CleaningPolicyValidationResult
    generated_visualizations: List[str]
    generated_artifacts: List[str]
    output_dir: str
    policy_fingerprint: str
    config_fingerprint: str
    runtime_seconds: float
    peak_memory_mb: float
    memory_measurement_method: str
    status: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class NearDuplicateDetectionConfig:
    """Validated Phase 4.6 configuration contract for near-duplicate audit & grouping."""

    project_root: str
    enabled: bool
    population_mode: str
    expected_dataset_version: str
    expected_manifest_fingerprint: str
    expected_duplicate_audit_fingerprint: str
    expected_cleaning_policy_fingerprint: str
    input_manifest_dir: str
    input_exact_audit_dir: str
    input_cleaning_decision_dir: str
    output_audit_dir: str
    search_method: str
    block_size: int
    memory_budget_mb: int
    max_rmse_threshold: float
    rmse_thresholds: List[float]
    ssim_thresholds: List[float]
    ssim_window_size: int
    ssim_data_range: int
    phash_thresholds: List[int]
    perceptual_hash_size: int
    tier1_max_rmse: float
    tier1_min_ssim: float
    tier1_max_hash_dist: int
    tier2_max_rmse: float
    tier2_min_ssim: float
    tier2_max_hash_dist: int
    enable_transformation_audit: bool
    transform_rmse_threshold: float
    enable_threshold_sensitivity: bool
    grouping_policy_version: str
    primary_grouping_policy_name: str
    group_id_strategy: str
    execution_device: str
    random_seed: int
    generate_visualizations: bool
    strict_integrity_verification: bool
    visualization_settings: Dict[str, object]
    config_fingerprint: str


@dataclass(frozen=True)
class PixelDistanceMetrics:
    """Native [0, 255] intensity-scale pixel difference descriptors without uint8 overflow."""

    rmse: float
    mae: float
    max_abs_diff: int
    pixel_equality_ratio: float
    diff_le_1_ratio: float
    diff_le_2_ratio: float
    diff_le_5_ratio: float


@dataclass(frozen=True)
class StructuralSimilarityMetrics:
    """Structural Similarity Index (SSIM) and Normalized Cross-Correlation (NCC)."""

    ssim: float
    ncc: float
    win_size: int
    data_range: int


@dataclass(frozen=True)
class PerceptualHashMetrics:
    """Audit-only 64-bit perceptual hash Hamming distances."""

    ahash_hamming: int
    dhash_hamming: int
    phash_hamming: int
    min_hamming: int
    hash_bits: int


@dataclass(frozen=True)
class SimilarityCandidatePair:
    """Canonical unordered candidate image pair discovered by exhaustive/verified search."""

    canonical_pair_id: str
    sample_id_a: str
    sample_id_b: str
    image_id_a: str
    image_id_b: str
    filepath_a: str
    filepath_b: str
    class_name_a: str
    class_name_b: str
    multiclass_label_a: int
    multiclass_label_b: int
    binary_label_a: int
    binary_label_b: int
    eligibility_a: str
    eligibility_b: str
    both_eligible: bool
    file_sha256_a: str
    file_sha256_b: str
    pixel_sha256_a: str
    pixel_sha256_b: str
    is_cross_class: bool
    is_cross_binary: bool


@dataclass(frozen=True)
class SimilarityVerificationResult:
    """Multi-signal verified similarity record for one non-exact candidate pair."""

    pair: SimilarityCandidatePair
    pixel_metrics: PixelDistanceMetrics
    structural_metrics: StructuralSimilarityMetrics
    hash_metrics: PerceptualHashMetrics
    similarity_tier: str
    verification_status: str
    label_relationship: str


@dataclass(frozen=True)
class TransformationSimilarityRecord:
    """Isolated transformation-aware similarity match (audit-only, not auto-grouped)."""

    canonical_pair_id: str
    transform_name: str
    sample_id_a: str
    sample_id_b: str
    image_id_a: str
    image_id_b: str
    class_name_a: str
    class_name_b: str
    binary_label_a: int
    binary_label_b: int
    both_eligible: bool
    native_rmse: float
    transformed_rmse: float
    transformed_mae: float
    transformed_max_abs_diff: int
    min_component_std: float
    mean_intensity_offset: float
    audit_note: str


@dataclass(frozen=True)
class SimilarityConflictRecord:
    """Cross-class or cross-binary similar pair documented with preserved ground truth."""

    canonical_pair_id: str
    sample_id_a: str
    sample_id_b: str
    image_id_a: str
    image_id_b: str
    original_class_a: str
    original_class_b: str
    binary_label_a: int
    binary_label_b: int
    both_eligible: bool
    conflict_scope: str
    rmse: float
    ssim: float
    mae: float
    max_abs_diff: int
    ncc: float
    ahash_hamming: int
    dhash_hamming: int
    phash_hamming: int
    similarity_tier: str
    potential_supervision_ambiguity: str
    proposed_grouping_decision: str


@dataclass(frozen=True)
class SimilarityGraphEdge:
    """Accepted undirected similarity graph edge traceable to multi-signal evidence."""

    edge_id: str
    policy_name: str
    canonical_pair_id: str
    sample_id_a: str
    sample_id_b: str
    image_id_a: str
    image_id_b: str
    rmse: float
    ssim: float
    min_hash_hamming: int
    similarity_tier: str
    is_cross_class: bool
    is_cross_binary: bool
    via_excluded_bridge: bool = False


@dataclass(frozen=True)
class SimilarityGroup:
    """Deterministic similarity-aware connected component over a sample population."""

    similarity_group_id: str
    policy_name: str
    member_count: int
    is_singleton: bool
    accepted_edge_count: int
    graph_density: float
    graph_diameter: int
    bridge_edge_count: int
    chaining_risk_level: str
    max_pairwise_rmse: float
    min_pairwise_ssim: float
    sample_ids: List[str]
    original_image_ids: List[str]
    original_class_labels: List[str]
    distinct_class_count: int
    distinct_binary_count: int
    is_mixed_class: bool
    is_mixed_binary: bool
    group_category: str
    confidence_classification: str


@dataclass(frozen=True)
class SimilarityGroupAssignment:
    """Per-sample administrative candidate group assignment record."""

    original_sample_id: str
    original_image_id: str
    original_filepath: str
    original_class_name: str
    original_multiclass_label_id: int
    original_binary_label_id: int
    similarity_group_id: str
    group_size: int
    group_category: str
    grouping_policy_version: str
    source_manifest_fingerprint: str
    source_cleaning_policy_fingerprint: str
    grouping_confidence_classification: str


@dataclass(frozen=True)
class GroupConsistencyReport:
    """Validation report asserting all Phase 4.6 group assignment and leakage invariants."""

    policy_name: str
    eligible_sample_count: int
    assigned_sample_count: int
    all_eligible_represented: bool
    single_group_per_sample: bool
    no_excluded_samples_included: bool
    all_edges_intra_group: bool
    original_labels_preserved: bool
    original_filepaths_preserved: bool
    deterministic_group_ids: bool
    group_member_counts_reconcile: bool
    cross_class_groups_documented: bool
    all_edges_verified_evidence: bool
    no_physical_dataset_modifications: bool
    no_dataset_splits_created: bool
    passed: bool
    violations: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ThresholdSensitivityResult:
    """Single row in threshold/policy sensitivity comparison table."""

    policy_name: str
    policy_family: str
    rule_description: str
    population: str
    candidate_pair_count: int
    accepted_edge_count: int
    rejected_candidate_count: int
    affected_images_count: int
    same_class_edges: int
    cross_class_same_binary_edges: int
    cross_binary_edges: int
    similarity_group_count: int
    singleton_group_count: int
    non_singleton_group_count: int
    largest_group_size: int
    mixed_class_group_count: int
    mixed_binary_group_count: int
    minority_classes_grouped_samples: int
    chaining_excess_pairs: int
    false_positive_risk_note: str
    false_negative_risk_note: str
    chaining_risk_note: str


@dataclass(frozen=True)
class NearDuplicateAuditResult:
    """Master structured Phase 4.6 output returned by DALCore."""

    dataset_name: str
    dataset_version: str
    grouping_policy_version: str
    primary_policy_name: str
    original_samples: int
    eligible_samples: int
    search_method: str
    search_exhaustive: bool
    possible_pairs_original: int
    possible_pairs_eligible: int
    evaluated_candidate_pairs_original: int
    evaluated_candidate_pairs_eligible: int
    tier_counts_eligible: Dict[str, int]
    cross_class_pairs_eligible: int
    cross_binary_pairs_eligible: int
    transformation_candidates_count: int
    total_groups_primary: int
    singleton_groups_primary: int
    non_singleton_groups_primary: int
    largest_group_size_primary: int
    mixed_label_groups_primary: int
    bridge_edges_detected: int
    chaining_warnings: List[str]
    consistency_validation: GroupConsistencyReport
    generated_visualizations: List[str]
    generated_artifacts: List[str]
    output_dir: str
    near_duplicate_audit_fingerprint: str
    candidate_grouping_fingerprint: str
    config_fingerprint: str
    runtime_seconds: float
    peak_memory_mb: float
    memory_measurement_method: str
    execution_device: str
    status: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class DatasetVersioningConfig:
    """Validated Phase 4.7 configuration contract for immutable dataset version materialization."""

    project_root: str
    enabled: bool
    source_dataset_version: str
    target_dataset_version: str
    source_manifest_dir: str
    source_exact_audit_dir: str
    source_cleaning_decision_dir: str
    source_near_audit_dir: str
    output_version_dir: str
    registry_path: str
    expected_manifest_fingerprint: str
    expected_exact_audit_fingerprint: str
    expected_cleaning_policy_fingerprint: str
    expected_near_audit_fingerprint: str
    expected_candidate_grouping_fingerprint: str
    approved_grouping_policy_name: str
    grouping_policy_version: str
    expected_eligible_count: int
    expected_excluded_count: int
    expected_accepted_edge_count: int
    strict_integrity_verification: bool
    allow_incompatible_overwrite: bool
    config_fingerprint: str


@dataclass(frozen=True)
class CleanSampleRecord:
    """Canonical immutable sample record inside logically materialized dataset version."""

    original_sample_id: str
    original_image_id: str
    original_filepath: str
    original_class_name: str
    multiclass_label_id: int
    binary_label_id: int
    width: int
    height: int
    channels: int
    image_format: str
    color_mode: str
    dtype: str
    bit_depth: int
    file_sha256: str
    pixel_sha256: str
    retention_decision: str
    retention_reason_code: str
    exact_duplicate_group_id: str
    similarity_group_id: str
    similarity_group_size: int
    similarity_group_category: str
    similarity_grouping_policy: str
    source_dataset_version: str
    source_manifest_fingerprint: str
    source_cleaning_policy_fingerprint: str
    source_grouping_fingerprint: str


@dataclass(frozen=True)
class DatasetVersionValidationResult:
    """Comprehensive acceptance validation for materialized dataset version."""

    dataset_version: str
    retained_samples_count: int
    excluded_samples_count: int
    total_original_accounted: int
    exact_eligible_match: bool
    exact_excluded_match: bool
    all_original_accounted: bool
    zero_remaining_exact_duplicates: bool
    zero_changed_labels: bool
    zero_additional_exclusions: bool
    single_similarity_group_per_sample: bool
    accepted_edges_preserved_and_verified: bool
    mixed_label_groups_preserved: bool
    ssim_math_verified: bool
    source_files_unchanged: bool
    no_physical_image_copies: bool
    passed: bool
    violations: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class DatasetVersionResult:
    """Master structured Phase 4.7 dataset versioning output."""

    dataset_name: str
    source_dataset_version: str
    target_dataset_version: str
    approved_grouping_policy_name: str
    total_original_samples: int
    retained_samples: int
    excluded_samples: int
    similarity_groups_count: int
    singleton_groups_count: int
    multi_member_groups_count: int
    mixed_label_groups_count: int
    accepted_edges_count: int
    class_distribution: Dict[str, int]
    binary_distribution: Dict[str, int]
    dataset_version_fingerprint: str
    config_fingerprint: str
    validation: DatasetVersionValidationResult
    generated_artifacts: List[str]
    output_dir: str
    runtime_seconds: float
    peak_memory_mb: float
    memory_measurement_method: str
    status: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class DatasetSplittingConfig:
    """Validated Phase 4.8 configuration contract for group-aware stratified splitting."""

    project_root: str
    enabled: bool
    split_version: str
    source_dataset_version: str
    source_version_dir: str
    output_splits_root: str
    output_split_dir: str
    expected_dataset_version_fingerprint: str
    approved_grouping_policy_name: str
    train_ratio: float
    validation_ratio: float
    test_ratio: float
    stratification_tolerance: float
    random_seed: int
    cv_enabled: bool
    cv_n_splits: int
    cv_shuffle: bool
    cv_random_seed: int
    enforce_test_set_lock: bool
    generate_visualizations: bool
    strict_integrity_verification: bool
    allow_incompatible_overwrite: bool
    visualization_settings: Dict[str, object]
    config_fingerprint: str


@dataclass(frozen=True)
class GroupPartitionAssignment:
    """Atomic similarity group allocation to one split partition."""

    similarity_group_id: str
    partition: str
    member_count: int
    is_mixed_class: bool
    is_mixed_binary: bool
    class_counts: Dict[str, int]
    image_ids: List[str]
    sample_ids: List[str]


@dataclass(frozen=True)
class SplitLeakageValidationResult:
    """Strict zero-leakage and coverage validation report for Phase 4.8 splits."""

    split_version: str
    total_eligible: int
    assigned_count: int
    train_count: int
    validation_count: int
    test_count: int
    excluded_count: int
    all_eligible_assigned_once: bool
    zero_excluded_in_splits: bool
    zero_sample_overlap: bool
    zero_image_id_overlap: bool
    zero_filepath_overlap: bool
    zero_file_sha256_overlap: bool
    zero_pixel_sha256_overlap: bool
    zero_group_overlap: bool
    zero_accepted_edge_violations: bool
    all_classes_in_all_partitions: bool
    mixed_groups_atomic: bool
    original_labels_preserved: bool
    original_files_preserved: bool
    max_class_proportion_deviation: float
    passed: bool
    violations: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class CrossValidationIntegrityReport:
    """Validation report confirming strictly training-only group-aware 5-fold CV."""

    cv_n_splits: int
    cv_random_seed: int
    total_train_samples: int
    total_cv_assignments: int
    zero_outer_val_in_cv: bool
    zero_outer_test_in_cv: bool
    zero_group_overlap_across_folds: bool
    every_train_sample_in_one_val_fold: bool
    all_classes_in_every_fold: bool
    mixed_groups_atomic: bool
    cv_fingerprint: str
    fold_counts: Dict[int, Dict[str, int]]
    fold_class_distributions: Dict[int, Dict[str, int]]
    passed: bool
    violations: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class TestSetLock:
    """Immutable guard contract locking the held-out test set against fitting/tuning leakage."""

    split_version: str
    split_fingerprint: str
    dataset_version_fingerprint: str
    test_sample_count: int
    test_sample_ids_sha256: str
    locked: bool
    forbidden_operations: List[str]
    authorized_evaluation_phase: str
    eda_limitation_note: str


@dataclass(frozen=True)
class DatasetSplittingResult:
    """Master structured Phase 4.8 dataset splitting and CV fold construction output."""

    split_version: str
    source_dataset_version: str
    algorithm_name: str
    random_seed: int
    train_count: int
    validation_count: int
    test_count: int
    class_distribution_by_split: Dict[str, Dict[str, int]]
    binary_distribution_by_split: Dict[str, Dict[str, int]]
    cv_fold_counts: Dict[int, Dict[str, int]]
    leakage_validation: SplitLeakageValidationResult
    cv_validation: CrossValidationIntegrityReport
    test_set_lock: TestSetLock
    split_fingerprint: str
    cv_fingerprint: str
    config_fingerprint: str
    residual_diagnostics_count: int
    generated_visualizations: List[str]
    generated_artifacts: List[str]
    output_dir: str
    runtime_seconds: float
    peak_memory_mb: float
    memory_measurement_method: str
    status: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class DALFoundationConfig:
    """Validated Phase 4.9 complete DAL foundation verification & orchestration config."""

    project_root: str
    enabled: bool
    reuse_verified_artifacts: bool
    verify_environment: bool
    output_verification_dir: str
    strict_integrity_verification: bool
    config_fingerprint: str


@dataclass(frozen=True)
class FoundationVerificationResult:
    """Master structured Phase 4.9 end-to-end DAL foundation verification result."""

    dataset_version: str
    split_version: str
    original_samples: int
    eligible_samples: int
    excluded_samples: int
    train_count: int
    validation_count: int
    test_count: int
    cv_folds_verified: int
    source_integrity_passed: bool
    cleaning_integrity_passed: bool
    grouping_integrity_passed: bool
    splitting_integrity_passed: bool
    cv_integrity_passed: bool
    test_lock_active: bool
    reproducibility_verified: bool
    all_checks_passed: bool
    dataset_version_fingerprint: str
    split_fingerprint: str
    cv_fingerprint: str
    foundation_fingerprint: str
    generated_artifacts: List[str]
    output_dir: str
    runtime_seconds: float
    peak_memory_mb: float
    memory_measurement_method: str
    status: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)





