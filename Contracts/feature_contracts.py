"""Preprocessing and feature engineering contracts (Contracts 7-10)."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple


@dataclass(frozen=True)
class PreprocessingSpec:
    pipeline_id: str
    operations: List[Dict[str, Any]] = field(default_factory=list)
    target_size: Tuple[int, int] = (40, 24)
    preserve_aspect_ratio: bool = True
    requires_train_fit: bool = False
    channel_mode: Literal["gray_1ch", "dual_2ch", "rgb_repeat_3ch"] = "gray_1ch"


@dataclass(frozen=True)
class FeatureSchema:
    feature_set_id: str
    feature_names: List[str] = field(default_factory=list)
    group_map: Dict[str, List[str]] = field(default_factory=dict)
    total_dim: int = 0
    preprocessing_id: str = "P1"
    extractor_version: str = "1.0"


@dataclass(frozen=True)
class FeatureMatrix:
    split_role: str
    image_ids: List[str]
    X: Any
    y_12: Any
    y_bin: Any
    group_ids: List[str]
    schema: FeatureSchema
    matrix_sha256: str = ""


@dataclass(frozen=True)
class ReductionPipelineArtifact:
    reduction_id: str
    method: Literal["none", "corr_prune", "mi_topk", "pca", "lda"]
    fit_split: str
    input_dim: int
    output_dim: int
    kept_feature_names: Optional[List[str]] = None
    explained_variance_ratio_sum: Optional[float] = None
    fitted_state_path: Optional[str] = None


@dataclass(frozen=True)
class PreprocessingConfig:
    """Validated Phase 5.1 preprocessing configuration enforcing P0 raw baseline & locks."""

    project_root: str
    enabled: bool
    active_pipeline: str
    dataset_version: str
    split_version: str
    source_version_dir: str
    source_split_dir: str
    source_cv_dir: str
    output_preprocessing_root: str
    output_pipeline_dir: str
    pipelines_config_path: str
    expected_dataset_version_fingerprint: str
    expected_split_fingerprint: str
    expected_cv_fingerprint: str
    expected_foundation_fingerprint: str
    input_width: int
    input_height: int
    input_channels: int
    input_dtype: str
    raw_baseline_enabled: bool
    output_dtype: str
    preserve_pixel_values: bool
    preserve_resolution: bool
    preserve_channels: bool
    train_partition_enabled: bool
    validation_partition_enabled: bool
    test_partition_enabled: bool
    enforce_test_set_lock: bool
    generate_visualizations: bool
    strict_integrity_verification: bool
    allow_incompatible_overwrite: bool
    visualization_settings: Dict[str, object]
    config_fingerprint: str


@dataclass(frozen=True)
class OperationMetadata:
    """Immutable metadata contract for a registered preprocessing operation."""

    operation_id: str
    operation_name: str
    operation_version: str
    input_representation: Dict[str, Any]
    output_representation: Dict[str, Any]
    parameters: Dict[str, Any]
    requires_fitting: bool
    fit_scope: str
    authorized_phase: str
    enabled: bool
    operation_fingerprint: str


@dataclass(frozen=True)
class PipelineRegistryEntry:
    """Immutable metadata entry describing an executable or locked preprocessing pipeline."""

    pipeline_id: str
    description: str
    ordered_operation_ids: List[str]
    operation_versions: Dict[str, str]
    configuration: Dict[str, Any]
    fit_scope: str
    native_input_requirements: Dict[str, Any]
    output_representation: Dict[str, Any]
    pipeline_fingerprint: str
    authorized_phase: str
    authorized: bool
    enabled: bool


@dataclass(frozen=True)
class FitScopeToken:
    """Validated token proving authorized training-only or CV-fold-only fit provenance."""

    fit_scope: str
    population_fingerprint: str
    sample_count: int
    cv_fold_id: Optional[int]
    outer_validation_excluded: bool
    outer_test_excluded: bool
    fold_validation_excluded: bool


@dataclass(frozen=True)
class PartitionSampleRef:
    """Canonical reference to one sample loaded strictly from an authorized split manifest."""

    original_sample_id: str
    original_image_id: str
    original_filepath: str
    original_class_name: str
    multiclass_label_id: int
    binary_label_id: int
    similarity_group_id: str
    partition: str
    expected_width: int
    expected_height: int
    expected_channels: int
    expected_dtype: str
    expected_file_sha256: str
    expected_pixel_sha256: str
    resolved_image_path: str


@dataclass(frozen=True)
class SampleNumericalValidationRecord:
    """Per-sample P0 baseline numerical and pixel preservation validation record."""

    original_sample_id: str
    original_image_id: str
    partition: str
    input_shape: str
    output_shape: str
    input_channels: int
    output_channels: int
    input_dtype: str
    output_dtype: str
    min_pixel_value: float
    max_pixel_value: float
    mae: float
    rmse: float
    max_abs_diff: float
    exact_pixel_equality_ratio: float
    has_nan: bool
    has_inf: bool
    overflow: bool
    underflow: bool
    clipped: bool
    identity_preserved: bool
    label_preserved: bool
    passed: bool


@dataclass(frozen=True)
class PreprocessingResult:
    """Master structured Phase 5.1 preprocessing baseline output."""

    dataset_version: str
    split_version: str
    pipeline_id: str
    authorized_partitions: List[str]
    train_processed_count: int
    validation_processed_count: int
    total_authorized_processed: int
    test_images_accessed_for_preprocessing: int
    input_shape_distribution: Dict[str, int]
    output_shape_distribution: Dict[str, int]
    input_channel_distribution: Dict[str, int]
    output_channel_distribution: Dict[str, int]
    input_dtype: str
    output_dtype: str
    max_observed_mae: float
    max_observed_rmse: float
    max_observed_abs_diff: float
    min_pixel_equality_ratio: float
    invalid_samples_count: int
    train_intensity_stats: Dict[str, float]
    validation_intensity_stats: Dict[str, float]
    test_lock_verified: bool
    fit_scope_verified: bool
    pipeline_fingerprint: str
    preprocessing_fingerprint: str
    config_fingerprint: str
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
class NormalizationConfig:
    """Validated Phase 5.2 configuration contract for independent N1-N7 normalization pipelines."""

    project_root: str
    enabled: bool
    dataset_version: str
    split_version: str
    source_version_dir: str
    source_split_dir: str
    source_cv_dir: str
    source_baseline_dir: str
    output_preprocessing_root: str
    comparison_output_dir: str
    pipelines_config_path: str
    expected_dataset_version_fingerprint: str
    expected_split_fingerprint: str
    expected_cv_fingerprint: str
    expected_foundation_fingerprint: str
    expected_p0_pipeline_fingerprint: str
    expected_p0_preprocessing_fingerprint: str
    active_pipelines: List[str]
    input_width: int
    input_height: int
    input_channels: int
    input_dtype: str
    output_dtype: str
    fixed_scale_divisor: float
    epsilon: float
    std_ddof: int
    percentile_low: float
    percentile_high: float
    quantile_interpolation: str
    constant_image_policy: str
    fit_cv_fold_states: bool
    train_partition_enabled: bool
    validation_partition_enabled: bool
    test_partition_enabled: bool
    enforce_test_set_lock: bool
    generate_visualizations: bool
    strict_integrity_verification: bool
    allow_incompatible_overwrite: bool
    visualization_settings: Dict[str, object]
    config_fingerprint: str


@dataclass(frozen=True)
class FittedNormalizationState:
    """Serialized cryptographic fit artifact for stateful normalization (N4, N5, N6)."""

    pipeline_id: str
    operation_id: str
    operation_version: str
    fit_scope: str
    cv_fold_id: Optional[int]
    dataset_version: str
    split_version: str
    dataset_version_fingerprint: str
    split_fingerprint: str
    cv_fingerprint: str
    fit_population_fingerprint: str
    fit_sample_count: int
    fit_pixel_count: int
    fitted_parameters: Dict[str, float]
    numerical_conventions: Dict[str, Any]
    config_fingerprint: str
    fitted_state_fingerprint: str


@dataclass(frozen=True)
class NormalizationPipelineResult:
    """Structured execution output for a single independent normalization pipeline (N1..N7)."""

    pipeline_id: str
    operation_id: str
    requires_fitting: bool
    dataset_version: str
    split_version: str
    authorized_partitions: List[str]
    train_processed_count: int
    validation_processed_count: int
    total_authorized_processed: int
    test_images_accessed: int
    input_shape_distribution: Dict[str, int]
    output_shape_distribution: Dict[str, int]
    output_channel_distribution: Dict[str, int]
    output_dtype: str
    expected_output_range: str
    train_stats: Dict[str, Any]
    validation_stats: Dict[str, Any]
    clipped_pixels_total: int
    clipped_pixel_ratio_total: float
    constant_fallback_count: int
    invalid_outputs_count: int
    invertible: bool
    max_inverse_reconstruction_error: float
    fitted_state_files: List[str]
    fitted_states_count: int
    pipeline_fingerprint: str
    preprocessing_fingerprint: str
    generated_artifacts: List[str]
    output_dir: str
    runtime_seconds: float
    peak_memory_mb: float
    status: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    reused_verified_artifacts: bool = False


@dataclass(frozen=True)
class NormalizationComparisonResult:
    """Aggregated Phase 5.2 comparison across P0 and executed N1-N7 pipelines."""

    dataset_version: str
    split_version: str
    executed_pipelines: List[str]
    total_image_transformations: int
    total_stateful_artifacts: int
    test_images_accessed: int
    pipeline_results: List[NormalizationPipelineResult]
    comparison_artifacts: List[str]
    generated_visualizations: List[str]
    comparison_dir: str
    comparison_fingerprint: str
    runtime_seconds: float
    peak_memory_mb: float
    memory_measurement_method: str
    status: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    total_transformation_coverage: int = 0
    reused_pipeline_count: int = 0


@dataclass(frozen=True)
class ContrastConfig:
    """Phase 5.3 settings composed with the verified native source configuration."""
    source: NormalizationConfig
    active_pipelines: List[str]
    generate_visualizations: bool
    reuse_verified_artifacts: bool
    diagnostics: Dict[str, Any]
    visualization_settings: Dict[str, Any]
    config_fingerprint: str


@dataclass(frozen=True)
class ContrastPipelineResult:
    pipeline_id: str
    operation_id: str
    parameters: Dict[str, Any]
    train_processed_count: int
    validation_processed_count: int
    output_range: List[float]
    train_stats: Dict[str, Any]
    validation_stats: Dict[str, Any]
    diagnostics: Dict[str, Any]
    invalid_outputs_count: int
    deterministic_checks: int
    pipeline_fingerprint: str
    preprocessing_fingerprint: str
    runtime_seconds: float
    peak_memory_mb: float
    output_dir: str
    generated_artifacts: List[str]
    status: str = 'COMPLETED_AND_VERIFIED'
    reused_verified_artifacts: bool = False


@dataclass(frozen=True)
class ContrastComparisonResult:
    pipeline_results: List[ContrastPipelineResult]
    total_image_transformations: int
    total_transformation_coverage: int
    reused_pipeline_count: int
    test_images_accessed: int
    fitted_states_count: int
    comparison_fingerprint: str
    comparison_dir: str
    comparison_artifacts: List[str]
    generated_visualizations: List[str]
    runtime_seconds: float
    peak_memory_mb: float
    status: str = 'COMPLETED_AND_VERIFIED'
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class NoiseReductionConfig(ContrastConfig):
    """Phase 5.4 stateless settings with immutable Phase 5.2/5.3 prerequisites."""
    synthetic_validation: Dict[str, Any]
    contrast_prerequisite: ContrastConfig


@dataclass(frozen=True)
class NoiseReductionPipelineResult(ContrastPipelineResult):
    """Native-DN denoising result using the shared stateless bundle contract."""


@dataclass(frozen=True)
class NoiseReductionComparisonResult(ContrastComparisonResult):
    """Real-image coverage is separate from isolated synthetic validation."""
    synthetic_transformations: int = 0


@dataclass(frozen=True)
class BackgroundCorrectionConfig(ContrastConfig):
    """Independent native background alternatives composed with immutable N/C/D prerequisites."""
    synthetic_validation: Dict[str, Any]
    noise_prerequisite: NoiseReductionConfig


@dataclass(frozen=True)
class BackgroundPipelineResult(ContrastPipelineResult):
    """Signed residual or explicitly polarized top-hat output, without dataset fitting."""


@dataclass(frozen=True)
class BackgroundComparisonResult(ContrastComparisonResult):
    synthetic_transformations: int = 0


@dataclass(frozen=True)
class RepresentationConfig:
    """Explicit stage representation settings with an immutable prerequisite configuration."""
    phase: str
    source: NormalizationConfig
    active_pipelines: List[str]
    prerequisite: Any
    settings: Dict[str, Any]
    config_fingerprint: str


@dataclass(frozen=True)
class RepresentationPipelineResult:
    pipeline_id: str
    output_representation: Dict[str, Any]
    train_processed_count: int
    validation_processed_count: int
    preprocessing_fingerprint: str
    pipeline_fingerprint: str
    runtime_seconds: float
    peak_memory_mb: float
    output_dir: str
    diagnostics: Dict[str, Any]
    independent_verification: Dict[str, Any]
    generated_artifacts: List[str] = field(default_factory=list)
    invalid_outputs_count: int = 0
    reused_verified_artifacts: bool = False
    status: str = 'COMPLETED_AND_VERIFIED'


@dataclass(frozen=True)
class RepresentationStageResult:
    phase: str
    pipeline_results: List[RepresentationPipelineResult]
    total_image_transformations: int
    total_transformation_coverage: int
    reused_pipeline_count: int
    synthetic_transformations: int
    runtime_seconds: float
    peak_memory_mb: float
    comparison_dir: str
    comparison_fingerprint: str
    generated_visualizations: List[str]
    test_images_accessed: int = 0
    fitted_states_count: int = 0
    status: str = 'COMPLETED_AND_VERIFIED'
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
