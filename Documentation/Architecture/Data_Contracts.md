# Canonical Data Contracts (`Contracts/`)

**Phase:** Phase 3 Architecture Specification (21 Typed Cross-Layer Contracts)

---

## 1. Contract Registry Overview

All cross-layer payloads are immutable or validated Python `@dataclass` objects organized across five modules in `Contracts/`.

### `Contracts/dataset_contracts.py` (Contracts 1–6)
1. **`ImageRecord`:**
   - Fields: `image_id: str`, `numeric_id: int`, `rel_path: str`, `class_name: str`, `class_idx_12: int`, `binary_label: int`, `sha256: str`, `width: int`, `height: int`, `mean_intensity: float`, `std_intensity: float`.
   - Owner: `DAL_Core` | Producer: `metadata_loader` | Consumers: `duplicate_resolver`, `dataset_providers`, `Evaluation_Core`.
2. **`DatasetManifest`:**
   - Fields: `dataset_name: str`, `zip_sha256: str`, `total_images: int`, `records: List[ImageRecord]`, `class_names: List[str]`, `created_utc: str`.
   - Owner: `DAL_Core` | Producer: `metadata_loader` | Consumers: `duplicate_resolver`, `Experiments_Core`.
3. **`DuplicateGroup`:**
   - Fields: `group_id: str`, `group_type: Literal["exact_within", "exact_cross_conflict", "near_dup_cluster", "singleton"]`, `member_ids: List[str]`, `canonical_keep_id: Optional[str]`, `excluded_ids: List[str]`, `max_internal_rmse: Optional[float]`.
   - Owner: `DAL_Core` | Producer: `duplicate_resolver` | Consumers: `leakage_aware_splitter`, `Tests/`.
4. **`SplitAssignment`:**
   - Fields: `image_id: str`, `split_role: Literal["train", "val", "test", "excluded"]`, `group_id: str`, `cv_fold_id: Optional[int]`, `class_idx_12: int`, `binary_label: int`.
   - Owner: `DAL_Core` | Producer: `leakage_aware_splitter` | Consumers: `dataset_providers`, `Evaluation_Core`.
5. **`SplitManifest`:**
   - Fields: `split_name: str`, `dataset_version: str`, `seed: int`, `near_dup_rmse_threshold: float`, `split_fingerprint: str`, `assignments: List[SplitAssignment]`, `class_counts_by_split: Dict[str, Dict[str, int]]`.
   - Owner: `DAL_Core` | Producer: `leakage_aware_splitter` | Consumers: `Experiments_Core`, `Training_Core`, `Evaluation_Core`.
6. **`SplitIntegrityReport`:**
   - Fields: `split_fingerprint: str`, `zero_id_overlap: bool`, `zero_group_overlap: bool`, `zero_sha256_overlap: bool`, `all_cross_conflicts_excluded: bool`, `max_class_proportion_deviation: float`, `passed: bool`, `violations: List[str]`.
   - Owner: `DAL_Core` | Producer: `DAL_Core.verify_split_invariants` | Consumers: `Experiments_Core`, `Tests/`.

### `Contracts/feature_contracts.py` (Contracts 7–10)
7. **`PreprocessingSpec`:**
   - Fields: `pipeline_id: str` (`P0..P5`), `operations: List[Dict[str, Any]]`, `target_size: Tuple[int, int]`, `preserve_aspect_ratio: bool`, `requires_train_fit: bool`, `channel_mode: Literal["gray_1ch", "dual_2ch", "rgb_repeat_3ch"]`.
   - Owner: `Configuration` | Producer: `schema_validator` | Consumers: `DAL_Core`, `Experiments_Core`.
8. **`FeatureSchema`:**
   - Fields: `feature_set_id: str`, `feature_names: List[str]`, `group_map: Dict[str, List[str]]`, `total_dim: int`, `preprocessing_id: str`, `extractor_version: str`.
   - Owner: `Feature_Engineering_Core` | Producer: `feature_registry` | Consumers: `dimensionality_reduction`, `Evaluation_Core`.
9. **`FeatureMatrix`:**
   - Fields: `split_role: str`, `image_ids: List[str]`, `X: np.ndarray`, `y_12: np.ndarray`, `y_bin: np.ndarray`, `group_ids: List[str]`, `schema: FeatureSchema`, `matrix_sha256: str`.
   - Owner: `Feature_Engineering_Core` | Producer: `feature_engineering_core` | Consumers: `dimensionality_reduction`, `Training_Core`.
10. **`ReductionPipelineArtifact`:**
    - Fields: `reduction_id: str`, `method: Literal["none", "corr_prune", "mi_topk", "pca", "lda"]`, `fit_split: str`, `input_dim: int`, `output_dim: int`, `kept_feature_names: Optional[List[str]]`, `explained_variance_ratio_sum: Optional[float]`, `fitted_state_path: Optional[str]`.
    - Owner: `Feature_Engineering_Core` | Producer: `dimensionality_reduction` | Consumers: `Training_Core`, `RunResult`.

### `Contracts/model_contracts.py` (Contracts 11–14)
11. **`ModelSpec`:**
    - Fields: `model_id: str`, `paradigm: Literal["classical", "deep_native", "deep_transfer", "literature_approx"]`, `architecture_name: str`, `num_classes: int`, `input_shape: Tuple[int, ...]`, `hyperparameters: Dict[str, Any]`, `pretrained: bool`, `is_approximate_lit_ref: bool`.
    - Owner: `Configuration` | Producer: `schema_validator` | Consumers: `Models_Core`, `Training_Core`.
12. **`TrainingConfig`:**
    - Fields: `task_type: Literal["binary", "multiclass_12"]`, `seed: int`, `imbalance_strategy: Literal["none", "class_weight", "sqrt_weight", "focal", "train_fold_smote"]`, `augmentation_policy: str`, `cv_folds: int`, `max_epochs: int`, `batch_size: int`, `optimizer: str`, `learning_rate: float`, `weight_decay: float`, `early_stopping_metric: str`, `patience: int`.
    - Owner: `Configuration` | Producer: `schema_validator` | Consumers: `Training_Core`, `Experiments_Core`.
13. **`CheckpointMetadata`:**
    - Fields: `run_id: str`, `model_id: str`, `artifact_path: str`, `best_epoch: Optional[int]`, `best_val_score: float`, `trainable_params: Optional[int]`, `total_params: Optional[int]`, `disk_size_mb: float`.
    - Owner: `Models_Core` | Producer: `Training_Core` | Consumers: `Evaluation_Core`, `RunResult`.
14. **`ModelComplexitySummary`:**
    - Fields: `model_id: str`, `total_params: int`, `trainable_params: int`, `macs: Optional[int]`, `flops: Optional[int]`, `input_shape: Tuple[int, ...]`.
    - Owner: `Models_Core` | Producer: `Models_Core.inspect_architecture` | Consumers: `Evaluation_Core`.

### `Contracts/evaluation_contracts.py` (Contracts 15–18)
15. **`PredictionRecord`:**
    - Fields: `run_id: str`, `split_role: Literal["val", "test", "cv_oof"]`, `task_type: Literal["binary", "multiclass_12"]`, `image_ids: List[str]`, `y_true: np.ndarray`, `y_pred: np.ndarray`, `y_prob: np.ndarray`, `class_names: List[str]`.
    - Owner: `Training_Core` / `Models_Core` | Producer: `classical_trainer` / `pytorch_trainer` | Consumers: `Evaluation_Core`.
16. **`EvaluationMetrics`:**
    - Fields: `task_type: str`, `split_role: str`, `macro_f1: float`, `balanced_accuracy: float`, `overall_accuracy: float`, `weighted_f1: float`, `mcc: float`, `roc_auc: Optional[float]`, `pr_auc: Optional[float]`, `top2_accuracy: Optional[float]`, `ece: Optional[float]`, `brier_score: Optional[float]`, `per_class_metrics: Dict[str, Dict[str, float]]`, `confusion_matrix: List[List[int]]`.
    - Owner: `Evaluation_Core` | Producer: `classification_metrics` | Consumers: `RunResult`, `Visualization_Core`.
17. **`StatTestResult`:**
    - Fields: `comparison_id: str`, `model_a: str`, `model_b: str`, `metric_or_test: str`, `statistic: float`, `raw_p_value: float`, `adjusted_p_value: float`, `ci_95_low: Optional[float]`, `ci_95_high: Optional[float]`, `significant_alpha_05: bool`.
    - Owner: `Evaluation_Core` | Producer: `statistical_tests` | Consumers: `Experiments_Core`, `Visualization_Core`.
18. **`RunResult`:**
    - Fields: `run_id: str`, `experiment_id: str`, `seed: int`, `split_fingerprint: str`, `config_hash: str`, `model_spec: ModelSpec`, `preproc_spec: PreprocessingSpec`, `feature_schema: Optional[FeatureSchema]`, `val_metrics: EvaluationMetrics`, `test_metrics: Optional[EvaluationMetrics]`, `runtime_profile: RuntimeProfile`, `checkpoint_meta: CheckpointMetadata`, `bootstrap_ci_95: Optional[Dict[str, Tuple[float, float, float]]]`.
    - Owner: `Experiments_Core` | Producer: `base_experiment` | Consumers: `Visualization_Core`, `UI_Core`.

### `Contracts/experiment_contracts.py` (Contracts 19–21)
19. **`ExperimentConfig`:**
    - Fields: `experiment_id: str`, `experiment_name: str`, `task_types: List[str]`, `dataset_version: str`, `split_config: Dict[str, Any]`, `preprocessing: PreprocessingSpec`, `features: Dict[str, Any]`, `reduction: Dict[str, Any]`, `models: List[ModelSpec]`, `training: TrainingConfig`, `seeds: List[int]`, `output_dir: str`, `config_hash: str`.
    - Owner: `Configuration` | Producer: `schema_validator` | Consumers: `Experiments_Core`.
20. **`RuntimeProfile`:**
    - Fields: `feature_extract_ms_per_img: float`, `preprocess_ms_per_img: float`, `train_wall_time_sec: float`, `infer_b1_ms_per_img: float`, `infer_b64_ms_per_img: float`, `device_descriptor: str`, `peak_memory_mb: float`.
    - Owner: `Evaluation_Core` | Producer: `efficiency_profiler` | Consumers: `RunResult`, `Visualization_Core`.
21. **`PipelineStatus`:**
    - Fields: `phase_id: int`, `phase_name: str`, `approved: bool`, `run_id: str`, `stage: str`, `status: Literal["locked", "planned", "running", "completed", "failed"]`, `timestamp_utc: str`, `message: str`.
    - Owner: `Utilities` | Producer: `phase_guard` / `Experiments_Core` | Consumers: `RUN.py`, `UI_Core`.
