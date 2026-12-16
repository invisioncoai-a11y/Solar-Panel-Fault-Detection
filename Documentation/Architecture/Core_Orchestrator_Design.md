# Core Orchestrator Design (`*_Core`)

**Phase:** Phase 3 Architecture Specification

---

## 1. Purpose of Core Orchestrators
Each major domain directory exposes a single facade orchestrator class (`*_Core`) so higher layers interact with stable, high-level contracts rather than internal sub-modules. No Core orchestrator contains algorithmic implementation directly; it validates inputs via `Contracts/`, coordinates sub-modules, logs structured events, and enforces phase/leakage invariants.

---

## 2. The 8 Core Orchestrators

### 2.1 `DAL_Core` (`DAL/dal_core.py`)
- **Owned Submodules:** `metadata_loader`, `duplicate_resolver`, `leakage_aware_splitter`, `preprocessing_ops`, `preprocessing_pipeline`, `dataset_providers`.
- **Public Methods:**
  - `load_raw_manifest(dataset_root) -> DatasetManifest`
  - `resolve_duplicates(manifest, near_dup_threshold=2.0) -> Tuple[List[ImageRecord], List[DuplicateGroup]]`
  - `build_or_load_splits(clean_records, groups, split_config) -> SplitManifest`
  - `verify_split_invariants(split_manifest) -> SplitIntegrityReport`
  - `build_preprocessor(preproc_spec) -> PreprocessingPipeline`
  - `get_data_provider(split_manifest, preproc_pipeline, mode='numpy'|'pytorch')`

### 2.2 `Feature_Engineering_Core` (`Feature_Engineering/feature_engineering_core.py`)
- **Owned Submodules:** `base_extractor`, `global_hist_features`, `spatial_zoning_features`, `texture_features`, `gradient_hog_features`, `thermal_blob_features`, `frequency_features`, `feature_registry`, `dimensionality_reduction`.
- **Public Methods:**
  - `list_available_feature_groups() -> FeatureCatalog`
  - `extract_features(images, image_ids, feature_spec) -> FeatureMatrix`
  - `fit_reducer(X_train, y_train, reduction_spec) -> ReductionPipelineArtifact`
  - `transform_features(X_any, reducer_artifact) -> np.ndarray`

### 2.3 `Models_Core` (`Models/models_core.py`)
- **Owned Submodules:** `base_model`, `classical/*`, `deep_learning/*`.
- **Public Methods:**
  - `list_registered_models() -> List[str]`
  - `create_model(model_spec: ModelSpec) -> BaseModel`
  - `load_checkpoint(path: Path, model_spec: ModelSpec) -> BaseModel`
  - `inspect_architecture(model: BaseModel) -> ModelComplexitySummary`

### 2.4 `Training_Core` (`Training/training_core.py`)
- **Owned Submodules:** `classical_trainer`, `pytorch_trainer`, `losses`, `augmentations`.
- **Public Methods:**
  - `train_classical_with_cv(model_spec, X_train, y_train, groups_train, train_cfg) -> ClassicalTrainOutcome`
  - `train_deep_model(model, train_loader, val_loader, train_cfg, eval_core) -> DeepTrainOutcome`
  - `compute_train_class_weights(y_train, mode='balanced'|'sqrt') -> np.ndarray`

### 2.5 `Evaluation_Core` (`Evaluation/evaluation_core.py`)
- **Owned Submodules:** `classification_metrics`, `calibration_and_errors`, `statistical_tests`, `efficiency_profiler`.
- **Public Methods:**
  - `evaluate_predictions(pred_record: PredictionRecord, task_type) -> EvaluationMetrics`
  - `audit_error_taxonomy(pred_record: PredictionRecord) -> ErrorBreakdownReport`
  - `compute_bootstrap_cis(pred_record: PredictionRecord, n_resamples=1000, seed=42) -> Dict[str, Tuple[float, float, float]]`
  - `compare_models_statistically(records_map: Dict[str, PredictionRecord]) -> List[StatTestResult]`
  - `profile_runtime(model, sample_input, preprocessing_fn=None) -> RuntimeProfile`

### 2.6 `Experiments_Core` (`Experiments/experiments_core.py`)
- **Owned Submodules:** `base_experiment`, `runner_leakage_audit`, `runner_baselines`, `runner_ablations`, `runner_deep_learning`, `runner_comparison`.
- **Public Methods:**
  - `validate_and_dispatch(exp_config: ExperimentConfig) -> List[RunResult]`
  - `list_supported_experiments() -> List[str]`

### 2.7 `Visualization_Core` (`Visualization/visualization_core.py`)
- **Owned Submodules:** `data_and_feature_plots`, `evaluation_plots`, `comparison_plots`.
- **Public Methods:**
  - `render_experiment_figures(results_dir: Path, out_dir: Path, plot_spec) -> List[Path]`
  - `render_pareto_frontier(leaderboard_df, out_path: Path) -> Path`

### 2.8 `UI_Core` (`UI/ui_core.py`) — *Strictly Optional & Decoupled*
- **Owned Submodules:** `dashboard_app`.
- **Public Methods:**
  - `launch_readonly_viewer(results_root: Path, port: int = 8501) -> None`
  - Operates purely over serialized `Results/` files; zero imports from `Training_Core` or `DAL/leakage_aware_splitter.py`.
