# Approved Repository Directory Structure

Current incremental scope (December 6, 2026): native preprocessing through Phase 5.4.
`Noise_Reduction/` contains mean, Gaussian, median, bilateral, Wiener and NLM operations,
their typed configuration, diagnostics, synthetic validation, repository adapter and service.
`Pipeline_Management/noise_pipeline_builder.py` extends the shared registry without changing
the builder/executor files hashed by existing contrast bundles. The existing executor is reused.
`Visualization/noise_reduction_plots.py` supplies sixteen separated training/synthetic figures.
Historical structure comments below remain a record of the original architecture.

**Project Root:** `A:\first semester 2027\pattern recognition\project`

```text
project/
├── RUN.py                                 # Single unified CLI dispatcher (Phase-locked in Phase 3)
├── README.md                              # Project overview, research direction, and phase governance
├── requirements.txt                       # Core reproducible dependencies (pip / venv specification)
├── .gitignore                             # Excludes dataset binaries, caches, model weights, logs
│
├── dataset/                               # PRESERVED READ-ONLY (Phases 1 & 3 locked)
│   ├── InfraredSolarModules/
│   │   ├── 2020-02-14_InfraredSolarModules.zip
│   │   └── extracted/                     # Original 20,000 images + module_metadata.json (untouched)
│   ├── inspection_reports/                # Phase 1 validated reports
│   └── processed/                         # Phase 4+ output dir ONLY (empty .gitkeep in Phase 3)
│
├── research/
│   ├── literature_review/                 # Phase 2 completed reports (untouched)
│   ├── methodology/                       # Phase 3: 13 design & methodology files
│   └── experimental_protocol/             # Phase 3: 10 protocol & statistical plan files
│
├── Documentation/
│   ├── Architecture/                      # Phase 3: 14 architecture, contract, roadmap & ADR files
│   └── Phase_3_Comprehensive_Technical_Report.md
│
├── Configuration/                         # Schema-validated YAML/JSON configs & experiment templates
│   ├── __init__.py
│   ├── schema_validator.py
│   ├── base_config.yaml
│   ├── dataset_clean_19972.yaml
│   ├── preprocessing_pipelines.yaml
│   ├── feature_sets.yaml
│   ├── classical_models.yaml
│   ├── dl_models.yaml
│   └── experiments/                       # Per-experiment YAML templates (E0..E9)
│       ├── e0_leakage_audit.yaml
│       ├── e1_raw_baselines.yaml
│       ├── e2_domain_baselines.yaml
│       ├── e3_preprocessing_ablation.yaml
│       ├── e4_feature_ablation.yaml
│       ├── e5_imbalance_study.yaml
│       ├── e6_native_dl.yaml
│       ├── e7_resolution_transfer.yaml
│       ├── e8_unified_comparison.yaml
│       └── e9_optional_ensemble.yaml
│
├── Contracts/                             # Typed Python dataclasses & structural interfaces
│   ├── __init__.py
│   ├── dataset_contracts.py               # ImageRecord, DatasetManifest, DuplicateGroup, SplitManifest
│   ├── feature_contracts.py               # FeatureSchema, FeatureMatrix, ReductionPipelineArtifact
│   ├── model_contracts.py                 # ModelSpec, TrainingConfig, CheckpointMetadata
│   ├── evaluation_contracts.py            # PredictionRecord, EvaluationMetrics, StatTestResult, RunResult
│   └── experiment_contracts.py            # ExperimentConfig, RuntimeProfile, PipelineStatus
│
├── Utilities/                             # Pure cross-cutting technical helpers
│   ├── __init__.py
│   ├── reproducibility.py                 # Deterministic seed locks
│   ├── logging_utils.py                   # Structured file + console logger
│   ├── hashing.py                         # SHA-256 dataset/split/config fingerprinting
│   ├── io_utils.py                        # Safe JSON/YAML/CSV/Parquet IO helpers
│   └── phase_guard.py                     # Enforces phase approval boundaries
│
├── DAL/                                   # Layer 1: Data Access, Integrity, Splitting & Preprocessing
│   ├── __init__.py
│   ├── dal_core.py                        # DALCore orchestrator (Phases 4.1-4.9 & 5.1 active; 5.2+ locked)
│   ├── Data_Acquisition/                  # Phase 4.1: Local dataset discovery & integrity verification
│   │   ├── __init__.py
│   │   ├── path_resolver.py               # Resolves local dataset paths via pathlib
│   │   ├── local_dataset_discovery.py     # Verifies local root existence without download
│   │   ├── archive_discovery.py           # Verifies archive readability and byte size
│   │   ├── extracted_dataset_discovery.py # Locates extracted images/ & module_metadata.json
│   │   ├── structure_verifier.py          # Non-destructive readability & read-only checks
│   │   ├── checksum_verifier.py           # Streaming SHA-256 checksum verifier
│   │   └── acquisition_status_reporter.py # Coordinates acquisition & formats CLI summary
│   ├── Dataset_Loading/                   # Phase 4.2: Metadata ingestion & immutable manifest (original_20000)
│   │   ├── __init__.py
│   │   ├── metadata_loader.py             # Safe JSON load, duplicate-key & archive-member verification
│   │   ├── annotation_parser.py           # Schema, required field & taxonomy parser
│   │   ├── image_path_resolver.py         # Traversal-safe relative image path resolver
│   │   ├── image_loader.py                # Native single-channel (40, 24) uint8 read-only loader
│   │   ├── image_property_inspector.py    # Pixel/file inspection & SHA-256 calculation
│   │   ├── annotation_mapper.py           # 1-to-1 annotation-to-image alignment & orphan check
│   │   ├── label_encoder.py               # Immutable 12-class (0-11) & binary (0/1) encoder
│   │   ├── sample_builder.py              # Canonical immutable DatasetSampleRecord builder
│   │   ├── manifest_builder.py            # ImmutableDatasetManifest & deterministic fingerprint
│   │   ├── manifest_repository.py         # Atomic 8-artifact persistence & overwrite guard
│   │   └── loading_status_reporter.py     # Orchestrates Phase 4.2 & formats CLI summary
│   ├── Dataset_Inspection_and_Validation/ # Phase 4.3: Validation, stats, ordering & EDA integration
│   │   ├── __init__.py
│   │   ├── manifest_validator.py          # Immutable original_20000 bundle integrity verifier
│   │   ├── dataset_structure_inspector.py # File sizes, formats, resolutions & storage stats
│   │   ├── annotation_quality_inspector.py # Taxonomy, completeness & label encoding check
│   │   ├── image_quality_inspector.py     # Non-destructive quality flags & JPEG blockiness
│   │   ├── pixel_statistics_inspector.py  # Pooled, binary, per-class & per-image stats
│   │   ├── class_distribution_analyzer.py # 12-class & binary count/share verification
│   │   ├── class_imbalance_analyzer.py    # Imbalance ratios & Shannon entropy calculation
│   │   ├── spatial_intensity_analyzer.py  # Native (40, 24) mean/std maps & directional profiles
│   │   ├── dataset_ordering_inspector.py  # Contiguous ID block & sequential leakage risk check
│   │   ├── quality_issue_registry.py      # Structured errors/warnings/limitations registry
│   │   ├── dataset_quality_reporter.py    # Atomic persistence of inspection artifacts & MD report
│   │   └── inspection_service.py          # Orchestrates Phase 4.3 & formats CLI summary
│   ├── Data_Cleaning/                     # Phase 4.4-4.6: Duplicate audits & grouping
│   │   ├── __init__.py
│   │   ├── Exact_Duplicate_Detection/     # Phase 4.4: Read-only exact duplicate & conflict audit
│   │   │   ├── __init__.py
│   │   │   ├── binary_duplicate_detector.py   # O(N) file_sha256 grouping
│   │   │   ├── pixel_duplicate_detector.py    # O(N) shape/dtype/pixel_sha256 grouping
│   │   │   ├── exact_match_verifier.py        # Byte-for-byte & np.array_equal check
│   │   │   ├── duplicate_group_builder.py     # Union-Find unified groups & pair counts
│   │   │   ├── duplicate_label_analyzer.py    # Cat A/B/C analysis & 12x12 conflict matrix
│   │   │   ├── duplicate_risk_analyzer.py     # Pre-split leakage & supervision risk report
│   │   │   ├── duplicate_policy_preview.py    # Non-executable shared vs binary-alt preview
│   │   │   ├── duplicate_reporter.py          # Atomic persistence of 18 audit artifacts
│   │   │   └── exact_duplicate_service.py     # Orchestrates Phase 4.4 & CLI summary
│   │   ├── Label_Conflict_Handling/       # Phase 4.5: Deterministic resolution & conflict quarantine
│   │   │   ├── __init__.py
│   │   │   ├── duplicate_audit_validator.py   # Validates Phase 4.2 manifest & 4.4 audit inputs
│   │   │   ├── representative_selector.py     # Lowest numeric original_image_id selector
│   │   │   ├── same_class_duplicate_resolver.py # Cat A representative retention & exclusions
│   │   │   ├── cross_class_conflict_handler.py  # Cat B multiclass conflict quarantine
│   │   │   ├── cross_binary_conflict_handler.py # Cat C binary conflict quarantine
│   │   │   ├── ambiguity_registry.py          # Unresolved label-conflict provenance builder
│   │   │   ├── retention_decision_builder.py  # Complete 20,000-row retention decision builder
│   │   │   ├── exclusion_manifest_builder.py  # Combined exclusion list & Markdown summary
│   │   │   ├── class_distribution_reconciler.py # 12-class & binary count reconciliation
│   │   │   ├── cleaning_policy_validator.py   # 14-invariant policy & 0-duplicate checker
│   │   │   ├── resolution_reporter.py         # Overwrite guard & 14-artifact atomic writer
│   │   │   └── resolution_service.py          # Orchestrates Phase 4.5 & CLI summary
│   │   └── Near_Duplicate_Detection/      # Phase 4.6: Multi-signal near-dup & group audit
│   │       ├── __init__.py
│   │       ├── resolution_manifest_validator.py # Verifies Phases 4.1-4.5 manifests & policy FP
│   │       ├── similarity_config_validator.py   # Geometry, SSIM window & policy checks
│   │       ├── native_image_cache.py            # Single-pass (N,40,24) uint8 grayscale cache
│   │       ├── candidate_pair_discovery.py      # Exhaustive blocked float64 + int64 scan
│   │       ├── pixel_distance_metrics.py        # Safe int64 RMSE, MAE, MaxAbsDiff, ratios
│   │       ├── structural_similarity_metrics.py # Pure NumPy/SciPy SSIM & NCC
│   │       ├── perceptual_hash_metrics.py       # Audit-only 64-bit aHash, dHash & pHash
│   │       ├── transformation_similarity_analyzer.py # Isolated flips/rot180/offset/1px check
│   │       ├── similarity_pair_verifier.py      # Multi-signal verification & Tier 1-4 tags
│   │       ├── similarity_conflict_analyzer.py  # Cross-class & cross-binary conflict report
│   │       ├── threshold_sensitivity_analyzer.py # RMSE/SSIM/hash sweeps & policy comparison
│   │       ├── similarity_graph_builder.py      # Deterministic undirected similarity edges
│   │       ├── connected_component_grouper.py   # Union-Find groups, chaining, bridges & minority impact
│   │       ├── group_consistency_validator.py   # 13-invariant consistency validation
│   │       ├── near_duplicate_reporter.py       # 28-artifact atomic writer & alt policies
│   │       └── near_duplicate_service.py        # Orchestrates Phase 4.6 & CLI summary
│   ├── Dataset_Versioning/                # Phase 4.7: Immutable clean_19972 manifests & registry
│   │   ├── __init__.py
│   │   ├── source_artifact_validator.py   # Validates Phases 4.1-4.6 inputs & SSIM math
│   │   ├── eligibility_resolver.py        # Reconciles Phase 4.5 retained vs excluded pools
│   │   ├── similarity_group_integrator.py # Attaches primary similarity groups & edges
│   │   ├── clean_manifest_builder.py      # Builds deterministic CleanSampleRecord manifest
│   │   ├── exclusion_lineage_builder.py   # Builds 28-sample audit exclusion lineage
│   │   ├── version_fingerprint.py         # Canonical dataset_version_fingerprint SHA-256
│   │   ├── dataset_version_validator.py   # Proves 0 dupes, unchanged labels & 0 image copies
│   │   ├── dataset_version_repository.py  # Atomic 16-artifact writer + overwrite guard
│   │   ├── dataset_version_registry.py    # Updates dataset_version_registry.json
│   │   └── versioning_service.py          # Phase 4.7 service & console summary
│   ├── Data_Splitting/                    # Phase 4.8: Leakage-aware 70/15/15 split & Train CV
│   │   ├── __init__.py
│   │   ├── dataset_split_config.py        # Validates split ratios, seed, tolerance & locks
│   │   ├── group_assignment_loader.py     # Loads clean_19972 groups & accepted edges
│   │   ├── class_target_calculator.py     # Largest-remainder per-class & global targets
│   │   ├── stratified_group_splitter.py   # Marginal L2-delta atomic group allocation
│   │   ├── split_assignment_builder.py    # Deterministic partition manifest construction
│   │   ├── split_distribution_analyzer.py # Audited class, binary & group split balance
│   │   ├── cross_validation_splitter.py   # Train-only 5-fold StratifiedGroupKFold
│   │   ├── split_leakage_validator.py     # 14 zero-leakage checks + residual diagnostics
│   │   ├── test_set_guard.py              # Immutable TestSetLock & runtime enforcement
│   │   ├── split_fingerprint.py           # Canonical split_fingerprint & cv_fingerprint
│   │   ├── split_repository.py            # Atomic 19 top-level + CV fold writer
│   │   └── splitting_service.py           # Phase 4.8 orchestrator & plot dispatch
│   ├── Foundation_Verification/           # Phase 4.9: End-to-end DAL foundation audit
│   │   ├── __init__.py
│   │   ├── environment_inspector.py       # Python/OS/CPU/library determinism manifest
│   │   └── foundation_audit_service.py    # Audits Phases 4.1-4.8 & writes 13 reports
│   ├── Data_Preprocessing/                # Phases 5.1-5.3 active; 5.4+ and combined pipelines locked
│   │   ├── __init__.py
│   │   ├── preprocessing_core.py          # PreprocessingCore orchestrator & summary formatter
│   │   ├── Raw_Baseline/                  # Phase 5.1 P0 raw-pixel identity & float32 cast
│   │   ├── Pipeline_Management/           # Registry, builder, executor, loader, FitScopeGuard, repo
│   │   ├── Preprocessing_Validation/      # Input, output, numerical & pixel preservation validators
│   │   ├── Normalization/                 # Phase 5.2: seven independent arms, 18 training/CV states
│   │   ├── Contrast_Enhancement/          # Phase 5.3: four stateless families, nine independent arms
│   │   │   ├── histogram_equalization.py  # OP-07: CDF-min uint8 equalization, float32 /255 output
│   │   │   ├── clahe.py                   # OP-08: small-grid CLAHE; tile counts and pixel geometry
│   │   │   ├── gamma_correction.py        # OP-09: float64 power, one float32 cast
│   │   │   ├── local_contrast_normalization.py # OP-09L: reflected local population moments
│   │   │   ├── contrast_configuration.py  # Authorized IDs and strict contrast configuration
│   │   │   ├── contrast_validator.py      # Existing native validators plus operation-specific bounds
│   │   │   ├── contrast_metrics.py        # Aggregate training contrast diagnostics
│   │   │   ├── contrast_information_analysis.py # Training rank/profile/pattern diagnostics
│   │   │   ├── contrast_artifact_repository.py # Atomic manifests, fingerprints and verified reuse
│   │   │   ├── contrast_reporter.py        # Seven comparison CSVs and integrity/report artifacts
│   │   │   └── contrast_service.py         # Invoked by existing PreprocessingCore and DALCore
│   │   ├── Noise_Reduction/               # Locked placeholder (Phase 5.4)
│   │   ├── Background_Correction/         # Locked placeholder (Phase 5.5)
│   │   ├── Anomaly_Region_Extraction/     # Locked placeholder (Phase 5.6)
│   │   └── Resolution_Transformation/     # Locked placeholder (Phase 5.7)
│   ├── metadata_loader.py                 # Phase 3 root placeholder (superseded by Dataset_Loading/metadata_loader.py)
│   ├── duplicate_resolver.py              # Resolves exact & near-duplicate graph
│   ├── leakage_aware_splitter.py          # Constrained 70/15/15 & train-only 5-fold SGKF
│   ├── preprocessing_ops.py               # OP-01..OP-18 mathematical operators
│   ├── preprocessing_pipeline.py          # Train-fit / Val-Test-apply pipeline composer
│   └── dataset_providers.py               # NumPy tabular & PyTorch Dataset/DataLoader builders
│
├── Feature_Engineering/                   # Layer 2: Domain PV Feature Extraction & Reduction
│   ├── __init__.py
│   ├── feature_engineering_core.py        # Feature_Engineering_Core orchestrator
│   ├── base_extractor.py                  # BaseFeatureExtractor interface
│   ├── global_hist_features.py            # F2 Global stats & F3 Histogram descriptors
│   ├── spatial_zoning_features.py         # F4 PV grid, strips & asymmetry features
│   ├── texture_features.py                # F5 GLCM, LBP & Gabor descriptors
│   ├── gradient_hog_features.py           # F6 Sobel, edges & compact HOG
│   ├── thermal_blob_features.py           # F7 Model-independent relative anomaly blob descriptors
│   ├── frequency_features.py              # F8 Optional 2D DCT / FFT descriptors
│   ├── feature_registry.py                # Named catalog & schema validator
│   └── dimensionality_reduction.py        # VarThresh, Scaler, CorrPruner, MI, PCA, LDA
│
├── Models/                                # Layer 3: Classical & Deep Neural Model Wrappers
│   ├── __init__.py
│   ├── models_core.py                     # Models_Core factory & registry
│   ├── base_model.py                      # Unified BaseModel contract
│   ├── classical/
│   │   ├── __init__.py
│   │   ├── classical_wrappers.py          # CM-01..CM-09 uniform wrappers
│   │   └── ensemble_wrappers.py           # CM-10 optional soft-voting ensemble
│   └── deep_learning/
│       ├── __init__.py
│       ├── native_pv_cnn.py               # DL-A PVNativeCNN & DL-E PVNativeCBAMCNN
│       ├── transfer_backbones.py          # DL-B ResNet-18 (warp/pad) & DL-C MobileNetV3/EffNet
│       └── literature_approx.py           # DL-D Paper-inspired SolarAttnNet_Approx / SlantNet notes
│
├── Training/                              # Layer 4: CV Engine, Classical Fitters & PyTorch Trainer
│   ├── __init__.py
│   ├── training_core.py                   # Training_Core orchestrator
│   ├── classical_trainer.py               # 5-fold SGKF CV & Train-only SMOTE/weights trainer
│   ├── pytorch_trainer.py                 # Seed-locked AdamW trainer with Val Macro-F1 early stop
│   ├── losses.py                          # Weighted CE & Balanced Focal Loss
│   └── augmentations.py                   # Train-only safe geometric/noise transforms
│
├── Evaluation/                            # Layer 5: Standardized Metrics, Stats & Profiling
│   ├── __init__.py
│   ├── evaluation_core.py                 # Evaluation_Core orchestrator
│   ├── classification_metrics.py          # Task A & Task B metrics + 12x12 confusion matrices
│   ├── calibration_and_errors.py          # ECE, Brier, FN/FA/inter-fault audit
│   ├── statistical_tests.py               # 1000x Bootstrap CIs, McNemar, Holm-Bonferroni
│   └── efficiency_profiler.py             # Params, FLOPs, batch-1 & batch-64 latency profiler
│
├── Experiments/                           # Layer 6: Experiment Runners (E0..E9)
│   ├── __init__.py
│   ├── experiments_core.py                # Experiments_Core dispatcher
│   ├── base_experiment.py                 # Shared lifecycle & reproducibility hook
│   ├── runner_leakage_audit.py            # E0 runner
│   ├── runner_baselines.py                # E1 & E2 runners
│   ├── runner_ablations.py                # E3, E4 & E5 runners
│   ├── runner_deep_learning.py            # E6 & E7 runners
│   └── runner_comparison.py               # E8 & optional E9 runners
│
├── Visualization/                         # Layer 7: Publication Figures & Diagnostic Plots
│   ├── __init__.py
│   ├── visualization_core.py              # VisualizationCore (Phases 4.3-4.8 & 5.1 active; Phase 10 eval locked)
│   ├── data_and_feature_plots.py          # Phases 4.3-4.8 & 5.1 EDA/audit/splitting/baseline plots
│   ├── evaluation_plots.py                # Confusion matrices, ROC/PR, training curves
│   └── comparison_plots.py                # Pareto Macro-F1 vs FLOPs/Latency & ablation bars
│
├── UI/                                    # Layer 8: Strictly Decoupled Presentation Viewer (Optional)
│   ├── __init__.py
│   ├── ui_core.py                         # UI_Core controller
│   └── dashboard_app.py                   # Read-only Streamlit/local artifact viewer
│
├── Tests/                                 # Automated Verification Suite
│   ├── __init__.py
│   ├── test_architecture_contracts.py     # Contract & phase-guard smoke tests
│   ├── test_dal_leakage_invariants.py     # Phase 4 split & duplicate disjointness specs
│   ├── test_preprocessing_and_features.py # Phase 5 determinism & zero-variance specs
│   ├── test_models_and_training.py        # Phase 6/8 shape & fit-only-train specs
│   ├── test_phase4_5_resolution.py        # Phase 4.5 resolution, quarantine & invariant suite
│   ├── test_phase4_6_near_duplicates.py   # Phase 4.6 near-dup metrics, graph & invariant suite
│   ├── test_phase4_7_versioning.py        # Phase 4.7 dataset versioning & overwrite tests
│   ├── test_phase4_8_splitting.py         # Phase 4.8 split, train CV & TestSetLock tests
│   ├── test_phase4_9_foundation.py        # Phase 4.9 full DAL foundation tests
│   ├── test_phase5_1_preprocessing.py     # Phase 5.1 P0 baseline, safeguards & CLI tests
│   └── test_evaluation_metrics.py         # Phase 6/9 metric & stat test specs
│
├── Results/                               # Phase 4+ Experiment Outputs (empty .gitkeep in Phase 3)
└── Logs/                                  # Execution & Audit Logs (empty .gitkeep in Phase 3)
```
