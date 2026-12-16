# Phase 5.1 — Modular Data Preprocessing Foundation and Native Raw-Pixel Baseline Report

**Workspace:** `A:\first semester 2027\pattern recognition\project`  
**Authorized Scope:** Phases `1`, `2`, `3`, `4.1–4.9`, and **`5.1`** (`P0` Raw Baseline Foundation).  
**Locked Stages:** Phases `5.2–5.9`, Feature Engineering, ML/DL Training, Inference, and Evaluation (`5`, `6–13`) remain strictly locked.

---

## 1. Executive Summary
Phase 5.1 builds the modular preprocessing architecture under [DAL/Data_Preprocessing](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Preprocessing/__init__.py), reconciles the `P0` baseline definition with native `0–255` pixel intensity preservation (`scale=1.0`), enforces strict `TestSetLock` and training-only/CV-fold fit safeguards, integrates `PreprocessingCore` into `DALCore` and `RUN.py`, and executes `P0` across the `clean_19972` training (`13,965`) and validation (`3,005`) partitions (`16,970` authorized images total, `0` test images accessed). Every pixel value, spatial dimension (`40x24`), single-channel (`1ch`) representation, and original ground truth label is preserved identically (`MAE = 0.0`, `RMSE = 0.0`, `MaxAbsDiff = 0.0`, `exact_pixel_equality_ratio = 1.0`).

---

## 2. Existing Architecture Review & Roadmap Reconciliation
1. **`P0` Intensity Scale Reconciliation:**
   - Earlier Phase 3 specifications ([Configuration/preprocessing_pipelines.yaml](file:///a:/first%20semester%202027/pattern%20recognition/project/Configuration/preprocessing_pipelines.yaml), `Preprocessing_Design.md`, `Preprocessing_Ablation_Plan.md`) provisionally defined `P0` as `raw_float` with `scale: 255.0` (`[0, 1]`).
   - Phase 5.1 explicitly requires preserving exact `0–255` numerical pixel values (`uint8 -> float32` representation cast with zero intensity scaling) so `P0` forms a true zero-alteration raw baseline (`MAE=0.0`, `MaxAbsDiff=0.0`).
   - Reconciled [preprocessing_pipelines.yaml](file:///a:/first%20semester%202027/pattern%20recognition/project/Configuration/preprocessing_pipelines.yaml) sets `P0` to `OP-01A` (`raw_identity`) + `OP-01` (`raw_float`, `scale=1.0`, `output_dtype=float32`, `intensity_scale=0_to_255`) while keeping normalization/standardization (`P1`) deferred cleanly to locked Phase `5.2`.
2. **Incremental Subphase Decomposition:**
   - Phase 3 drafted monolithic Phase 5 files (`DAL/preprocessing_ops.py`, `DAL/preprocessing_pipeline.py`, `DAL/dataset_providers.py`) as empty placeholders. Consistent with Phase `4.1–4.9`, Phase 5 is decomposed incrementally (`5.1–5.9`) inside [DAL/Data_Preprocessing](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Preprocessing/__init__.py), keeping future algorithm subpackages (`Normalization/`, `Contrast_Enhancement/`, `Noise_Reduction/`, `Background_Correction/`, `Anomaly_Region_Extraction/`, `Resolution_Transformation/`) strictly locked via `assert_phase_approved(...)`.

---

## 3. Source Integrity & Residual Similarity Diagnostics Verification
All Phase 4.7–4.9 persisted fingerprints matched [base_config.yaml](file:///a:/first%20semester%202027/pattern%20recognition/project/Configuration/base_config.yaml) expectations prior to execution:
- `dataset_version_fingerprint`: `47c5db520d1d7281e9bb67ef2a669a7a1ce6d2ca474d6ac539164c6f2e16c2e4`
- `split_fingerprint`: `12a79961ab5d040ef357eade7e6256b9659be2faa4c9cbae7b61dd461c8e809a`
- `cv_fingerprint`: `b6fb217cfdc28e90ec24f4a7f0094f7660ecb68b57d71590d25548fe89b1abb6`
- `foundation_fingerprint`: `36ac8cce851573bfe38e369199438d1b4f5accca3c9f7ca2c7979a1651e8126b`

Cross-partition inspection of [residual_similarity_diagnostics.csv](file:///a:/first%20semester%202027/pattern%20recognition/project/dataset/processed/splits/clean_19972_group_stratified_70_15_15_seed42_v1/residual_similarity_diagnostics.csv) confirms:
- `approved_canonical_policy`: `13` total pairs -> `13` same-partition, `0` cross-partition, `0` cross-binary leaks.
- Alternative broader thresholds (`tier_2_probable_similarity`: `65/148` cross-partition; `balanced_ssim_rmse_v1`: `14/41`; `rmse_le_2_0_only`: `23/69`; `rmse_le_3_0_only`: `219/504`; `tier_3_ambiguous_within_rmse5`: `3,363/7,198`) reflect smooth/low-contrast thermal similarities across splits rather than canonical duplicates; the canonical split remains unmodified and honest about residual visual similarity.

---

## 4. Implemented Modules & Contracts

- **Contracts (`Contracts/feature_contracts.py`):** Added `PreprocessingConfig`, `OperationMetadata`, `PipelineRegistryEntry`, `FitScopeToken`, `PartitionSampleRef`, `SampleNumericalValidationRecord`, and `PreprocessingResult`.
- **Pipeline Management (`DAL/Data_Preprocessing/Pipeline_Management/`):**
  - `base_preprocessing_operation.py`: Stateless & stateful abstract contract supporting metadata, `fit()`, `transform()`, `fit_transform()`, `validate_input()`, `validate_output()`, `serialize_fitted_state()`, `get_fingerprint()`.
  - `operation_registry.py` & `pipeline_builder.py`: Executes only `P0`; locks `P1–P5` & `OP-02..OP-18`.
  - `fit_scope_guard.py`: Isolates outer `train`, `validation`, locked `test`, and per-fold CV subsets (`fold_train` vs `fold_val`), preventing outer-train reuse inside CV folds.
  - `partition_aware_loader.py`: Lazy native loader (`image_loader.load_native_image`) verifying `file_sha256` & `pixel_sha256` for `train`/`validation`, enforcing `TestSetLock` (`PermissionError` on `load("test")`), and verifying test manifest hash administratively (`0` JPEGs opened).
  - `pipeline_executor.py` & `preprocessing_artifact_repository.py`: Single-pass streaming executor and overwrite-guarded atomic persistence writer.
- **Raw Baseline (`DAL/Data_Preprocessing/Raw_Baseline/`):** `raw_identity.py` (`OP-01A`), `dtype_conversion.py` (`OP-01`, `scale=1.0`), `raw_baseline_pipeline.py` (`P0`).
- **Validation (`DAL/Data_Preprocessing/Preprocessing_Validation/`):** `input_validator.py`, `output_validator.py`, `numerical_validator.py`, `pixel_preservation_validator.py`, `preprocessing_integrity_validator.py`.
- **Orchestrator & Visualizations:** [preprocessing_core.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Preprocessing/preprocessing_core.py), `DALCore.run_preprocessing_baseline`, `RUN.py --mode preprocess-baseline`, and `VisualizationCore.render_phase5_1_baseline_visualizations`.

---

## 5. Mathematical Definition (`P0` Raw Baseline) & Pipeline Registry

For native image $I_{\text{raw}} \in \{0, \dots, 255\}^{40 \times 24}$ (`1ch`, `uint8`):

$$I_{\text{P0}}(y, x) = \operatorname{float32}\!\big(\operatorname{identity}(I_{\text{raw}}(y, x))\big) \times 1.0 \in [0.0, 255.0]^{40 \times 24}$$

| Pipeline ID | Authorized Phase | Fit Scope | Status | Ordered Steps |
| --- | :---: | --- | :---: | --- |
| `P0` | `5.1` | `stateless` | **Executable** | `OP-01A (raw_identity)` -> `OP-01 (raw_float, scale=1.0, float32)` |
| `P1` | `5.2` | `train_only` | **Locked** | `raw_float (/255.0)` -> `global_zscore` |
| `P2` | `5.4` | `stateless` | **Locked** | `raw_float` -> `bilateral` -> `per_image_zscore` |
| `P3` | `5.3` | `train_only` | **Locked** | `clahe` -> `raw_float` -> `global_zscore` |
| `P4` | `5.5` | `train_only` | **Locked** | `raw_float` -> `global_zscore` -> `tophat_bg_sub` |
| `P5_warp`, `P5_aspect_pad` | `5.7` | `stateless` | **Locked** | Resizing & RGB repeat for transfer backbones |

---

## 6. Execution Architecture

```mermaid
flowchart LR
    cfg["Configuration/base_config.yaml + preprocessing_pipelines.yaml"] --> guard["PhaseGuard (5.1 Only; 5.2+ Locked)"]
    guard --> dal["DALCore.run_preprocessing_baseline -> PreprocessingCore"]
    dal --> loader["PartitionAwareLoader (Verifies 4.7-4.9 Fingerprints + TestSetLock)"]
    loader -->|"Train (13,965) & Val (3,005) Lazy JPEGs"| p0["P0: OP-01A + OP-01 (uint8 -> float32, scale=1.0)"]
    loader -.->|"Test (3,002) Blocked (0 JPEGs Opened)"| lock["TestSetLock (Admin SHA-256 Only)"]
    p0 --> val["Input / Output / Numerical / Pixel Preservation Validators"]
    val --> viz["VisualizationCore (5 Training-Only Plots)"]
    val --> repo["Atomic Repository (11 Files + SHA-256 Fingerprint)"]
```

---

## 7. Real Dataset Execution & Numerical Preservation Results

Executed twice via `python RUN.py --mode preprocess-baseline --config Configuration/base_config.yaml`:

- **Status:** `COMPLETED_AND_VERIFIED` (`0` errors, `0` warnings)
- **Processed Samples:** `13,965` Training + `3,005` Validation = `16,970` Authorized Samples (`0` Test images accessed)
- **Shapes & Channels:** Input `{'40x24': 16970}` (`1ch`) -> Output `{'40x24': 16970}` (`1ch`)
- **Dtypes & Scale:** `uint8` -> `float32` on native `0–255` intensity scale
- **Numerical Preservation:** `max_observed_mae = 0.0`, `max_observed_rmse = 0.0`, `max_observed_abs_diff = 0.0`, `min_pixel_equality_ratio = 1.0`, `invalid_samples_count = 0`
- **Partition Intensity Stats (0–255 DN):**
  - Training (`13,406,400` px): `mean = 157.812035`, `std = 39.590117`, `min = 0.0`, `max = 255.0`
  - Validation (`2,884,800` px): `mean = 157.960448`, `std = 39.421141`, `min = 0.0`, `max = 255.0`
- **Fingerprints (Identical Run 1 vs Run 2):**
  - `pipeline_fingerprint`: `ac276bc4392958e9c5e05ed18e5a23078ca681495e0729e111a8101b5814749c`
  - `preprocessing_fingerprint`: `4d22bfe14e9df37545d099899f301d31885d539bf8f64f58e803aa4392fe14ba`
- **Runtime & Peak Traced Memory:** Run 1: `113.1137s / 113.9663 MB`; Run 2: `63.8233s / 113.9665 MB` (`python_tracemalloc_peak`)

---

## 8. Artifact Inventory (`dataset/processed/preprocessing/clean_19972/P0_raw_baseline/`)

All `11` structured manifests/reports + `5` training-only grayscale visualizations (enlarged display only; DN 0–255 scale):
`preprocessing_manifest.csv`, `train_manifest.csv`, `validation_manifest.csv`, `preprocessing_metadata.json`, `pipeline_config_snapshot.json`, `numerical_validation.csv`, `preprocessing_summary.json`, `fit_scope_validation.json`, `test_access_validation.json`, `source_artifact_fingerprints.json`, `preprocessing_fingerprint.sha256`, and `visualizations/01..05*.png`. Zero `test_manifest.csv` and zero image copies written.

---

## 9. Limitations, Outstanding Issues & Recommended Phase 5.2
- **Scientific Limitations:** Images remain uncalibrated 8-bit non-radiometric digital numbers (`24x40`) with mixed UAV/aircraft provenance; cross-flight global thermal offsets remain uncorrected in `P0`. Residual broader similarities (`tier_2`/`tier_3`) exist cleanly across splits under non-canonical thresholds.
- **Outstanding Issues:** None blocking (`52/52` automated tests pass). Notice earlier `E1`/`E3` markdown protocols reference `P0 = /255.0` — their execution plans will compare both raw `P0` (`0–255`) and Phase `5.2` scaled/standardized `P1` cleanly once Phase `5.2` is authorized.
- **Recommended Phase 5.2 Scope:** Implement **Phase 5.2 — Normalization & Standardization** (`Normalization/` implementing `OP-01` scaled `/255.0`, `OP-02` `per_image_zscore`, `OP-03` `per_image_minmax`, `OP-04` train-fitted `global_zscore` via `FitScopeGuard` outer-train + 5-fold CV fold-specific state persistence, `OP-05` `robust_iqr`, `OP-06` `percentile_clip`).
