# Phase 5.8 — Preprocessing Pipeline Integration Report

Status: **COMPLETED_AND_VERIFIED**  
Date: 2026-12-14  
Dataset Version: `clean_19972` (`13,965` Train / `3,005` Validation / `3,002` Locked Test)

## 1. Objective & Architectural Integration

Phase 5.8 integrates the independent verified Phase 5.1–5.7 preprocessing operators into composable, leakage-safe multi-stage pipelines (`INT_P1..INT_P6`) executed via `RUN.py --mode integrate-preprocessing -> DALCore.run_pipeline_integration -> PreprocessingCore.execute_pipeline_integration -> PipelineIntegrationService`, without altering any frozen Phase 5.1–5.7 artifact bundles, fingerprints, or `Configuration/preprocessing_pipelines.yaml` definitions.

New modules and artifacts:
- `Configuration/integrated_pipelines.yaml` (declarative registry + `P0..P5_aspect_pad` aliases)
- `DAL/Data_Preprocessing/Pipeline_Integration/composed_pipeline.py` (`ComposedPreprocessingPipeline`, `FitScopeToken` enforcement, state serialization)
- `DAL/Data_Preprocessing/Pipeline_Integration/integration_service.py` (`PipelineIntegrationService`)
- `DAL/preprocessing_ops.py` & `DAL/preprocessing_pipeline.py` (Phase 3 facade exports)
- `Visualization/integration_plots.py` (`01_integrated_pipelines_gallery.png`, `02_integrated_statistics_and_runtime.png`)
- `Tests/test_phase5_8_and_5_9_integration.py`

## 2. Integrated Pipeline Results (16,970 Authorized Images; Test Access = 0)

| Pipeline ID | Alias | Shape | Channels | Fit Scope | Fitted States | Train Mean / Std | Val Mean / Std | Runtime (s) |
| --- | --- | --- | ---: | --- | ---: | --- | --- | ---: |
| `INT_P1_global_zscore_v1` | `P1` | `40x24` | 1 | `train_only` | 6 | `0.0 / 1.0` | `0.003749 / 0.995732` | 6.1683 |
| `INT_P2_bilateral_rel_zscore_v1` | `P2` | `40x24` | 1 | `stateless` | 0 | `0.0 / 1.0` | `0.0 / 1.0` | 18.4748 |
| `INT_P3_clahe_global_zscore_v1` | `P3` | `40x24` | 1 | `train_only` | 6 | `0.0 / 1.0` | `0.001221 / 0.994496` | 80.0950 |
| `INT_P4_dual_zscore_bg_v1` | `P4` | `2x40x24` | 2 | `train_only` | 6 | `0.0 / 1.0` | `0.001874 / 0.998516` | 37.4126 |
| `INT_P5_warp224_zscore_v1` | `P5_warp` | `224x224` | 1 | `train_only` | 6 | `0.000004 / 0.995904` | `0.003754 / 0.991609` | 17.8978 |
| `INT_P6_pad224_zscore_v1` | `P5_aspect_pad` | `224x224` | 1 | `train_only` | 6 | `0.000009 / 0.770274` | `0.002251 / 0.766954` | 18.9367 |

- **Total Image Transformations Executed:** `101,820` (`6 x 16,970`)
- **Fitted States Persisted:** `30` (`5` stateful pipelines x [`outer_train` + `5` CV folds]) under `dataset/processed/preprocessing/clean_19972/pipeline_integration/states/`
- **Comparison Fingerprint:** `70567c1c34dd85405dfc664ee701ca665d9e8f097a062f700bd61f101c0504de`
- **Test Images Accessed:** `0` (`TestSetLock` active; `43` upstream Phase 5.1–5.7 bundles verified prior to execution)
