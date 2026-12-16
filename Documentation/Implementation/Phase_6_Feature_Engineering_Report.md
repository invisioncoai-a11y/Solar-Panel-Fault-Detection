# Phase 6 — Domain-Specific Feature Engineering Report

Status: **COMPLETED_AND_VERIFIED**  
Date: 2026-12-14  
Dataset Version: `clean_19972` (`13,965` Train / `3,005` Validation / `3,002` Locked Test)

## 1. Implemented Extractors & Canonical Feature Dimensions

| Group ID | Module | Dimensions | Description |
| --- | --- | ---: | --- |
| `F1_raw_960` | `Feature_Engineering/global_hist_features.py` | 960 | Row-major flattened `(40, 24)` native float32 intensities |
| `F2_global_stats` | `Feature_Engineering/global_hist_features.py` | 18 | Mean, std, var, MAD, IQR, range, CV, min/max, 7 percentiles, skew, kurtosis |
| `F3_hist_features` | `Feature_Engineering/global_hist_features.py` | 19 | 16-bin standardized intensity histogram + 3 relative thermal tail fractions |
| `F4_spatial_zoning` | `Feature_Engineering/spatial_zoning_features.py` | 52 | `5x3` cell grid (30), 3 column strips (9), 5 row strips (10), L-R/T-B/border diffs (3) |
| `F5_texture` | `Feature_Engineering/texture_features.py` | 56 | 16-level GLCM Haralick + anisotropy (18), uniform LBP R=1,2 (20), 4x2 Gabor + dom (18) |
| `F6_gradient_hog` | `Feature_Engineering/gradient_hog_features.py` | 208 | Sobel directional summary (10), multi-threshold edge density (6), 6-bin HOG 8x8/2x2 (192) |
| `F7_thermal_blob` | `Feature_Engineering/thermal_blob_features.py` | 26 | Relative hot/cold z-score regions, 8-connected geometry/contrast, 3x3 peak dispersion |
| `F8_frequency_optional` | `Feature_Engineering/frequency_features.py` | 32 | Top-20 2D-DCT zig-zag log-magnitudes + 12 2D-FFT radial/directional spectral descriptors |
| **`F_all_core`** | `Feature_Engineering/feature_registry.py` | **379** | `F2 + F3 + F4 + F5 + F6 + F7` |
| **`F_all_plus_freq`** | `Feature_Engineering/feature_registry.py` | **411** | `F_all_core + F8` |

## 2. Verification & Extraction Results

- **Unit Tests:** `Tests/test_phase6_features.py` (`4/4` passing), `Tests/test_evaluation_metrics.py` (`2/2` passing).
- **Real Dataset Extraction (`P1`, `F_all_plus_freq`, 411 dims):**
  - `train`: `(13965, 411)` (`6.453 ms/img`)
  - `validation`: `(3005, 411)`
  - `test`: `0` images decoded (`TestSetLock` active)
  - Cached at `dataset/processed/features/clean_19972/P1__F_all_plus_freq__train_val.npz` & `...__schema.json`.
- **Zero-Leakage Dimensionality Reduction (`FeatureReductionPipeline`):** `VarianceThreshold`, `StandardScaler`/`RobustScaler`, `CorrelationPruner`, `SelectKBest(mutual_info_classif)`, `PCA`, and `LDA` (`solver='eigen'` + `shrinkage='auto'` / `svd` fallback) strictly fitted on `train` / CV-fold-train only.
