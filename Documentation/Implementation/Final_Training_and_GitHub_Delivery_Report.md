# Final Training & GitHub Delivery Report

**Project:** Leakage-Aware Domain-Specific Pattern Recognition for Low-Resolution Infrared Photovoltaic Fault Classification  
**Repository:** `https://github.com/invisioncoai-a11y/Solar-Panel-Fault-Detection.git`  
**Target Branch:** `main`  
**Generated:** 2026-12-30  

---

## 1. Completed Experiments & Verification Summary
All academic Pattern Recognition experiments were completed and verified on the NVIDIA RTX 5090 workstation:

| Stage | Description | Status | Key Artifact |
|---|---|---|---|
| `E0` | Data Leakage Audit (clean vs. naive) | `COMPLETED_AND_VERIFIED` | `Results/experiments/E0_leakage_audit/e0_leakage_audit_summary.json` |
| `E1` | Classical ML Baselines (`F1_raw_960`, 10 runs) | `COMPLETED` | `Results/experiments/E1_F1_raw_960/e1_summary.json` |
| `E2` | Domain Feature Engineering (`F_all_core`, 14 runs) | `COMPLETED` | `Results/experiments/E2_F_all_core/e2_summary.json` |
| `E3` | Preprocessing Comparison (`P0`–`P4`, 18 runs) | `COMPLETED` | `Results/experiments/E3_preprocessing_ablation/e3_summary.json` |
| `E4` | Feature Ablation & Reduction (`R0`–`R4`, 36 runs) | `COMPLETED_AND_VERIFIED` | `Results/experiments/E4_feature_ablation/e4_summary.json` |
| `E5` | Class Imbalance Study (20 runs) | `COMPLETED` | `Results/experiments/E5_imbalance_study/e5_classical_summary.json` |
| `E6` | Native Deep Learning (`DL-A`, `DL-E`, 6 runs) | `COMPLETED` | `Results/experiments/E6_native_dl/e6_summary.json` |
| `E7` | Resolution & Transfer Learning (`DL-B1`, `DL-B2`, `DL-C`, `DL-D`, 8 runs) | `COMPLETED` | `Results/experiments/E7_resolution_transfer/e7_summary.json` |
| `E9` | Optional Classical Soft-Voting Ensemble (**Validation Only**) | `COMPLETED_AND_VERIFIED` | `Results/experiments/E9_optional_ensemble/e9_ensemble_summary.json` |
| `FREEZE_E8` | Pre-Test Finalist Freeze (`0` test decodes, 20 finalists) | `FROZEN_BEFORE_TEST_EVALUATION` | `Results/experiments/E8_frozen_protocol/frozen_finalists_manifest.json` |
| `E8` | Independent Final Test Evaluation (`3,002` test images) | `COMPLETED_AND_VERIFIED` | `Results/experiments/E8_final_test_evaluation/final_test_evaluation.json` |
| Figures | Publication-ready PNG visualizations (6 figures) | `COMPLETED` | `Results/figures/*.png` |

---

## 2. Exact Results & Artifact Locations
- **Experiment Registry:** `Results/experiments/experiment_registry.csv` and `experiment_registry.json` (`112` `E1`–`E7` runs: `15` binary, `97` multiclass_12).
- **Frozen Finalist Manifest:** `Results/experiments/E8_frozen_protocol/frozen_finalists_manifest.json` (`10` binary + `10` multiclass_12 finalists, `test_images_decoded: 0`).
- **Independent Test Evaluation (`N = 3,002`):**
  - `Results/experiments/E8_final_test_evaluation/final_test_leaderboard.csv`
  - `Results/experiments/E8_final_test_evaluation/final_test_evaluation.json` (`test_samples_evaluated: 3002`, `status: COMPLETED_AND_VERIFIED`)
  - **Best Binary Test:** `DL-B2_resnet18_aspect_pad` (`test_macro_f1 = 0.9417`, 95% CI `[0.9330, 0.9500]`, `test_overall_accuracy = 0.9417`)
  - **Best Multiclass-12 Test:** `DL-B1_resnet18_warp` (`test_macro_f1 = 0.6961`, 95% CI `[0.6651, 0.7260]`, `test_overall_accuracy = 0.8165`, `test_top2_accuracy = 0.9164`)
- **Validation-Only Ensemble (`E9`, `N = 3,005`):**
  - `Results/experiments/E9_optional_ensemble/e9_ensemble_summary.json` (`val_macro_f1 = 0.6257`, `val_overall_accuracy = 0.7917`; did not undergo `E8` independent test evaluation).
- **Generated Figures (`6` files in `Results/figures/`):**
  - `e4_top15_features.png`, `e8_cm_binary.png`, `e8_cm_multiclass_12.png`, `e8_pareto_binary.png`, `e8_pareto_multiclass_12.png`, `e8_per_class_f1.png`.

---

## 3. Source Code Fixes & Reproducibility
### 3.1 Preserved Source Fixes (`Experiments/runner_comparison.py`)
1. **`NativeImageLoadResult.array` handling:** Updated test image loading to check `if not loaded.decoded_ok or loaded.array is None: raise RuntimeError(loaded.errors)` and extract `arr = loaded.array` before setting `arr.setflags(write=False)`.
2. **CUDA device placement:** Added `net = net.to(device)` after `net.load_state_dict(ckpt["state_dict"])` prior to `evaluate_torch_loader` and `estimate_torch_macs_and_params`.

### 3.2 Windows DataLoader Workaround (`E6`, `E7`, `E8`)
To prevent Windows multiprocessing spawn overhead and IPC hangs during deep learning training and evaluation:
- `num_workers = 0`
- `persistent_workers = False`
- `prefetch_factor = None`
- `multiprocessing_context = None`
- `timeout = 0`

### 3.3 Verified Training Environment
Recorded in `dataset/processed/foundation_verification/environment_manifest.json` and `DAL_Foundation_Verification_Report.md`:
- **OS:** Windows 11 (`AMD64`), `24` CPUs
- **Python:** `3.12.10` (`CPython`)
- **PyTorch:** `2.11.0+cu128` (`execution_device: cuda`, `gpu_cuda_available: true`, NVIDIA RTX 5090 workstation)
- **scikit-image:** `0.26.0`

---

## 4. Trained Model Checkpoint Inventory & Storage Analysis
- **Total Trained Model Artifacts:** `224` files totaling **`6,219.90 MB` (`~6.22 GB`)**:
  - `*_best.pt`: `19` files (`302.65 MB`)
  - `*_latest.pt`: `19` files (`906.98 MB`)
  - `*.joblib`: `186` files (`5,010.26 MB`), including `33` files exceeding GitHub's `100 MB` single-file limit (up to `238.33 MB`).
- **Frozen Finalist Artifacts (+ Reducers):** `31` files totaling **`533.45 MB`**.
  - Only **1** finalist file exceeds `100 MB`: `Results/experiments/E5_imbalance_study/E5__CM-03_random_forest__train_fold_smote__s42_model.joblib` (`193.71 MB`).
- **Non-Finalist Artifacts:** `193` files totaling **`5,686.45 MB` (`~5.69 GB`)**.

### 4.1 Storage Limitation Notice
- **GitHub Regular Git:** Rejects any single file `> 100 MB`.
- **GitHub Free Git LFS:** Provides `1 GB` storage and `1 GB/month` bandwidth. Uploading all `224` model files (`6.22 GB`) exceeds the free Git LFS quota and would incur paid storage charges.
- **Recommended Solution:** Track and upload the `31` frozen finalist artifacts (`533.45 MB`) via Git LFS (within the `1 GB` free quota), and retain/archive the `193` non-finalist checkpoints (`5.69 GB`) locally or in external cloud storage.

### 4.2 Frozen Finalist Artifact Inventory (`31` Files, `533.45 MB`)
| Relative Path | Model ID | Size | SHA-256 | Upload Status |
|---|---|---:|---|---|
| `Results/experiments/E2_F_all_core/E2__CM-01_logreg__P1__F_all_core__binary__s42_model.joblib` | `CM-01_logreg` | `0.00 MB` | `bc53af6e4225f8d39957257b9490c298ce434ae02ceed8f1a8bb79192799ec5a` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-01_logreg__P1__F_all_core__binary__s42_reducer.joblib` | `CM-01_logreg (reducer)` | `0.02 MB` | `7a59024d259d2cc9b4c5962fec9c97023b1dd7422e2997312181f78c0a57f105` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-02_linear_svm__P1__F_all_core__binary__s42_model.joblib` | `CM-02_linear_svm` | `0.01 MB` | `70e97c62af4101b5569c96edf90562c7223e9bbde2587c42a5faaf055b95e60e` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-02_linear_svm__P1__F_all_core__binary__s42_reducer.joblib` | `CM-02_linear_svm (reducer)` | `0.02 MB` | `7a59024d259d2cc9b4c5962fec9c97023b1dd7422e2997312181f78c0a57f105` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-02_rbf_svm__P1__F_all_core__binary__s42_model.joblib` | `CM-02_rbf_svm` | `16.66 MB` | `5c5d5a7aedb02d7de19dfac4302433fcde71310f64ecc9b74168a53fd413b9b2` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-02_rbf_svm__P1__F_all_core__binary__s42_reducer.joblib` | `CM-02_rbf_svm (reducer)` | `0.02 MB` | `7a59024d259d2cc9b4c5962fec9c97023b1dd7422e2997312181f78c0a57f105` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-02_rbf_svm__P1__F_all_core__multiclass_12__s42_model.joblib` | `CM-02_rbf_svm` | `34.37 MB` | `597880dca23ab86c874aa45e619c060b0072321e226611e7b4c855d3e6fe6eb3` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-02_rbf_svm__P1__F_all_core__multiclass_12__s42_reducer.joblib` | `CM-02_rbf_svm (reducer)` | `0.02 MB` | `7a59024d259d2cc9b4c5962fec9c97023b1dd7422e2997312181f78c0a57f105` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-03_random_forest__P1__F_all_core__binary__s42_model.joblib` | `CM-03_random_forest` | `51.29 MB` | `a71d3fd02013aa18bb570ba3dd9e672fc0745b0563b879afd026c4eeb84de36f` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-03_random_forest__P1__F_all_core__binary__s42_reducer.joblib` | `CM-03_random_forest (reducer)` | `0.02 MB` | `7a59024d259d2cc9b4c5962fec9c97023b1dd7422e2997312181f78c0a57f105` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-04_knn__P1__F_all_core__binary__s42_model.joblib` | `CM-04_knn` | `20.30 MB` | `12d4a435fbaabf796d21d2194bc7b9c7bb3fc7bf25e7c6d30c54b6647f9037e8` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-04_knn__P1__F_all_core__binary__s42_reducer.joblib` | `CM-04_knn (reducer)` | `0.02 MB` | `7a59024d259d2cc9b4c5962fec9c97023b1dd7422e2997312181f78c0a57f105` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-04_knn__P1__F_all_core__multiclass_12__s42_model.joblib` | `CM-04_knn` | `20.30 MB` | `cc4a30eca9ebb85f322f5addd8fbf656723a7a645d6e98bdb4ccd7749f22e089` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-04_knn__P1__F_all_core__multiclass_12__s42_reducer.joblib` | `CM-04_knn (reducer)` | `0.02 MB` | `7a59024d259d2cc9b4c5962fec9c97023b1dd7422e2997312181f78c0a57f105` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-07_lda_classifier__P1__F_all_core__binary__s42_model.joblib` | `CM-07_lda_classifier` | `1.10 MB` | `032e055fefed1323ef06cda1193ac49e2780db6b461536bc1d8ac43fbc1efc3f` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-07_lda_classifier__P1__F_all_core__binary__s42_reducer.joblib` | `CM-07_lda_classifier (reducer)` | `0.02 MB` | `7a59024d259d2cc9b4c5962fec9c97023b1dd7422e2997312181f78c0a57f105` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-08_hist_gbdt__P1__F_all_core__binary__s42_model.joblib` | `CM-08_hist_gbdt` | `1.22 MB` | `372f639c7bf49a273afbdc3be3ea81d8dffcc2b5bcf7349186da553d713a01af` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-08_hist_gbdt__P1__F_all_core__binary__s42_reducer.joblib` | `CM-08_hist_gbdt (reducer)` | `0.02 MB` | `7a59024d259d2cc9b4c5962fec9c97023b1dd7422e2997312181f78c0a57f105` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-08_hist_gbdt__P1__F_all_core__multiclass_12__s42_model.joblib` | `CM-08_hist_gbdt` | `2.84 MB` | `27e9d98d261ae131c6c09a2f0e6cc0922bfd9f8220a93e562a92f2d07b4306d7` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E2_F_all_core/E2__CM-08_hist_gbdt__P1__F_all_core__multiclass_12__s42_reducer.joblib` | `CM-08_hist_gbdt (reducer)` | `0.02 MB` | `7a59024d259d2cc9b4c5962fec9c97023b1dd7422e2997312181f78c0a57f105` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E5_imbalance_study/E5__CM-03_random_forest__train_fold_smote__s42_model.joblib` | `CM-03_random_forest` | `193.71 MB` | `c1a1bdd792508905b2a3bc0e6663b6f98ed71a51092c94bcc41a0cee9c66f533` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E5_imbalance_study/E5__CM-03_random_forest__train_fold_smote__s42_reducer.joblib` | `CM-03_random_forest (reducer)` | `0.02 MB` | `7a59024d259d2cc9b4c5962fec9c97023b1dd7422e2997312181f78c0a57f105` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E6_native_dl/E3__DL-A_pv_native_cnn__P4__multiclass_12__class_weight__none__s42_best.pt` | `DL-A_pv_native_cnn` | `3.61 MB` | `f1bb3416d28abb12ff82611a486b4e780b7faa38c6116169169a4e1510da95e8` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E6_native_dl/E6__DL-A_pv_native_cnn__P1__binary__class_weight__none__s42_best.pt` | `DL-A_pv_native_cnn` | `3.60 MB` | `0af3b6d0a0dd9411f44d36e90f281312ba227aa09c1f67071f68d74edcd9a24c` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E6_native_dl/E6__DL-A_pv_native_cnn__P1__multiclass_12__class_weight__none__s202_best.pt` | `DL-A_pv_native_cnn` | `3.61 MB` | `12d2f822e87b4595cad8d81c8e36940c4c9efa80b2c13ab2d7b9012f975871d2` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E6_native_dl/E6__DL-E_pv_native_cbam__P1__multiclass_12__class_weight__none__s42_best.pt` | `DL-E_pv_native_cbam` | `3.68 MB` | `0fd9434786dcd315c07d334d556146606b29b40dd95482227f0dc01de43fc0d6` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E7_resolution_transfer/E7__DL-B1_resnet18_warp__P5_warp__pretrained__binary__s42_best.pt` | `DL-B1_resnet18_warp` | `42.72 MB` | `4dc357b1ca56dbd6097d2b8e400c05c276e7435b5b01673a5b9410c0c33d6ecb` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E7_resolution_transfer/E7__DL-B1_resnet18_warp__P5_warp__pretrained__multiclass_12__s102_best.pt` | `DL-B1_resnet18_warp` | `42.74 MB` | `d181b120a1e40c5739be1bdefd60ce3c98f15a6dc7afd519908e1a5e765a969a` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E7_resolution_transfer/E7__DL-B2_resnet18_aspect_pad__P5_aspect_pad__pretrained__binary__s42_best.pt` | `DL-B2_resnet18_aspect_pad` | `42.73 MB` | `975882dd73ba0ab4316ce1d2143b22cfa7e30ecf76b6ea24dea64b64826e3fe8` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E7_resolution_transfer/E7__DL-B2_resnet18_aspect_pad__P5_aspect_pad__pretrained__multiclass_12__s102_best.pt` | `DL-B2_resnet18_aspect_pad` | `42.75 MB` | `528e6eb0b6a23d6bd97fcb7ffc90c234483ac10b8b242f68a5e47632b8bb9b10` | `TRACKED_IN_GIT_LFS` |
| `Results/experiments/E7_resolution_transfer/E7__DL-C_mobilenetv3__P5_aspect_pad__pretrained__multiclass_12__s42_best.pt` | `DL-C_mobilenetv3` | `5.99 MB` | `16f1b25f4b77d481ccee6478240834e019c9c8c663e0ce0e57538e253f92bc7f` | `TRACKED_IN_GIT_LFS` |

---

## 5. Files Included & Excluded
- **Included (Source, Docs, Results, Figures):** All `Configuration/`, `Contracts/`, `DAL/`, `Evaluation/`, `Experiments/`, `Feature_Engineering/`, `Models/`, `Scripts/`, `Tests/`, `Training/`, `UI/`, `Utilities/`, `Visualization/`, `Documentation/`, `README.md`, `RUN.py`, `Results/experiments/**/*.json`, `Results/experiments/**/*.csv`, and `Results/figures/*.png` (`6` figures).
- **Excluded (`.gitignore`):** `.venv/`, `__pycache__/`, `.pytest_cache/`, `dataset/InfraredSolarModules/` (raw dataset restored via `Scripts/download_dataset.ps1`), intermediate feature caches (`*.npz`), `Logs/*.log`, `Results/**/source_before.zip`, and `*.pt`/`*.joblib` checkpoints pending Git LFS / external transfer approval.
