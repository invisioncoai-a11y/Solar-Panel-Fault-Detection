# Leakage-Aware Domain-Specific Pattern Recognition for Low-Resolution Infrared Photovoltaic Fault Classification

**Institution:** Yarmouk University — MSc Pattern Recognition Project  
**Topic:** Fault Detection in Solar Panels from UAV Images  
**Benchmark Dataset:** `InfraredSolarModules` (Raptor Maps, MIT License)  
**Project Status:** `COMPLETED_AND_VERIFIED` — All experiments (`E0`–`E7`, `E9`), finalist freeze (`FREEZE_E8`), independent test evaluation (`E8`, `N = 3,002`), and 6 publication figures completed on the NVIDIA RTX 5090 workstation (`CUDA`, PyTorch `2.11.0+cu128`, Python `3.12.10`).

---

## 1. Project Overview
This repository implements a leakage-controlled, end-to-end pattern recognition pipeline for classifying photovoltaic (PV) module anomalies in low-resolution (`24×40`) grayscale UAV infrared thermography images across both:
- **Task A (`binary`):** Normal (`No-Anomaly`) vs. Fault (`Anomaly`)
- **Task B (`multiclass_12`):** 12-class fault taxonomy (`Cell`, `Cell-Multi`, `Cracking`, `Hot-Spot`, `Hot-Spot-Multi`, `Shadowing`, `Diode`, `Diode-Multi`, `Vegetation`, `Soiling`, `Offline-Module`, `No-Anomaly`)

---

## 2. Dataset, Cleaning & Split Statistics (`clean_19972`)
- **Original Archive:** `dataset/InfraredSolarModules/2020-02-14_InfraredSolarModules.zip` (`14.78 MB`, SHA-256 `b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e`, 20,000 grayscale `24×40` non-radiometric JPEG images, 12 classes; restored via `.\Scripts\download_dataset.ps1`).
- **Cleaned Version (`clean_19972`):** Excludes 16 redundant same-class exact duplicate copies + 12 conflicting multiclass duplicate images (`20,000 → 19,972`), and groups near-duplicates (`19,959` similarity components; fingerprint `47c5db520d1d7281e9bb67ef2a669a7a1ce6d2ca474d6ac539164c6f2e16c2e4`).
- **Canonical Group-Stratified Split (`70/15/15`, seed=42):**
  - **Training:** `13,965` samples (with 5 training-only `StratifiedGroupKFold` CV folds)
  - **Validation:** `3,005` samples
  - **Independent Test (`E8`):** `3,002` samples

---

## 3. Experimental Methodology (`E0`–`E9` & `FREEZE_E8`)
1. **`E0` — Data Leakage Audit:** Compares naive vs. group-stratified splits to quantify duplicate leakage.
2. **`E1` — Classical Raw-Pixel Baselines:** Evaluates classical models on `F1_raw_960` (`960` dims) with `P1`.
3. **`E2` — Domain Feature Engineering:** Evaluates 7 classical families on `F_all_core` (`379` engineered domain features).
4. **`E3` — Preprocessing Comparison:** Compares integrated preprocessing pipelines (`P0_unit`, `P1`, `P2`, `P3`, `P4`) across classical and native DL models.
5. **`E4` — Feature Ablation & Dimensionality Reduction:** Evaluates single-group, leave-one-group-out (LOGO), and dimensionality reduction (`R0`–`R4`) studies (`36` runs).
6. **`E5` — Class Imbalance Study:** Evaluates class weighting, focal loss, and train-fold SMOTE (`20` runs).
7. **`E6` — Native Deep Learning:** Evaluates `DL-A_pv_native_cnn` (`1×40×24`, `935,010`–`936,300` params) and `DL-E_pv_native_cbam` (`951,284` params).
8. **`E7` — Resolution & Transfer Learning:** Evaluates `DL-B1_resnet18_warp`, `DL-B2_resnet18_aspect_pad`, `DL-C_mobilenetv3`, and `DL-D_solar_attn_approx` at `3×224×224`.
9. **`E9` — Optional Classical Soft-Voting Ensemble:** Validation-only soft-voting blend of top-3 classical `F_all_core` models (`CM-02_rbf_svm`, `CM-04_knn`, `CM-08_hist_gbdt`).
10. **`FREEZE_E8` — Finalist Selection:** Freezes top-10 binary and top-10 multiclass finalists strictly on `val_macro_f1` with `0` test image decodes (`Results/experiments/E8_frozen_protocol/frozen_finalists_manifest.json`).
11. **`E8` — Independent Final Test Evaluation:** Single-pass evaluation of all 20 frozen finalists on the `3,002` held-out test images (`Results/experiments/E8_final_test_evaluation/`).

---

## 4. Experimental Results

> **Important Distinction:** Validation results (`N = 3,005`) were used for model development, ablation, and `FREEZE_E8` selection. Independent Test results (`N = 3,002`) reflect a single locked evaluation pass (`E8`). **`E9` was evaluated on Validation only** and did not undergo independent test evaluation.

### 4.1 Validation Results Summary (`N = 3,005`, `E0`–`E7` & `E9`)
| Stage | Task | Runs | Best Model / Config (Validation) | `val_macro_f1` | `val_overall_accuracy` |
|---|---|---|---|---:|---:|
| `E1` | `binary` | 5 | `CM-03_random_forest` (`P1`, `F1_raw_960`) | `0.7931` | `0.7947` |
| `E1` | `multiclass_12` | 5 | `CM-03_random_forest` (`P1`, `F1_raw_960`) | `0.3840` | `0.6150` |
| `E2` | `binary` | 7 | `CM-02_rbf_svm` (`P1`, `F_all_core`) | `0.9258` | `0.9258` |
| `E2` | `multiclass_12` | 7 | `CM-02_rbf_svm` (`P1`, `F_all_core`) | `0.6216` | `0.7867` |
| `E3` | `multiclass_12` | 18 | `DL-A_pv_native_cnn` (`P4`, `native_2x40x24`) | `0.6532` | `0.8013` |
| `E4` | `multiclass_12` | 36 | `CM-02_rbf_svm` (`P1`, `F_all_core`) | `0.6209` | `0.7947` |
| `E5` | `multiclass_12` | 20 | `DL-A_pv_native_cnn` (`P1`, `native_1x40x24`) | `0.6584` | `0.8140` |
| `E6` | `binary` | 1 | `DL-A_pv_native_cnn` (`P1`, `native_1x40x24`) | `0.9467` | `0.9468` |
| `E6` | `multiclass_12` | 5 | `DL-A_pv_native_cnn` (`P1`, `native_1x40x24`) | `0.6652` | `0.8067` |
| `E7` | `binary` | 2 | `DL-B2_resnet18_aspect_pad` (`P5_aspect_pad`, `3x224x224`) | `0.9461` | `0.9461` |
| `E7` | `multiclass_12` | 6 | `DL-B1_resnet18_warp` (`P5_warp`, `3x224x224`) | `0.6596` | `0.8077` |
| `E9` | `multiclass_12` | 1 | Soft-Vote (`RBF-SVM` + `KNN` + `HistGBDT`) — **Validation Only** | `0.6257` | `0.7917` |

### 4.2 Independent Test Results (`E8`, `N = 3,002`)
Source: `Results/experiments/E8_final_test_evaluation/final_test_leaderboard.csv`

#### Top Binary Finalists (`test_samples_evaluated = 3,002`)
| Rank | Run ID | `test_macro_f1` (95% CI) | `test_overall_accuracy` | `test_roc_auc` |
|---:|---|---|---:|---:|
| 1 | `E7__DL-B2_resnet18_aspect_pad__P5_aspect_pad__pretrained__binary__s42` | `0.9417` (`0.9330`–`0.9500`) | `0.9417` | `0.9822` |
| 2 | `E7__DL-B1_resnet18_warp__P5_warp__pretrained__binary__s42` | `0.9410` (`0.9333`–`0.9494`) | `0.9410` | `0.9796` |
| 3 | `E6__DL-A_pv_native_cnn__P1__binary__class_weight__none__s42` | `0.9394` (`0.9307`–`0.9480`) | `0.9394` | `0.9805` |
| 4 | `E2__CM-02_rbf_svm__P1__F_all_core__binary__s42` | `0.9207` (`0.9107`–`0.9303`) | `0.9207` | `0.9736` |

#### Top 12-Class Multiclass Finalists (`test_samples_evaluated = 3,002`)
| Rank | Run ID | `test_macro_f1` (95% CI) | `test_overall_accuracy` | `test_top2_accuracy` |
|---:|---|---|---:|---:|
| 1 | `E7__DL-B1_resnet18_warp__P5_warp__pretrained__multiclass_12__s102` | `0.6961` (`0.6651`–`0.7260`) | `0.8165` | `0.9164` |
| 2 | `E3__DL-A_pv_native_cnn__P4__multiclass_12__class_weight__none__s42` | `0.6672` (`0.6360`–`0.6935`) | `0.7948` | `0.9057` |
| 3 | `E6__DL-A_pv_native_cnn__P1__multiclass_12__class_weight__none__s202` | `0.6580` (`0.6262`–`0.6833`) | `0.7981` | `0.9121` |
| 4 | `E6__DL-E_pv_native_cbam__P1__multiclass_12__class_weight__none__s42` | `0.6566` (`0.6276`–`0.6819`) | `0.7765` | `0.9104` |
| 5 | `E7__DL-C_mobilenetv3__P5_aspect_pad__pretrained__multiclass_12__s42` | `0.6558` (`0.6266`–`0.6804`) | `0.7965` | `0.9171` |
| 6 | `E7__DL-B2_resnet18_aspect_pad__P5_aspect_pad__pretrained__multiclass_12__s102` | `0.6547` (`0.6217`–`0.6833`) | `0.8025` | `0.9027` |
| 7 | `E2__CM-02_rbf_svm__P1__F_all_core__multiclass_12__s42` | `0.6328` (`0.6001`–`0.6644`) | `0.7815` | `0.9027` |

### 4.3 Generated Figures (`Results/figures/`)
6 figures were generated and verified:
- `e4_top15_features.png`
- `e8_cm_binary.png`
- `e8_cm_multiclass_12.png`
- `e8_pareto_binary.png`
- `e8_pareto_multiclass_12.png`
- `e8_per_class_f1.png`

---

## 5. Installation & Environment Setup (Windows PowerShell)
```powershell
git clone https://github.com/invisioncoai-a11y/Solar-Panel-Fault-Detection.git
cd Solar-Panel-Fault-Detection
.\Scripts\setup_environment.ps1 -PyTorchMode cu121   # or -PyTorchMode cpu
.\Scripts\download_dataset.ps1
.\Scripts\check_training_environment.ps1 -Profile training_auto
.\Scripts\verify_project.ps1
```

### Training & Evaluation Commands (Reproducibility Reference)
```powershell
.\Scripts\prepare_features.ps1 -Profile training_auto -AuthorizeTraining
.\Scripts\run_classical_training.ps1 -Profile training_auto -AuthorizeTraining
.\Scripts\run_deep_learning_training.ps1 -Profile training_cuda -AuthorizeTraining
python -B RUN.py --mode experiment --experiment FREEZE_E8 --profile training_auto --authorize-training
.\Scripts\run_final_evaluation.ps1 -Profile training_auto -AuthorizeTraining -AuthorizeFinalEvaluation
```
> **Windows DataLoader Note:** During `E6`, `E7`, and `E8` on Windows, PyTorch `DataLoader` calls used `num_workers = 0` (`persistent_workers = False`, `prefetch_factor = None`, `multiprocessing_context = None`, `timeout = 0`) to avoid Windows multiprocessing spawn overhead and IPC issues.

---

## 6. Loading Trained Models & Launching the UI
- **PyTorch Checkpoints (`*_best.pt`):** Load with `torch.load(path, map_location=device)` and restore `ckpt["state_dict"]` into `ModelsCore().create_deep_model(...)`, then move the model to `device` (`net = net.to(device)`).
- **Classical Models (`*.joblib`):** Load the estimator (`*_model.joblib`) and corresponding feature reducer/scaler (`*_reducer.joblib`) with `joblib.load(...)`.
- **Launch Dashboard UI:**
  ```powershell
  .\Scripts\launch_ui.ps1
  ```

---

## 7. Results Directory Structure
```text
Results/
├── experiments/
│   ├── experiment_registry.csv & .json   # 112 tracked E1–E7 runs
│   ├── E0_leakage_audit/                 # Leakage audit summary
│   ├── E1_F1_raw_960/                    # Raw-pixel baselines
│   ├── E2_F_all_core/                    # Domain feature models
│   ├── E3_preprocessing_ablation/        # Preprocessing comparison
│   ├── E4_feature_ablation/              # Feature group, LOGO & reduction studies
│   ├── E5_imbalance_study/               # Class weighting, focal loss & SMOTE
│   ├── E6_native_dl/                     # Native CNN & CBAM models
│   ├── E7_resolution_transfer/           # ResNet18, MobileNetV3, SolarAttn
│   ├── E8_frozen_protocol/               # frozen_finalists_manifest.json
│   ├── E8_final_test_evaluation/         # final_test_leaderboard.csv & JSON (N=3,002)
│   └── E9_optional_ensemble/             # Validation-only classical ensemble
└── figures/                              # 6 generated PNG figures
```

---

## 8. Known Limitations
1. **Model Artifact Storage (`6.22 GB` total):** All 224 trained model checkpoints (`*.pt`, `*.joblib`) total `6,219.90 MB` (`6.22 GB`), and 15+ Random Forest `.joblib` files exceed GitHub's `100 MB` per-file limit (`138–238 MB`). Uploading all checkpoints via GitHub Free Git LFS (`1 GB` quota) is not possible without paid storage. See `Documentation/Implementation/Final_Training_and_GitHub_Delivery_Report.md` for the full SHA-256 inventory and storage options.
2. **`E9` Scope:** The `E9` soft-voting ensemble was evaluated on Validation (`N = 3,005`) only and was not included in the `E8` independent test evaluation (`N = 3,002`).
3. **Minority Class Performance:** Rare classes (`Soiling` support `31` in val, `Hot-Spot` support `37` in val) remain challenging in 12-class classification due to severe class imbalance and `24×40` native resolution.

---

## 9. Documentation
- [Final_Training_and_GitHub_Delivery_Report.md](Documentation/Implementation/Final_Training_and_GitHub_Delivery_Report.md)
- [TRAINING_MACHINE_SETUP_GUIDE.md](Documentation/TRAINING_MACHINE_SETUP_GUIDE.md)
- [TRAINING_EXECUTION_GUIDE.md](Documentation/TRAINING_EXECUTION_GUIDE.md)
- [EXPERIMENT_EXECUTION_ORDER.md](Documentation/EXPERIMENT_EXECUTION_ORDER.md)
- [USER_GUIDE.md](Documentation/USER_GUIDE.md)
