# Leakage-Aware Domain-Specific Pattern Recognition for Low-Resolution Infrared Photovoltaic Fault Classification

**Institution:** Yarmouk University — MSc Pattern Recognition Project  
**Topic:** Fault Detection in Solar Panels from UAV Images  
**Benchmark Dataset:** `InfraredSolarModules` (Raptor Maps, MIT License)  
**Handover Status:** `IMPLEMENTATION_COMPLETE — READY_FOR_TRAINING_ON_EXTERNAL_MACHINE`

> **Execution Notice:** Production model training (`E1`–`E7`, `E9`), finalist freeze (`FREEZE_E8`), and Phase 10 independent test evaluation (`E8`, `N=3,002`) have **NOT** been executed in full on the development workstation. The held-out test set remains strictly locked (`test_set_lock.json`).

---

## 1. Dataset & Leakage-Controlled Baseline (`clean_19972`)
- **Original Archive:** `dataset/InfraredSolarModules/2020-02-14_InfraredSolarModules.zip` (`14.78 MB`, SHA-256 `b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e`, 20,000 grayscale `24x40` non-radiometric JPEG images, 12 classes; restored automatically on cloned machines via `.\Scripts\download_dataset.ps1`).
- **Cleaned Version (`clean_19972`):** Excludes 16 redundant same-class exact duplicate copies + 12 conflicting multiclass duplicate images (`20,000 -> 19,972`), groups near-duplicates (`19,959` similarity components; fingerprint `47c5db520d1d7281e9bb67ef2a669a7a1ce6d2ca474d6ac539164c6f2e16c2e4`).
- **Canonical Group-Stratified Split (`70/15/15`, seed=42):**
  - Training: `13,965` samples (with 5 training-only `StratifiedGroupKFold` CV folds)
  - Validation: `3,005` samples
  - Test: `3,002` samples (**LOCKED** until Phase 10 `E8`)

---

## 2. Architecture, Preprocessing & Feature Engineering
- **Layered Architecture:** `Configuration/` -> `Contracts/` -> `DAL/` (`dal_core.py`, `Data_Acquisition/`, `Dataset_Loading/`, `Dataset_Inspection_and_Validation/`, `Data_Cleaning/`, `Dataset_Versioning/`, `Data_Splitting/`, `Data_Preprocessing/`) -> `Feature_Engineering/` -> `Models/` -> `Training/` -> `Experiments/` -> `Evaluation/` -> `Visualization/` -> `UI/` -> `RUN.py`.
- **Verified Preprocessing (`Phases 5.1–5.9`):** 49 verified pipelines and 48 fitted training-only states, including integrated pipelines `P0_unit`, `P1`, `P2`, `P3`, `P4`, `P5_warp`, `P5_aspect_pad`.
- **Feature Representations (`Configuration/feature_sets.yaml`):**
  - `F1_raw_960` (`960` dims)
  - Domain groups: `F2_global_stats` (`18`), `F3_hist_features` (`19`), `F4_spatial_zoning` (`52`), `F5_texture` (`56`), `F6_gradient_hog` (`208`), `F7_thermal_blob` (`26`), `F8_frequency_optional` (`32`)
  - Composites: `F_all_core` (`379` dims), `F_all_plus_freq` (`411` dims)
  - Existing verified `P1` caches: `P1__F_all_plus_freq__train_val.npz` (`20.76 MB`) and `P1__F1_raw_960__train_val.npz` (`~14 MB`).

---

## 3. Model Inventory
- **Classical ML (`Configuration/classical_models.yaml`):**
  - Mandatory: `CM-01_logreg`, `CM-02_linear_svm`, `CM-02_rbf_svm` (PCA95), `CM-03_random_forest`, `CM-04_knn` (PCA95)
  - Optional: `CM-05_decision_tree`, `CM-06_gaussian_nb`, `CM-07_lda_classifier`, `CM-08_hist_gbdt`, `CM-09_xgb_lgbm`, `CM-10_soft_vote`
- **Deep Learning (`Configuration/dl_models.yaml`):**
  - Mandatory: `DL-A_pv_native_cnn` (`1x40x24`), `DL-B1_resnet18_warp` (`3x224x224`), `DL-B2_resnet18_aspect_pad` (`3x224x224`)
  - Optional: `DL-C_mobilenetv3`, `DL-D_solar_attn_approx`, `DL-E_pv_native_cbam`

---

## 4. Existing Verified Experimental Results (Partial Handover Checkpoint)
- **`E0` Leakage Audit (`Results/experiments/E0_leakage_audit/e0_leakage_audit_summary.json`):**
  - `CM-01_logreg`: clean Macro-F1 `0.429295` vs naive `0.431432`
  - `CM-03_random_forest`: clean Macro-F1 `0.438286` vs naive `0.444407` (accuracy delta `+0.016306`)
- **`E1` Raw-Pixel Baselines (`Results/experiments/experiment_registry.csv` — 6 of 10 runs completed):**
  - Binary (`task_type=binary`): Random Forest `0.7931`, RBF SVM PCA95 `0.7176`, KNN PCA95 `0.7018`, Logistic Regression `0.6632`, Linear SVM `0.6525`
  - Multiclass 12-class: Logistic Regression (`CM-01_logreg`) completed; remaining 4 multiclass `E1` runs resume safely on the training machine.

---

## 5. Hardware Profiles & Safety Guards
- Profiles under `Configuration/Hardware_Profiles/`: `development_cpu.yaml` (default, blocks production training), `training_cpu.yaml`, `training_cuda.yaml` (fails fast if CUDA absent), `training_auto.yaml`.
- Training requires explicit `--authorize-training` (or `-AuthorizeTraining`) and a training profile. Final Phase 10 test evaluation requires `--authorize-final-evaluation` and `FREEZE_E8`.

---

## 6. Quick Start on the Designated Training Machine

### Clone & Setup (Windows PowerShell)
```powershell
git clone <repository-url>
cd Solar-Panel-Fault-Detection
.\Scripts\setup_environment.ps1 -PyTorchMode cu121   # or -PyTorchMode cpu
.\Scripts\download_dataset.ps1
.\Scripts\check_training_environment.ps1 -Profile training_auto
.\Scripts\verify_project.ps1
```

### Feature Preparation, Training, Resume & Final Evaluation
```powershell
.\Scripts\prepare_features.ps1 -Profile training_auto -AuthorizeTraining
.\Scripts\run_classical_training.ps1 -Profile training_auto -AuthorizeTraining
.\Scripts\run_deep_learning_training.ps1 -Profile training_cuda -AuthorizeTraining
python -B RUN.py --mode experiment --experiment FREEZE_E8 --profile training_auto --authorize-training
.\Scripts\run_final_evaluation.ps1 -Profile training_auto -AuthorizeTraining -AuthorizeFinalEvaluation
```

### Resume Interrupted Training & Launch UI
```powershell
.\Scripts\resume_training.ps1 -Profile training_auto -AuthorizeTraining
.\Scripts\launch_ui.ps1
```

## 7. Handover Guides
- [TRAINING_MACHINE_SETUP_GUIDE.md](Documentation/TRAINING_MACHINE_SETUP_GUIDE.md)
- [TRAINING_EXECUTION_GUIDE.md](Documentation/TRAINING_EXECUTION_GUIDE.md)
- [EXPERIMENT_EXECUTION_ORDER.md](Documentation/EXPERIMENT_EXECUTION_ORDER.md)
- [PROJECT_TRANSFER_GUIDE.md](Documentation/PROJECT_TRANSFER_GUIDE.md)
- [FINAL_PROJECT_IMPLEMENTATION_STATUS.md](Documentation/FINAL_PROJECT_IMPLEMENTATION_STATUS.md)
- [USER_GUIDE.md](Documentation/USER_GUIDE.md)
