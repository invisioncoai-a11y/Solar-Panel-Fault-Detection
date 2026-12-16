# Project Transfer & Restoration Strategy

## 1. Included in GitHub Repository (`<= 11 MB` per file)
- All source code (`DAL/`, `Feature_Engineering/`, `Models/`, `Training/`, `Evaluation/`, `Experiments/`, `Visualization/`, `UI/`, `Configuration/`, `Contracts/`, `Utilities/`, `Scripts/`, `Tests/`, `RUN.py`).
- Immutable cleaned dataset manifests & canonical 5-fold CV splits: `dataset/processed/clean_19972/`, `dataset/processed/splits/`, `dataset/processed/manifests/original_20000/`, `dataset/processed/cleaning_decisions/`, `dataset/processed/foundation_verification/`, `dataset/processed/inspection/`.
- Fitted preprocessing integration states (`27.7 KB`) under `dataset/processed/preprocessing/clean_19972/pipeline_integration/states/*.json`.
- Completed metadata summaries: `Results/experiments/E0_leakage_audit/`, `Results/experiments/experiment_registry.{csv,json}`, `Results/experiments/E1_F1_raw_960/*_summary.json`, and `Results/training_handover/`.

## 2. Dataset & Large Artifacts Restored Automatically or Transferred Separately
1. **Original Dataset Archive & 20,000 Images (`dataset/InfraredSolarModules/`):** Automatically downloaded (`2020-02-14_InfraredSolarModules.zip`, `14.78 MB`), SHA-256 verified (`b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e`), and extracted to `dataset/InfraredSolarModules/extracted/` by `.\Scripts\download_dataset.ps1` (Option B), or unpacked from the offline external transfer bundle `pv_external_artifacts_transfer.zip`.
2. **Pre-extracted Feature Caches (`dataset/processed/features/clean_19972/*.npz`, `34.84 MB`):** Either copy from the external transfer archive OR regenerate cleanly on the training machine with `.\Scripts\prepare_features.ps1 -Profile training_auto -AuthorizeTraining`.
3. **Completed E1 `.joblib` Binary Checkpoints (`Results/experiments/E1_F1_raw_960/*.joblib`, `20.45 MB`):** Either copy from the external transfer archive to skip the first 6 completed `E1` runs, OR let `resume_training.ps1` recompute them cleanly.
4. **Regenerable Intermediate Preprocessing Arrays (`dataset/processed/preprocessing/`, `886.4 MB`) and `duplicate_audit/` (`52.65 MB`) + Literature PDFs (`125.84 MB`) + `source_before.zip` snapshots:** Not needed on the training machine.

## 3. Integrity Verification After Transfer
```powershell
.\Scripts\verify_transfer.ps1
```
