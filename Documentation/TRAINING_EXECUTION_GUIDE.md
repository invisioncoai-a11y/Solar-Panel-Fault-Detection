# Training Execution Guide

Production training requires:
1. A non-development profile (`training_auto`, `training_cuda`, or `training_cpu`)
2. Explicit `--authorize-training` (or `-AuthorizeTraining`)
3. Verified dataset manifests

## Step 1 — Extract Feature Caches (Train & Validation Only)
```powershell
.\Scripts\prepare_features.ps1 -Profile training_auto -AuthorizeTraining
```
Linux:
```bash
python -B RUN.py --mode prepare-features --profile training_auto --authorize-training
```

## Step 2 — Run Classical ML Experiments (`E0..E5, E9`)
```powershell
.\Scripts\run_classical_training.ps1 -Profile training_auto -AuthorizeTraining
```
Or individually:
```bash
python -B RUN.py --mode experiment --experiment E1 --profile training_auto --authorize-training
python -B RUN.py --mode experiment --experiment E2 --profile training_auto --authorize-training
```

## Step 3 — Run Deep Learning Experiments (`E6, E7`)
`training_cuda` enables mixed precision (`AMP`), `pin_memory=True`, `dl_batch_size=128`, `dl_num_workers=4`, and fails fast if CUDA is absent:
```powershell
.\Scripts\run_deep_learning_training.ps1 -Profile training_cuda -AuthorizeTraining
```

## Step 4 — Resume Any Interrupted Run
Completed runs (`*_summary.json`) are skipped automatically; partial classical CV searches (`*__cv_progress.json`) and PyTorch epochs (`*_latest.pt`) resume cleanly:
```powershell
.\Scripts\resume_training.ps1 -Profile training_auto -AuthorizeTraining
```

## Step 5 — Freeze Finalists & Run Locked Test Evaluation (`Phase 10 / E8`)
```powershell
python -B RUN.py --mode experiment --experiment FREEZE_E8 --profile training_auto --authorize-training
.\Scripts\run_final_evaluation.ps1 -Profile training_auto -AuthorizeTraining -AuthorizeFinalEvaluation
```
