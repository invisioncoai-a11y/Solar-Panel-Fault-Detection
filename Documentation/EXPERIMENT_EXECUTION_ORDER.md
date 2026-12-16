# Experiment Execution Order (`E0`–`E9`)

| Order | ID | Description | Status | Command (`--profile training_auto --authorize-training`) |
|---|---|---|---|---|
| 1 | `E0` | Leakage Audit (Naive vs Clean) | `COMPLETE_AND_VERIFIED` | `python -B RUN.py --mode experiment --experiment E0 --profile training_auto --authorize-training` |
| 2 | `E1` | Raw-Pixel `960`-dim Baselines | `PARTIALLY_COMPLETED (6/10)` | `python -B RUN.py --mode experiment --experiment E1 --profile training_auto --authorize-training` |
| 3 | `E2` | Domain Handcrafted (`F_all_core` / `F_all_plus_freq`) | `DEFERRED_TO_TRAINING_MACHINE` | `python -B RUN.py --mode experiment --experiment E2 --profile training_auto --authorize-training` |
| 4 | `E3` | Preprocessing Pipeline Ablation | `DEFERRED_TO_TRAINING_MACHINE` | `python -B RUN.py --mode experiment --experiment E3 --profile training_auto --authorize-training` |
| 5 | `E4` | Feature Group & Subspace (`PCA`/`LDA`) Ablation | `DEFERRED_TO_TRAINING_MACHINE` | `python -B RUN.py --mode experiment --experiment E4 --profile training_auto --authorize-training` |
| 6 | `E5` | Class Imbalance Mitigation Study | `DEFERRED_TO_TRAINING_MACHINE` | `python -B RUN.py --mode experiment --experiment E5 --profile training_auto --authorize-training` |
| 7 | `E6` | Native `1x40x24` Deep Learning (`PVNativeCNN`, `CBAM`) | `DEFERRED_TO_TRAINING_MACHINE` | `python -B RUN.py --mode experiment --experiment E6 --profile training_cuda --authorize-training` |
| 8 | `E7` | Upsampled `224x224` Transfer (`ResNet18`, `MobileNetV3`, `SolarAttnApprox`) | `DEFERRED_TO_TRAINING_MACHINE` | `python -B RUN.py --mode experiment --experiment E7 --profile training_cuda --authorize-training` |
| 9 | `E9` | Soft-Vote Ensemble Validation Study | `DEFERRED_TO_TRAINING_MACHINE` | `python -B RUN.py --mode experiment --experiment E9 --profile training_auto --authorize-training` |
| 10 | `FREEZE_E8` | Lock Finalist Selection Before Test Access | `PENDING` | `python -B RUN.py --mode experiment --experiment FREEZE_E8 --profile training_auto --authorize-training` |
| 11 | `E8` | Single-Pass Final Independent Test Evaluation (`N=3,002`) | `LOCKED` | `python -B RUN.py --mode experiment --experiment E8 --profile training_auto --authorize-training --authorize-final-evaluation` |
