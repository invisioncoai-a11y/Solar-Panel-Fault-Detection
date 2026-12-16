# Training Machine Setup Guide

## 1. Clone and Create Virtual Environment

### Windows (PowerShell)
```powershell
git clone <repository-url>
cd Solar-Panel-Fault-Detection
.\Scripts\setup_environment.ps1 -PyTorchMode cu121   # Use 'cpu' if no NVIDIA GPU
```

### Linux (Bash)
```bash
git clone <repository-url>
cd Solar-Panel-Fault-Detection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# CUDA 12.1 (check `nvidia-smi` first; use cu118/cu124 or cpu as needed):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements_dev.txt
```

## 2. Restore Dataset and Verify Checksums
`download_dataset.ps1` downloads `2020-02-14_InfraredSolarModules.zip` (`14.78 MB`) from `https://github.com/RaptorMaps/InfraredSolarModules` (if not already present via offline transfer), verifies SHA-256 `b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e`, extracts it to `dataset/InfraredSolarModules/extracted/`, and verifies DAL acquisition and canonical splits:

```powershell
.\Scripts\download_dataset.ps1
```

Linux equivalent:
```bash
python -B -c "import zipfile; zipfile.ZipFile('dataset/InfraredSolarModules/2020-02-14_InfraredSolarModules.zip').extractall('dataset/InfraredSolarModules/extracted')"
python -B RUN.py --mode verify-acquisition
python -B RUN.py --mode verify-dal
```

## 3. Hardware & Project Readiness Verification
```powershell
.\Scripts\check_training_environment.ps1 -Profile training_auto
.\Scripts\verify_project.ps1
```
Linux equivalent:
```bash
python -B RUN.py --mode check-environment --profile training_auto
python -B -m unittest Tests.test_architecture_contracts Tests.test_dal_leakage_invariants Tests.test_phase6_features Tests.test_evaluation_metrics Tests.test_models_and_training Tests.test_handover_readiness -v
python -B RUN.py --mode verify-transfer
```
