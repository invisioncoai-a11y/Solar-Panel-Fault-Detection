# Streamlit User Interface Guide (`Phase 11`)

## Launch
```powershell
.\Scripts\launch_ui.ps1
```
Or directly:
```bash
python -B -m streamlit run UI/dashboard_app.py --server.port 8501
```

## Available Tabs (Strictly Read-Only; No Training Triggered from UI)
1. **1. Dashboard:** Dataset summary (`clean_19972`, `19,972` samples), preprocessing pipeline inventory (`49` verified), trained checkpoint count, and E8 final test lock status.
2. **2. Dataset Explorer:** Browse authorized `train` and `validation` images (`test` partition strictly blocked).
3. **3. Preprocessing Explorer:** Inspect native `40x24 uint8` inputs side-by-side with `P0_unit`–`P5_aspect_pad` transforms and intensity histograms.
4. **4. Feature Explorer:** Browse feature schemas (`F1`–`F8`, `F_all_core`, `F_all_plus_freq`) and 2D PCA projection when cached `P1` matrices are present.
5. **5. Classification:** Run single-image inference using verified saved checkpoints (displays explicit training-pending notice if no local `.joblib`/`.pt` checkpoints are present).
6. **6. Results:** View `experiment_registry.csv`, locked Phase 10 final test leaderboard when complete, and generated evaluation figures under `Results/figures/`.
