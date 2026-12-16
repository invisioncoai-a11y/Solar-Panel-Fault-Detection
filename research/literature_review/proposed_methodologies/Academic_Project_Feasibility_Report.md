# Academic Project Feasibility Report — InfraredSolarModules

**Assessment Date:** December 2, 2026  
**Target Course Deadline:** December 31, 2026 (29 calendar days remaining)

## 1. Dataset Sufficiency for Master's-Level Pattern Recognition
`InfraredSolarModules` is **sufficient and technically well-suited** for an independent master's-level Pattern Recognition course project, provided scope is aligned with what the data supports:
- **Supported:** Binary screening (`10,000` vs. `10,000`), 12-class fault recognition (`175–10,000` per class), handcrafted low-resolution texture/gradient/spatial feature extraction (`960` pixels/image), dimensionality reduction (`PCA`/`LDA`), compact native CNNs, upsampled transfer-learning comparisons, and duplicate/imbalance sensitivity studies.
- **Unsupported (Must Be Disclosed & Excluded):** Object detection, semantic segmentation, fault localization masks, absolute temperature (`°C`) estimation, IEC `ΔT` severity grading, and leave-one-solar-farm-out / leave-one-flight-out validation (because farm, flight, module, and platform metadata are absent).

## 2. Critical Limitations Requiring Instructor Disclosure
1. **Mixed Aerial Acquisition Provenance:** Images originate from both **UAVs and manned aircraft** (`3.0–15.0 cm/px` GSD, MWIR/LWIR `3–13.5 μm`) with no per-image platform label (`Millendorf et al. 2020`, p. 2).
2. **Non-Radiometric 8-bit JPEG Compression:** Intensities `[0, 255]` cannot be converted to Celsius; `Offline-Module` vs. `No-Anomaly` shares ~92% visual/HOG similarity without absolute temperature (`Ayunts et al. 2026`).
3. **Omitted RGB Reference Imagery:** Original labelers used paired RGB images to disambiguate `Shadowing`, `Vegetation`, `Soiling`, `Cracking`, and thin-film (`Hot-Spot`) vs. crystalline (`Cell`) panels—information unavailable to IR-only models.
4. **Missing Group Identifiers & Sequential Autocorrelation:** Zero farm/flight/module IDs exist; numeric IDs (`0–19999`) are strictly grouped by class and exhibit adjacent-ID similarity (`544` adjacent pairs at `RMSE ≤ 5.0` vs. `0/20,000` random).
5. **Exact Duplicates & Conflicting Labels:** `22` exact duplicate pairs (`6` cross-class label conflicts) + `4` sub-1.1-RMSE Normal/Anomaly conflicts exist in the official archive, alongside a `-6` count difference vs. `README.md`.

## 3. Schedule & Compute Feasibility (Dec 2 – Dec 31, 2026)
- **Classical PR (Methodology 1):** Feature extraction (`~1–2 min` CPU), fold-fitted PCA/LDA + SVM/RF/XGBoost/KNN (`~10–20 min` CPU). **100% feasible even on a laptop CPU within 1–2 weeks.**
- **Classical vs. DL Comparative (Methodology 2):** Adds compact native `24 × 40` CNN (`~3 min/run` GPU) + 2–3 `224 × 224` pretrained models (`~15–25 min/run` on a single RTX/T4 GPU). **Feasible within 2–3 weeks** if model count is capped at 3–4 deep architectures and 3–5 seeds.
- **Hybrid Fusion (Methodology 3):** Requires out-of-fold CNN embedding extraction (`5×` training multiplier), creating higher schedule risk before Dec 31 unless strictly scoped.
