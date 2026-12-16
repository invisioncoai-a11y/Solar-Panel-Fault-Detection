# SolarAttnNet Technical Analysis — Qader & Albalooshi (2025)

**Verified Official Article Metadata:**
- **Title:** *Boosting Solar Panel Reliability: An Attention-Enhanced Deep Learning Model for Anomaly Detection*
- **Authors:** M. R. Qader (College of Engineering, University of Bahrain) and Fatema A. Albalooshi (College of Information Technology, University of Bahrain)
- **Journal & Publication:** *Energies* 2025, Vol. 18, No. 24, Article 6591 (Received: 20 Nov 2025; Revised: 8 Dec 2025; Accepted: 13 Dec 2025; Published: 17 Dec 2025)
- **DOI:** `https://doi.org/10.3390/en18246591`
- **Official URL:** `https://www.mdpi.com/1996-1073/18/24/6591`
- **Local Verified PDF:** `research/literature_review/papers/exact_benchmark/2025_Qader_Boosting_Solar_Panel_Reliability_An_Attention.pdf` (22 pages)

---

## 1. Extracted Technical Specifications (Exact Page/Section/Table Citations)

| Component | Verified Specification in Article | Source Citation |
|---|---|---|
| **Research Objective** | Attention-enhanced CNN (`SolarAttnNet`) integrating sequential channel and spatial attention for PV anomaly detection across IR and RGB modalities | Abstract (p. 1), Sec. 1 (pp. 2–3) |
| **Datasets Evaluated** | (1) `PV Systems-AD` (aerial IR video streams w/ TILT + RPCA, 5 classes); (2) `InfraredSolarModules` (RaptorMaps, **20,000 IR images**, **24 × 40 px**, **12 classes**: 11 anomalies + `No-Anomaly`); (3) `RoboflowAnomalies` (230 RGB images) | Sec. 3.2 (pp. 8–9), Fig. 2–4 (pp. 9–10) |
| **Cleaning & Duplicates** | For `PV Systems-AD`: *"No images were removed except those flagged as corrupt by the dataset authors."* For `InfraredSolarModules`: cleaning, duplicate removal, and conflicting-label handling are **Not Reported** | Sec. 3.2 (p. 9) |
| **Dataset Splitting** | Randomly split **70% training / 15% validation / 15% test** ensuring class balance (`seed = 42` in text); repeated **3 times** with different random seeds (`mean ± std` reported). Split IDs **Not Published** | Sec. 3.3 (p. 11), Table 1 & 5 notes (pp. 12, 15) |
| **Input & Preprocessing** | Resized to **224 × 224 px** (interpolation method & grayscale-to-RGB conversion: **Not Reported**); normalized using **mean and standard deviation computed from the training set** | Sec. 3.3 (p. 11) |
| **Data Augmentation** | Training only: random H/V flips, random rotations (`±10°`), color jitter (RGB only) | Sec. 3.3 (p. 11) |
| **Imbalance Treatment** | Inverse-frequency **weighted cross-entropy loss**: $w_k = N_{\text{total}} / (K \cdot N_k)$ normalized so $\sum_{k=1}^K w_k = K$ | Sec. 3.3 (p. 11) |
| **CNN Backbone** | 4 blocks: `Conv(3×3) -> BatchNorm -> ReLU -> MaxPool(2×2, s=2)` with filter progression **32, 64, 128, 256** (trained from scratch without external pretraining) | Sec. 3.1.1 (pp. 5–6), Fig. 1 (p. 6), Sec. 3.3 (p. 11) |
| **Channel Attention** | SE-style: `GAP -> FC(C -> C/8) -> ReLU -> FC(C/8 -> C) -> Sigmoid` ($r=8$), element-wise channel scaling $F_{ca}$ | Sec. 3.1.2, Eq. 1 (p. 7) |
| **Spatial Attention** | Concatenated channel-wise `MaxPool(F)` & `AvgPool(F)` -> **prose Eq. 2 specifies `Conv 7×7`** (vs. **Fig. 1 diagram drawing `1×1 Conv`**) -> `Sigmoid` -> element-wise multiplication $F_{sa}$ | Sec. 3.1.3, Eq. 2 (p. 7), Fig. 1 (p. 6) |
| **Attention Placement** | Sequential (Channel Attention then Spatial Attention) applied once after Block 4 | Sec. 3.1.4 (p. 8) |
| **Classification Head** | `GAP -> Dropout(0.5) -> FC(K) -> Softmax` in Sec. 3.1.5 text/Eq. (p. 8); **Fig. 1 (p. 6) additionally shows `FC Layer (128 units, ReLU)` before Dropout(0.5)** | Sec. 3.1.5 (p. 8), Fig. 1 (p. 6) |
| **Training Setup** | **MATLAB 2025a**, Tesla T4 GPUs; **Adam**, initial **LR = 0.001** (step decay ×`0.1` every 7 epochs), **batch size = 32**, **25 epochs**, early stopping on validation loss | Sec. 3.3 (p. 11) |
| **Reported ISM Results** | `SolarAttnNet`: **92.1 ± 0.2% Accuracy**, **91.5 ± 0.3% F1-Score** (vs. `CBAM-SolarBackbone` `90.8%`/`90.2%`, `CBAM-ResNet-50` `90.2%`/`89.6%`, `SENet-ResNet-50` `89.8%`/`89.2%`, `DenseNet-121` `89.3%`/`88.7%`, `EfficientNet-B0` `88.9%`/`88.2%`, `ResNet-50` `88.5%`/`87.9%`) | Table 5 (p. 15) |
| **ISM Ablation (Table 1)** | Full `92.1 ± 0.2%` / `91.5 ± 0.3%`; Channel Only `90.8%` / `90.2%`; Spatial Only `89.5%` / `88.9%`; No Attention `87.3%` / `86.8%` | Table 1 (p. 12) |
| **Per-Class & Confusion Matrix (ISM)** | **Not Reported** (Tables 2 & 6 report class-specific F1 only for `PV Systems-AD`, not `InfraredSolarModules`) | Tables 2, 6 (pp. 13, 15) |
| **Reported Efficiency** | **12.3M parameters**, **4.2G FLOPs**, **18.5 ms** inference time (vs. `ResNet-50` 25.6M / 4.1G / 22.3 ms; `EfficientNet-B0` 5.3M / 0.4G / 15.2 ms) | Table 7 (p. 16) |
| **Source Code** | **Not Available** (Data Availability p. 20 lists datasets only) | p. 20 |

---

## 2. Critical Technical & Reproducibility Audit

1. **Exact Meaning of the Reported `91.5 ± 0.3%` F1-Score:** The averaging method (macro, weighted, or micro) is **Not Reported** anywhere in the paper. On a `57.14:1` imbalanced dataset (`50%` `No-Anomaly`), weighted F1 tracks accuracy (`~92%`) while unweighted macro F1 is much lower (`~68–73%` in `Azimidokht 2026` & `Rahman 2026`). Without per-class results or confusion matrices for `InfraredSolarModules`, the `91.5%` F1 cannot be verified as Macro-F1.
2. **Internal Architecture & Parameter Count Discrepancy:**
   - The prose specification (`Conv3×3` blocks `32->64->128->256`, `r=8` CA, `7×7` SA, GAP, `FC(128)`, `FC(12)`) yields **`~0.44M` parameters**, which **contradicts Table 7's `12.3M` parameters and `4.2G` FLOPs** by a factor of `~28×`!
   - Figure 1 (p. 6) also contradicts Sec. 3.1.3 & Sec. 3.1.5 prose in two places: `1×1 Conv` (Fig. 1) vs. `Conv 7×7` (Eq. 2) in Spatial Attention, and an extra `FC(128, ReLU)` (Fig. 1) omitted in Sec. 3.1.5 equations.
3. **Leakage & Independence Verification:**
   - *Verified positive controls:* Normalization uses training mean/std; augmentation is training-only; early stopping monitors validation loss (`p. 11`).
   - *Cannot be certified completely leakage-free:* (a) `22` exact duplicates & `6` cross-class label conflicts in ISM are unaddressed; (b) split index files and 3-run seeds are missing; (c) Table 4 (p. 14) writes *"compared on the test set"* for augmentation selection; and (d) Sec. 3.3 claims both a fixed seed `42` and `3` independent random seeds.
4. **Reproduction Verdict:** **Faithful exact reproduction is NOT possible.** Any PyTorch implementation derived from this paper must be explicitly labeled a **paper-inspired / approximate implementation** (not the original published `12.3M`-parameter model).

---

## 3. Methodological Comparison With Key Peer Studies

| Aspect | Qader & Albalooshi (2025) | Duranay (2023) | Ayunts et al. (2025) `SlantNet` | Azimidokht et al. (2026) `JEFFNet` | Rahman et al. (2026) |
|---|---|---|---|---|---|
| **Dataset / Classes** | ISM 20k / 12-cl (+2 other) | ISM 20k / 12-cl | ISM 20k / 12-cl & 2-cl | ISM 20k / 12-cl & 2-cl | ISM 20k / 12-cl (+11-cl) |
| **Input Resolution** | `224×224` (interp NR) | `224×224` + `56×56` patches | `40×40×1` (near-native) | `224×224×3` | `24×40` (GAN) / MNv3 |
| **Split & Seeds** | 70/15/15 (3 runs) | 80:20 CNN + 10-fold CV SVM | 80/10/10 (1 run) | 81/9/10 (10 runs) | 80/20 holdout (5 seeds) |
| **Duplicates Addressed** | No | No | No | No | No |
| **Imbalance Handling** | Weighted CE | None reported | Train-only BIE/TIA aug | Weighted CE + train aug | Post-split ConvAug / AC-GAN |
| **ISM 12-Cl Acc / Macro-F1** | `92.1%` / `91.5%` (F1 avg NR) | `93.93%` / `89.82%` (CV caveat) | `82.75%` / NR (P=69.5, R=66.8) | `83.88%` / `72.60%` | `80.99%` / `67.77%` |
| **Code Availability** | No | No | No | Yes (`GitHub`) | No |
