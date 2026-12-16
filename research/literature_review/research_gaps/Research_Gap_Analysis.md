# Research Gap Analysis — InfraredSolarModules (2020–2026)

## 1. Evidence-Based Evaluation of Candidate Gaps (A–J)

Each candidate gap is evaluated strictly against Phase 1 empirical dataset findings and the 39 full-text papers inspected in Phase 2, with honest downgrading where prior literature already provides substantial coverage.

---

### Gap A — Leakage-Controlled Benchmark Evaluation (**Priority: Critical / High Novelty**)
- **Problem Definition:** Standard random splits on `InfraredSolarModules` leak `22` byte-identical duplicate pairs (`6` cross-class label conflicts), `69` near-duplicate pairs (`RMSE ≤ 2.0`), and sequential intra-flight correlation across train/val/test partitions, while `21.4%` of empirical studies also apply augmentation/synthesis before splitting.
- **Supporting Evidence & Related Papers:** Phase 1 audit (`Exact_Duplicates.csv`, `Near_Duplicate_Candidates.csv`, `Data_Leakage_Risk_Report.md`); only `1/28` ML papers (`Khaleeq & Sarfraz 2026`, Sec. 2.1.4 p. 7) mentioned removing train-test duplicates (without counts, hash method, or conflict resolution); `0/28` addressed the `6` cross-class exact duplicates or released duplicate-aware split files.
- **Existing Solutions & Limitations:** `Azimidokht (2026)`, `Rahman (2026)`, and `Ayunts (2025, 2026)` keep augmentation post-split, but still split raw files without deduplication or near-duplicate grouping.
- **Required Design & Contribution:** Construct and publish deterministic SHA-256 + perceptual/RMSE connected-component group-aware splits, plus a documented label-conflict policy (isolated sensitivity check with vs. without conflicting duplicates).
- **Complexity & Feasibility (by Dec 31, 2026):** Low computational cost; directly leverages Phase 1 SHA-256/RMSE outputs; **Highly Feasible**.

---

### Gap B — Model-Independent Preprocessing (**Priority: High**)
- **Problem Definition:** Lack of systematic evaluation of model-independent preprocessing (robust percentile intensity normalization, relative panel-contrast normalization, CLAHE, denoising) fitted strictly inside training folds—without using trained ML models (e.g., YOLO) or invalid IEC `°C` conversions.
- **Supporting Evidence & Related Papers:** Only `Ayunts (2025)` (BIE/TIA) and `Eristi (2024)` (Jet colormap) evaluated thermal contrast transforms; `20+/28` studies apply ad-hoc `/255` or ImageNet mean/std scaling without ablating contrast sensitivity across non-radiometric 8-bit images.
- **Commercial Product Context:** Percentile-based 8-bit normalization and spatial intensity statistics are model-independent and scientifically transferable to non-radiometric grayscale crops, whereas YOLO checkpoints, DBSCAN panel grouping, and IEC `ΔT` thresholds are excluded.
- **Feasibility:** Low complexity, CPU-tractable, **Highly Feasible**.

---

### Gap C — Low-Resolution (`24 × 40`) Domain-Specific Feature Extraction (**Priority: Critical / High Novelty**)
- **Problem Definition:** `0/28` verified Group A/B ML studies systematically evaluated classical handcrafted texture, gradient, and spatial-zone intensity descriptors (`GLCM`, `LBP`, `HOG`, Gabor filters, spatial-grid percentiles/moments) on `960`-pixel `24 × 40` infrared images.
- **Supporting Evidence & Related Papers:** `Ayunts et al. (2026)` used HOG/LBP strictly for inter-class similarity analysis (Table 3 p. 9), not classification; `Corley et al. (2025)` mentioned an unspecified `84.0%` Random Forest baseline in 1 sentence (p. 3); `Duranay (2023)` used deep EfficientNet-B0 features rather than handcrafted descriptors.
- **Expected Contribution:** Design interpretable `24 × 40` spatial-grid thermal-contrast features (e.g., top/middle/bottom 1/3 substring ratios targeting `Diode`/`Diode-Multi`, hot-pixel concentration ratios targeting `Cell`/`Hot-Spot`, edge/border ratios targeting `Vegetation`/`Shadowing`) alongside `GLCM`, `LBP`, and `HOG`.
- **Feasibility:** Fast CPU execution (`<5` minutes for all 20k images); **Highly Feasible**.

---

### Gap D — Classical versus Deep Pattern Recognition (**Priority: Critical / High Novelty**)
- **Problem Definition:** No controlled study compares classical feature-based Pattern Recognition pipelines (`PCA`/`LDA`/`MI` + `SVM`/`RF`/`XGBoost`/`KNN`) against native-resolution compact CNNs and pretrained ImageNet backbones on **identical leakage-controlled partitions**.
- **Supporting Evidence & Related Papers:** `Duranay (2023)` compared SVM/KNN/NB/Tree only on deep EfficientNet-B0 features (not handcrafted PR features); `Abdulkhaleq (2026)` cited AE+SVM (`65.8%`) on a doubled 40k set; `Azimidokht (2026)` and `Ayunts (2025, 2026)` compared only deep neural architectures.
- **Expected Contribution:** Establishes whether engineered `24 × 40` domain features rival or complement learned representations under equal split/metric rigor (Macro-F1, Balanced Accuracy, McNemar's test, CPU/GPU latency).
- **Feasibility:** **Highly Feasible** before Dec 31, 2026.

---

### Gap E — Multiclass Imbalance Under Raw Held-Out Evaluation (**Priority: High**)
- **Problem Definition:** `12`-class imbalance (`57.14:1`) causes severe minority degradation (`Soiling` F1 `0.27–0.33` in `Aksoy 2025` & `Rahman 2026`; `Cell-Multi` recall `0.38` in `Yu & Ge 2026`). While `Rahman (2026)` and `Azimidokht (2026)` tested post-split class-weighted CE, train-only aug, and AC-GAN, **cost-sensitive classical learners, Balanced Softmax / Logit Adjustment, and fold-safe SMOTE on handcrafted features** remain untested on clean 12-class ISM splits.
- **Feasibility:** **Highly Feasible**.

---

### Gap F — Native-Resolution (`24 × 40`) vs. Upsampled (`224 × 224`) Classification (**Priority: High**)
- **Problem Definition:** `Dişken (2026)` (`1×40×24` DiffConv `94.98%` binary) and `Ayunts (2025)` (`40×40` SlantNet `82.75%` 12-class) showed small native-scale models rival heavy `224×224` models (`JEFFNet` `108.6M` params `83.88%`), yet **no controlled ablation** tested the *same* CNN architecture at native `24 × 40` vs. aspect-preserved upsampling vs. square `224 × 224` interpolation.
- **Feasibility:** **Highly Feasible** with compact CNNs.

---

### Gap G — Hybrid Handcrafted + Deep Feature Representation (**Priority: Moderate–High**)
- **Problem Definition:** Combining interpretable `24 × 40` statistical/texture/spatial descriptors with compact CNN embeddings (late or mid-level fusion) has not been rigorously tested on `InfraredSolarModules`.
- **Feasibility:** **Feasible** as an extension of Gap D, though adds tuning complexity.

---

### Gap H — Hierarchical Classification (**Status: Partially Addressed — Downgraded to Moderate**)
- **Assessment:** `Ayunts et al. (2026)` (*Energies* 19:462) already executed a clean post-split 2-stage hierarchical pipeline (binary screening -> 7-class fault classification) across 9 deep architectures, and `da Silveira Junior et al. (2025)` tested 2-stage 2+11 classification. However, hierarchical classification has **not** yet been tested on the **unmerged original 12 classes** under leakage-controlled splits or with classical Stage-1/Stage-2 models. *Downgraded from primary standalone novelty to a complementary comparison.*

---

### Gap I — Isolated Preprocessing Ablation (**Priority: High**)
- **Problem Definition:** Most papers bundle resizing, color-mapping, normalization, and augmentation together without isolating individual steps (`Ayunts 2025` ablated only BIE/TIA aug; `Eristi 2024` ablated Jet colormap on 995 images).
- **Feasibility:** **Highly Feasible** on fast classical & native CNN pipelines.

---

### Gap J — Computationally Efficient Classification (**Status: Partially Addressed — Downgraded to Moderate**)
- **Assessment:** `Ayunts et al. (2025, 2026)`, `Lee et al. (2023)`, `Suárez-Gómez (2024)`, `Dişken (2026)`, and `Wang et al. (2026)` already thoroughly benchmarked lightweight CNNs (`0.9M–3.36M` params, FLOPs, ms latency, TinyML, Jetson Orin Nano). The remaining sub-gap is benchmarking **classical ML CPU inference efficiency** (`<1 ms` CPU latency, `<5 MB` model footprint) against lightweight CNNs on identical splits.

---

### Additional Emergent Gap — Pure Unsupervised Anomaly Detection (**Priority: Moderate**)
- **Finding:** `0/39` inspected full-text papers evaluated pure one-class unsupervised detectors (One-Class SVM, Isolation Forest, PCA/AE reconstruction error trained solely on `No-Anomaly` samples) on `InfraredSolarModules`. Useful as a secondary baseline, though limited for 12-class fault diagnosis.
