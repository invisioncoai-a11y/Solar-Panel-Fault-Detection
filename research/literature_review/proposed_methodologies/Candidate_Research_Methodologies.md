# Candidate Research Methodologies — InfraredSolarModules

All 5 candidate methodologies enforce Phase 1 & Phase 2 integrity rules: no model-generated labels, no radiometric `°C` claims, duplicate/conflict-aware grouped splitting, strictly fold-fitted preprocessing/dimensionality reduction/resampling, and raw unmodified independent test sets.

---

## Candidate Methodology 1 — Classical Pattern Recognition Focus
1. **Proposed Title:** *Leakage-Controlled Classical Pattern Recognition for Low-Resolution (24×40) Infrared Photovoltaic Fault Classification Using Domain-Specific Spatial, Texture, and Gradient Descriptors*
2. **Problem Statement:** No peer-reviewed study has systematically evaluated classical Pattern Recognition descriptors (statistical moments, GLCM, LBP, HOG, Gabor, spatial-zone contrast) with fold-fitted dimensionality reduction and classical classifiers on `InfraredSolarModules` under duplicate-aware, leakage-free splits.
3. **Research Gaps Addressed:** Gaps **A, B, C, E, I**.
4. **Research Questions:**
   - **RQ1:** Can engineered `24 × 40` spatial-thermal and texture features achieve competitive 12-class Macro-F1 and binary accuracy without deep upsampling?
   - **RQ2:** Which model-independent preprocessing (raw `[0,255]` vs. per-image percentile/z-score normalization vs. CLAHE vs. light denoising) maximizes class separability without stripping relative thermal contrast (`Offline-Module` vs. `No-Anomaly`)?
   - **RQ3:** How much do `PCA`, `LDA`, and Mutual Information selection affect generalization and CPU inference speed across `SVM`, `Random Forest`, `XGBoost/LightGBM`, and `KNN`?
5. **Research Hypotheses:**
   - **H1:** Domain-aware spatial-zone features (splitting the `24 × 40` module into 3×1 substrings for `Diode`/`Diode-Multi`, edge vs. center bands for `Vegetation`/`Shadowing`, and top-percentile hot-pixel concentration for `Cell`/`Hot-Spot`) significantly outperform generic global statistics alone.
   - **H2:** Removing cross-class duplicate conflicts and grouping near-duplicates prevents inflated variance and yields reproducible Macro-F1 estimates.
6. **Scientific Contribution:** First comprehensive, leakage-controlled classical Pattern Recognition benchmark and interpretable `24 × 40` thermal-descriptor suite on `InfraredSolarModules`.
7. **Dataset Cleaning Policy:** Keep all `20,000` original files untouched on disk; define an evaluation manifest that deduplicates the `16` within-class exact pairs (retaining 1 canonical ID per hash) and runs a sensitivity comparison excluding vs. retaining the `6` cross-class exact duplicates and `4` sub-1.1-RMSE Normal/Anomaly conflicts.
8. **Leakage Prevention Protocol:** Connected-component grouping (`file_sha256` + `dHash ≤ 1` & `RMSE ≤ 2.0`) assigned atomically to single folds in `5-fold StratifiedGroupKFold` + fixed 20% group-held-out test set; zero ID/filename exposure; all scalers/PCA/LDA/SMOTE fit strictly inside training folds.
9. **Preprocessing Methods:** Controlled ablation of (P0) Raw `[0,255]`, (P1) Per-image robust percentile scaling (`p2–p98`), (P2) Per-image z-score + global contrast preservation (mean/std retained as auxiliary features!), (P3) CLAHE (`clipLimit=2.0`, `tileGridSize=(4,4)`), (P4) `3×3` Median/Gaussian denoising.
10. **Feature Extraction Methods:** Multi-block descriptor vector: (F1) Global & robust intensity stats (mean, std, skew, kurtosis, IQR, p5/p50/p95/p99, Michelson contrast); (F2) Module-geometry spatial-zone stats (`3×1` horizontal substring profiles for `Diode`/`Diode-Multi`, `4×2` cell grid, border-vs-interior ratio); (F3) `GLCM` (`d=1,2`; `0°, 45°, 90°, 135°`: contrast, dissimilarity, homogeneity, energy, correlation); (F4) Uniform `LBP` (`R=1, P=8`; `R=2, P=16`); (F5) `HOG` (`4×4` / `8×8` cells tailored to `24×40`); (F6) `Gabor` filter bank energy/std.
11. **Dimensionality Reduction:** `StandardScaler` -> `PCA` (95%/99% variance), `LDA` (up to `C-1=11` components), and `Mutual Information` / `RF feature importance` ranking, fit strictly on train folds.
12. **Classical Models:** `SVM` (`RBF` & `Linear`, `class_weight='balanced'`), `Random Forest` (`class_weight='balanced_subsample'`), `XGBoost`/`LightGBM` (`scale_pos_weight`/sample weights), `k-NN` (cosine & Euclidean), `Logistic Regression` (multinomial).
13. **Deep Learning Models:** None in primary pipeline (literature-reported Group A DL models referenced for context; optionally 1 simple baseline check if desired, though kept purely classical here).
14. **Baseline Experiments:** Raw flattened `960`-dim pixels + Linear/RBF SVM & RF; global intensity stats only + RF.
15. **Ablation Experiments:** Preprocessing ablation (P0–P4); feature-group ablation (Stats vs. Spatial-Zone vs. GLCM vs. LBP vs. HOG vs. Combined); imbalance ablation (unweighted vs. class-weighted vs. fold-only SMOTE); duplicate/conflict sensitivity ablation.
16. **Evaluation Metrics:** Test Accuracy, Balanced Accuracy, Macro Precision/Recall/F1, Weighted F1, MCC, Cohen's Kappa, Per-class F1 (`Diode-Multi`, `Soiling`, etc.), Confusion Matrix, Feature Extraction + Inference Latency (ms/img on CPU), Model Size (MB).
17. **Statistical Analysis:** 5-fold outer CV mean ± std, 95% bootstrap confidence intervals on held-out test, McNemar's test / Wilcoxon signed-rank test across pipelines.
18. **Computational Complexity:** Very low — feature extraction ~30–90 s for 20k `24×40` images on CPU; SVM/RF/XGBoost training `< 2 min`/fold on multi-core CPU.
19. **Required Hardware:** Standard multi-core CPU workstation (`16 GB` RAM; no GPU required).
20. **Technical Difficulties:** Handcrafted `HOG`/`GLCM` window sizes on tiny `24 × 40` grids can suffer boundary effects; `Cell` vs. `Hot-Spot` and `Offline-Module` vs. `No-Anomaly` remain inherently ambiguous without RGB/temperature scale.
21. **Scope & Limitations:** Does not learn end-to-end convolutional representations directly; capped by information loss in `24×40` JPEG compression.
22. **Deadline Feasibility:** **Very High** — 100% doable within 2–3 weeks before Dec 31, 2026.
23. **Supporting Papers:** `Millendorf et al. (2020)`, `Duranay (2023)`, `Ayunts et al. (2026)` (HOG/LBP similarity), `Corley et al. (2025)` (RF baseline), `Khaleeq & Sarfraz (2026)` (deduplication).

```mermaid
flowchart LR
    A["Raw 24x40 Grayscale Dataset<br/>(20,000 images)"] --> B["Duplicate & Near-Dup Grouping<br/>(SHA-256 + dHash/RMSE Components)"]
    B --> C["StratifiedGroupKFold + Held-Out Test<br/>(Conflict Sensitivity Track)"]
    C --> D["Fold-Fitted Preprocessing<br/>(P0-P4 Ablation)"]
    D --> E["Handcrafted Features<br/>(Stats + Spatial-Zone + GLCM + LBP + HOG)"]
    E --> F["Fold-Fitted Dim Reduction<br/>(Scaler + PCA / LDA / MI)"]
    F --> G["Cost-Sensitive Classical Models<br/>(SVM, RF, XGBoost, KNN, LR)"]
    G --> H["Macro-F1, BalAcc, Per-Class F1,<br/>CPU Latency & Statistical Tests"]
```

---

## Candidate Methodology 2 — Classical vs. Deep Learning Comparative Benchmark
1. **Proposed Title:** *Classical Feature Engineering versus Native-Resolution and Upsampled Deep Learning for Low-Resolution Infrared PV Fault Classification Under Leakage-Controlled Evaluation*
2. **Problem Statement:** Researchers lack a controlled, apples-to-apples comparison between classical Pattern Recognition pipelines, native `24 × 40` compact CNNs, and upsampled `224 × 224` transfer-learning networks on identical leakage-free partitions of `InfraredSolarModules`.
3. **Research Gaps Addressed:** Gaps **A, B, D, E, F, I, J**.
4. **Research Questions:**
   - **RQ1:** Under identical duplicate-aware splits, how do engineered `24 × 40` classical features (`SVM`/`XGBoost`/`RF`) compare against native `24 × 40` compact CNNs and `224 × 224` pretrained backbones?
   - **RQ2:** Does upsampling `24 × 40` to `224 × 224` genuinely improve accuracy over native-resolution CNNs once model capacity and training-only augmentation are controlled?
   - **RQ3:** What is the accuracy-versus-efficiency trade-off (Macro-F1 vs. parameters, FLOPs, and CPU/GPU latency) across paradigms?
5. **Research Hypotheses:**
   - **H1:** Compact native-resolution CNNs (`24 × 40`) match or closely rival heavily upsampled `224 × 224` pretrained models at a fraction of FLOPs/memory, while classical `SVM`/`XGBoost` on domain-specific spatial-texture features outperform naive baselines and show lower variance on minority classes (`n=175–249`).
   - **H2:** Removing exact/near-duplicate leakage reveals the true generalization ceiling without optimistic inflation.
6. **Scientific Contribution:** First unified three-paradigm benchmark (Classical Handcrafted PR vs. Native `24×40` CNN vs. Upsampled Pretrained CNN/ViT) under identical group-aware splits, conflict policy, and imbalance-aware metrics.
7. **Dataset Cleaning Policy:** Same deterministic duplicate-group manifest (`16` within-class exact deduped; `6` cross-class + `4` near-identical Normal/Anomaly conflicts tested under strict-clean vs. raw-labeled sensitivity).
8. **Leakage Prevention Protocol:** Identical `StratifiedGroupKFold` + 20% group-held-out test partition shared across all classical and deep models; training-only augmentation & scaling; validation-only checkpoint/hyperparameter selection.
9. **Preprocessing Methods:** Model-independent ablation (raw vs. percentile/z-score vs. CLAHE) for classical & native CNN; controlled resolution ablation (`24 × 40` native vs. aspect-preserving `48 × 80` vs. square `224 × 224` bilinear/bicubic + 3-ch replication) for CNNs.
10. **Feature Extraction:** Handcrafted suite (Stats + Spatial-Zone + GLCM + LBP + HOG) for Classical; learned convolutional/attention maps for Deep Learning.
11. **Dimensionality Reduction:** `PCA` / `LDA` / `MI` (classical branch, fit on train fold).
12. **Classical Models:** `RBF-SVM`, `Random Forest`, `XGBoost` (or `HistGradientBoosting`), `k-NN`.
13. **Deep Learning Models:** (a) Native `24 × 40 × 1` compact CNN (e.g., lightweight residual/depthwise or differential-conv CNN); (b) Upsampled pretrained `MobileNetV3-Small/Large`, `ResNet-18`, `EfficientNet-B0`, and `Swin-Tiny` (ImageNet weights, staged fine-tuning).
14. **Baseline Experiments:** Majority/stratified dummy, raw pixel + RF, unaugmented native CNN, standard ImageNet transfer without class weighting.
15. **Ablation Experiments:** Native `24 × 40` vs. upsampled `224 × 224`; class-weighted CE vs. Logit Adjustment / Focal Loss vs. train-only geometric aug; classical vs. DL per-class error profiles.
16. **Evaluation Metrics:** Accuracy, Balanced Accuracy, Macro-F1, Weighted F1, MCC, ROC-AUC, PR-AUC, Per-class F1, Confusion Matrices, Params, FLOPs, Model Size, CPU & GPU inference latency.
17. **Statistical Analysis:** 5-seed / 5-fold mean ± std, McNemar's test comparing best Classical vs. best Native CNN vs. best Pretrained Backbone.
18. **Computational Complexity:** Moderate — classical runs in minutes on CPU; compact `24×40` CNN trains in ~2–5 min/run on GPU; `224×224` backbones require ~15–30 min/run on a single GPU.
19. **Required Hardware:** Single mid-range NVIDIA GPU (`8–16 GB` VRAM, or Google Colab/Kaggle T4) + 16 GB RAM CPU.
20. **Technical Difficulties:** Hyperparameter parity between classical grid-search and deep learning schedules; GPU runtime budget if running 5 seeds across all `224×224` models (mitigated by 5-run budget on top 2 backbones + 5-fold CV on classical/native CNN).
21. **Scope & Limitations:** Focuses on single-label 12-class & binary tasks; excludes object detection/segmentation (unsupported by dataset).
22. **Deadline Feasibility:** **High** — well-scoped for completion before Dec 31, 2026 if deep models are limited to 3–4 representative architectures.
23. **Supporting Papers:** `Ayunts et al. (2025, 2026)`, `Azimidokht et al. (2026)`, `Dişken (2026)`, `Rahman et al. (2026)`, `Qader & Albalooshi (2025)`, `Duranay (2023)`.

```mermaid
flowchart TD
    A["InfraredSolarModules (20k, 24x40)"] --> B["Duplicate/Near-Dup Group Partitioning<br/>(Shared Identical Splits)"]
    B --> C1["Track 1: Classical PR<br/>Fold-Fitted Norm/CLAHE -> Stats+Spatial+GLCM+LBP+HOG<br/>-> PCA/LDA -> SVM / RF / XGBoost"]
    B --> C2["Track 2: Native 24x40 DL<br/>Compact 1-Ch CNN (Logit-Adj / Train-Only Aug)"]
    B --> C3["Track 3: Upsampled 224x224 DL<br/>ResNet-18 / EfficientNet-B0 / Swin-Tiny"]
    C1 --> D["Unified Held-Out Test Evaluation<br/>Macro-F1, BalAcc, McNemar Test, FLOPs & CPU/GPU Latency"]
    C2 --> D
    C3 --> D
```

---

## Candidate Methodology 3 — Hybrid Handcrafted + Native CNN Feature Fusion
1. **Proposed Title:** *Hybrid Fusion of Domain-Specific Spatial-Thermal Handcrafted Descriptors and Native-Resolution Convolutional Representations for Imbalanced PV Fault Classification*
2. **Problem Statement:** Compact native-resolution CNNs capture local learned motifs but may overlook explicit module-geometry ratios (1/3 vs. 2/3 diode bands, border occlusion, robust percentile skew) on `960`-pixel inputs, whereas pure handcrafted features miss non-linear spatial combinations.
3. **Research Gaps Addressed:** Gaps **A, C, E, F, G**.
4. **Research Questions:**
   - **RQ1:** Does fusing `24 × 40` domain-specific spatial-thermal features with native CNN embeddings improve 12-class Macro-F1 (especially on `Diode-Multi`, `Soiling`, `Hot-Spot`) over either branch alone?
   - **RQ2:** Is late fusion (calibrated stacking / SVM-on-concatenated-features) or mid-level neural feature fusion more effective under `57.14:1` imbalance?
5. **Research Hypotheses:**
   - **H1:** Concatenating standardized spatial-texture descriptors with compact `24 × 40` CNN penultimate embeddings improves minority-class separation (`Macro-F1`) over CNN-only and handcrafted-only baselines.
6. **Scientific Contribution:** A lightweight, domain-grounded hybrid representation tailored specifically to `24 × 40` grayscale PV thermography without `224 × 224` upsampling overhead.
7. **Dataset Cleaning & Leakage Prevention:** Same duplicate/conflict-aware `StratifiedGroupKFold` + held-out test set; CNN trained strictly on inner training fold before extracting out-of-fold embeddings for fusion classifier to avoid overfitting leakage!
8. **Preprocessing & Feature Extraction:** Percentile/z-score normalization + Spatial-Zone/GLCM/LBP/HOG features + `24 × 40 × 1` compact residual/differential CNN embeddings.
9. **Dimensionality Reduction & Models:** `PCA` on handcrafted block; `Linear/RBF SVM`, `XGBoost`, or MLP fusion head with `Logit Adjustment` / class-weighted loss.
10. **Baselines & Ablations:** Handcrafted-only vs. Native-CNN-only vs. Late-Stacking Fusion vs. Joint End-to-End Hybrid Fusion; Logit Adjustment vs. standard CE.
11. **Metrics & Stats:** Macro-F1, Balanced Accuracy, ECE (calibration), Per-class F1, 5-run mean ± std, paired bootstrap / McNemar test.
12. **Complexity, Hardware & Feasibility:** Moderate–High complexity (requires careful out-of-fold embedding extraction to avoid stacking leakage); **Feasible** before Dec 31, 2026 on 1 GPU, though higher implementation risk than Methodologies 1 & 2.
13. **Supporting Papers:** `Duranay (2023)`, `Wang et al. (2026)`, `Azimidokht et al. (2026)`, `Dişken (2026)`.

```mermaid
flowchart LR
    A["Duplicate-Aware Train/Test Split"] --> B["Train-Fold Native 24x40 CNN"]
    A --> C["Train-Fold Handcrafted Features<br/>(Spatial-Zone + GLCM + LBP + HOG)"]
    B -->|"OOF Embeddings + PCA"| D["Feature-Level or Stacking Fusion"]
    C -->|"Scaler + PCA"| D
    D --> E["Cost-Sensitive Fusion Head<br/>(SVM / XGBoost / Logit-Adj MLP)"]
    E --> F["Macro-F1, BalAcc, ECE & Ablation"]
```

---

## Candidate Methodology 4 — Two-Stage Hierarchical Screening & Fault Diagnosis
1. **Proposed Title:** *Leakage-Controlled Two-Stage Hierarchical Photovoltaic Fault Classification: Binary Anomaly Screening Followed by Imbalance-Aware Fine-Grained Diagnosis*
2. **Problem Statement:** `No-Anomaly` accounts for `50%` of `InfraredSolarModules`, dominating flat 12-class objectives, yet `Ayunts et al. (2026)` only evaluated hierarchical classification after dropping `Offline-Module` and merging multi-variants into 8 classes.
3. **Research Gaps Addressed:** Gaps **A, D, E, H**.
4. **Research Questions:**
   - **RQ1:** Does decoupling Stage 1 (`No-Anomaly` vs. `Anomaly`) from Stage 2 (`11` anomaly subclasses) improve 12-class Macro-F1 on the *unmodified* 12-class taxonomy compared to flat 12-class classification?
   - **RQ2:** How severely do `Offline-Module` vs. `No-Anomaly` false negatives bottleneck Stage 1 recall, and can a confidence-gated Stage 1 routing reduce error propagation?
5. **Research Hypotheses:**
   - **H1:** Soft probability routing (`P(Anomaly) × P(Fault_k | Anomaly)`) with threshold calibration outperforms hard gating and flat 12-class training on minority anomaly recall.
6. **Scientific Contribution:** Evaluates hierarchical vs. flat classification on the *exact* 12-class leakage-controlled benchmark (both Classical `SVM`/`XGBoost` and Compact Native CNN variants).
7. **Cleaning, Leakage, Preprocessing & Models:** Same duplicate-aware grouped splits; Stage 1 binary classifier (`SVM`/`XGBoost` or native `24×40` DiffConv/CNN) + Stage 2 11-class fault classifier (`XGBoost`/`SVM`/`MobileNetV3` or `CNN` with Logit Adjustment).
8. **Metrics & Stats:** Stage 1 ROC-AUC/PR-AUC/F1, Stage 2 11-class Macro-F1, End-to-End 12-class Macro-F1, error-propagation decomposition, 5-run mean ± std.
9. **Feasibility:** **High** before Dec 31, 2026.
10. **Supporting Papers:** `Ayunts et al. (2026)`, `da Silveira Junior et al. (2025)`, `Dişken (2026)`, `Aksoy (2025)`.

```mermaid
flowchart TD
    A["24x40 Input (Clean Grouped Split)"] --> B["Stage 1: Binary Screener<br/>(No-Anomaly vs. Anomaly)"]
    B -->|"Predicted Normal"| C["No-Anomaly Output"]
    B -->|"Predicted Anomaly / Soft Route"| D["Stage 2: 11-Class Fault Classifier<br/>(Imbalance-Aware SVM / XGBoost / CNN)"]
    D --> E["Joint 12-Class Posterior &<br/>Error-Propagation Audit"]
```

---

## Candidate Methodology 5 — Unsupervised Nominal Screening + Calibrated Lightweight Classifier
1. **Proposed Title:** *Unsupervised Nominal-Baseline Anomaly Detection and Label-Noise Sensitivity Auditing in Low-Resolution Infrared Solar Module Imagery*
2. **Problem Statement:** `0/39` verified papers evaluated pure unsupervised one-class anomaly detection trained solely on `No-Anomaly` modules, and `0/28` quantified how the `6` cross-class duplicate conflicts and `4` Normal/Anomaly near-duplicate conflicts distort classifier metrics.
3. **Research Gaps Addressed:** Gaps **A, B, E, J**, plus the **Unsupervised Anomaly Detection** gap.
4. **Research Questions:**
   - **RQ1:** Can classical one-class detectors (`One-Class SVM`, `Isolation Forest`, `GMM`, `PCA reconstruction error`) trained solely on nominal `No-Anomaly` thermal features reliably flag out-of-distribution PV anomalies?
   - **RQ2:** How sensitive are binary and 12-class supervised benchmarks to retaining vs. quarantining exact/near-duplicate cross-class conflicts?
5. **Research Hypotheses:**
   - **H1:** Pure unsupervised anomaly detectors struggle on `Offline-Module` and `Shadowing` due to wide nominal brightness variance (`mean 10.7–250.9`), whereas relative spatial-contrast features improve nominal boundary tightness.
6. **Scientific Contribution:** First pure unsupervised anomaly baseline + quantitative label-noise/conflict sensitivity audit on `InfraredSolarModules`.
7. **Models & Protocol:** Train `One-Class SVM`, `Isolation Forest`, `GMM`, `PCA reconstruction` on `No-Anomaly` training fold *only*; test on full held-out Normal + 11 Anomaly subclasses (AUROC, AUPRC, per-subclass detection rate); pair with lightweight supervised multiclass model (`RF`/`SVM`/`MobileNetV3`) under raw vs. conflict-quarantined regimes.
8. **Feasibility:** **Very High** on CPU within 2 weeks before Dec 31, 2026, though pure unsupervised AUROC may be modest relative to supervised baselines.
9. **Supporting Papers:** `Millendorf et al. (2020)` (Milestone 2: out-of-taxonomy detection), `Dişken (2026)` (supervised OC-Softmax), `Ayunts et al. (2026)` (`Offline-Module` overlap).

```mermaid
flowchart LR
    A["Duplicate-Aware Split"] --> B["No-Anomaly Train Fold Only"]
    B --> C["Spatial-Contrast & Texture Features<br/>+ Fold-Fitted Scaler/PCA"]
    C --> D["Unsupervised One-Class Detectors<br/>(OC-SVM, Isolation Forest, GMM, PCA-Recon)"]
    D --> E["Held-Out Normal + 11 Faults<br/>(AUROC, AUPRC, Subclass Recall)"]
    A --> F["Raw vs. Conflict-Quarantined<br/>Sensitivity Evaluation"]
```
