# Unified Research Methodology

**Title:** *Leakage-Aware Domain-Specific Pattern Recognition for Low-Resolution Infrared Photovoltaic Fault Classification: A Controlled Comparison of Classical Machine Learning and Deep Learning*  
**Course:** Pattern Recognition (Master's Level), Yarmouk University  
**Phase:** Phase 3 — Design Specification Only  

---

## 1. Methodological Synthesis (Methodology 1 + Methodology 2)

This research integrates the two top-ranked methodologies identified in Phase 2 (`Candidate_Research_Methodologies.md` and `Methodology_Decision_Matrix.csv`):

1. **Pillar 1 — Data Integrity & Leakage-Controlled Evaluation (`Methodology 1`):**
   - Resolves all `22` exact duplicate pairs (`16` within-class excess + `6` conflicting cross-class pairs removed -> `clean_19972`), groups near-duplicates (`RMSE <= 2.0` connected components) prior to `70/15/15` constrained stratified splitting, and enforces strict `train`-only fitting across preprocessing, scaling, feature selection, PCA/LDA, and oversampling.
2. **Pillar 2 — Domain-Specific Classical Pattern Recognition (`Methodology 1`):**
   - Extracts explicit, interpretable PV thermal descriptors (`global_stats`, `hist_features`, `spatial_zoning`, `texture`, `gradient_hog`, `thermal_blob`, optional `frequency`) engineered specifically for `24x40` infrared PV module physics, contrasted systematically against raw `960`-dim pixels and PCA/LDA subspaces across `LogReg`, `SVM`, `Random Forest`, and `KNN` (plus optional `LDA`, `NB`, `GBDT`).
3. **Pillar 3 — Fair, Controlled Deep Learning Comparison (`Methodology 2`):**
   - Evaluates a native `1x40x24` compact CNN (`PVNativeCNN`, optional `PVNativeCBAMCNN`) alongside controlled `224x224` transfer learning (`ResNet-18` square warp vs. aspect-preserving padded, optional `MobileNetV3`/`EfficientNet-B0`, and transparent approximate `SolarAttnNet` note) under **identical data splits, identical class weights/losses, and identical evaluation metrics**.

---

## 2. Dual Task Formulation

### Task A: Binary Fault Detection (`C = 2`)
- **Label Mapping:** `No-Anomaly` (`10,000` raw / `9,992` clean est. exact verification in Phase 4) $\to$ Class `0 (Normal)`; union of all 11 fault categories $\to$ Class `1 (Anomaly)`.
- **Natural Balance:** Roughly `50% / 50%` (after exact duplicate cleaning).
- **Primary Metrics:** `F1 (Anomaly)`, `ROC-AUC`, `PR-AUC`, `Balanced Accuracy`, `Sensitivity (Fault Recall)` at fixed false-alarm rates.

### Task B: Fine-Grained 12-Class Fault Classification (`C = 12`)
- **Classes (`0–11`):** `No-Anomaly`, `Cell`, `Cell-Multi`, `Cracking`, `Diode`, `Diode-Multi`, `Hot-Spot`, `Hot-Spot-Multi`, `Offline-Module`, `Shadowing`, `Soiling`, `Vegetation`.
- **Imbalance Ratio:** `57.14:1` (`10,000` vs `175` raw).
- **Primary Metrics:** **Macro-F1** (treats every fault class equally regardless of prevalence) and **Balanced Accuracy**; secondary metrics include Weighted-F1, MCC, Macro-PR-AUC, Overall Accuracy, and full `12x12` Confusion Matrix + per-class Precision/Recall/F1/Support.

---

## 3. End-to-End Experimental Pipeline Flow

```
Raw Dataset (20,000) --[Integrity Filter]--> clean_19972
                                               |
                     [Near-Dup Graph RMSE<=2.0 + Constrained Stratified 70/15/15 Split]
                     /                         |                          \
              Train (70%)                   Val (15%)                   Test (15%, Locked)
           /               \                   |                            |
  Classical Path        DL Path       Model/HP Selection           Single Final Eval
  (5-fold SGKF CV      (Fit on Train   & Threshold Check          + Bootstrap 95% CIs
   inside Train)        EarlyStop Val)                            + McNemar / Wilcoxon
           \               /                   |                            /
            +------ Standardized Prediction / RunResult Contract ----------+
                                               |
                  Evaluation_Core & Visualization_Core (Comparable Pareto & Ablation Tables)
```

---

## 4. Class Imbalance Policy (No Test Contamination)

- **Default Primary Setting:** Class-weighted loss / `class_weight='balanced'` computed solely from `train` counts, preserving natural `15%` Val and `15%` Test distributions.
- **Controlled Imbalance Ablation (`E5`):** Compares `(1) No Compensation`, `(2) Train-Only Class Weights`, `(3) Focal Loss / Square-Root Dampened Weights`, and `(4) Classical Train-Fold-Only SMOTE` (applied strictly inside `train` / CV training folds, **never** on `val`, `test`, or full dataset prior to splitting — directly correcting the literature's pervasive pre-split oversampling flaw).

---

## 5. Statistical Rigor & Model Selection Criteria

- No winner is declared from a single point accuracy number. Model comparisons evaluate:
  1. Multi-seed consistency (`3` or `5` seeds for stochastic DL & RF training on fixed/multi-seed checks).
  2. `1,000`-resample stratified bootstrap `95%` confidence intervals on Test Macro-F1 and Accuracy.
  3. Paired McNemar tests (with Holm-Bonferroni correction) on identical `Test` predictions.
  4. Cost-Effectiveness Pareto frontier (`Test Macro-F1` vs. `Parameters`, `FLOPs`, and `ms/image` CPU/GPU inference time).
