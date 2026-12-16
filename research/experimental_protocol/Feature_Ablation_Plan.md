# Feature Engineering & Dimensionality Reduction Ablation Plan (`E2` and `E4`)

**Phase:** Phase 3 Specification (Executed in Phase 7)

---

## 1. Objective
Quantify individual and cumulative discriminative contributions of domain-engineered PV thermal descriptors (`F2–F8`) relative to raw pixels (`F1 = 960`), evaluate redundancy pruning and subspace projection (`PCA`, `LDA`), and verify interpretability against known PV thermal fault physics.

---

## 2. Stage 1 (`E2`): Full Domain Feature Benchmark vs Raw Pixels
Compare `F1 (raw_960)` against `F_all_core` (`F2 + F3 + F4 + F5 + F6 + F7`, `379` dims) across `CM-01..CM-04` (and optional `CM-05..CM-09`) on `StratifiedGroupKFold(5)` inside Train and locked Test.

---

## 3. Stage 2 (`E4-A`): Single-Group & Leave-One-Group-Out (LOGO) Ablation
Run systematic `5-fold StratifiedGroupKFold` CV inside Train across:
1. **Individual Feature Groups Alone:**
   - `F2 (global_stats, 18)`
   - `F3 (hist_features, 19)`
   - `F4 (spatial_zoning, 52)`
   - `F5 (texture: GLCM+LBP+Gabor, 56)` (plus internal GLCM / LBP / Gabor breakdown)
   - `F6 (gradient_hog, 208)`
   - `F7 (thermal_blob, 26)`
   - `F8 (frequency, 32)` [optional addition test]
2. **Leave-One-Group-Out (`F_all_core \ F_i`):** Identify critical non-redundant groups (`Delta CV Macro-F1` when removed) vs. redundant groups.

---

## 4. Stage 3 (`E4-B`): Feature Selection & Subspace Projection Ablation
Using the best domain feature pool from `E4-A`, compare inside `5-fold StratifiedGroupKFold`:
- **Baseline:** `StandardScaler + VarianceThreshold(1e-8)` (`full dim`).
- **Correlation Pruning:** Drop pairs with $|r| > 0.95$ (`0.90` sensitivity).
- **Mutual Information Top-K:** `K in {50, 100, 150, 250}`.
- **PCA Subspaces:** Retained variance `{0.90, 0.95, 0.99}` on `raw_960` AND on `F_all_core`.
- **LDA Subspace Projection:** `d = 11` (for 12-class) / `d = 1` (for Binary) feeding `KNN`, `RBF-SVM`, and `LogReg` vs. standalone `LinearDiscriminantAnalysis` generative classifier.

---

## 5. Interpretability Outputs
Export top-20 ANOVA F-score, Mutual Information, Random Forest Gini/Permutation importance rankings, and class-wise mean feature radar charts linking discriminative features directly to PV failure modes.
