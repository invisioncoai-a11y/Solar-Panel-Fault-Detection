# Class Imbalance Experiment Plan (`E5`)

**Phase:** Phase 3 Specification (Executed in Phase 7 & Phase 8)

---

## 1. Scientific Motivation
`InfraredSolarModules` has a `57.14:1` imbalance ratio in 12-class classification (`No-Anomaly = 10,000` vs. `Diode-Multi = 175`, `Soiling = 204`, `Hot-Spot-Multi = 246`, `Hot-Spot = 249`). Many prior papers either omitted Macro-F1 (hiding minority failure behind majority-driven Overall Accuracy) or applied SMOTE **before splitting** (invalidating test evaluation via synthetic cross-split leakage).

---

## 2. Controlled Imbalance Arms (Strictly Inside Train / CV Training Fold)

| Arm ID | Strategy | Exact Formulation | Applicability | Contamination Guard |
| :--- | :--- | :--- | :--- | :--- |
| **`IMB-0`** | **None (Unweighted Natural Priors)** | Unweighted CE loss; `class_weight=None` | Classical & DL | Preserves natural calibration; baseline reference. |
| **`IMB-1`** | **Train-Only Inverse Class Weighting** | $w_c = \frac{N_{\text{train}}}{K \cdot N_{\text{train}, c}}$ | Classical (`class_weight='balanced'`) & DL (`WCE`) | Computed strictly from active training split/fold. |
| **`IMB-2`** | **Square-Root Dampened Weights / Balanced Focal Loss** | $w_c^{\text{sqrt}} = \sqrt{\frac{N_{\text{train}}}{K \cdot N_{\text{train}, c}}}$; Focal $\gamma = 2.0$ | DL (`PVNativeCNN`, `ResNet18`) & sample-weighted Classical | Prevents excessive majority precision collapse. |
| **`IMB-3`** | **Train-Fold-Only SMOTE** | `SMOTE(random_state=42)` on standardized `F_all_core` inside `imblearn.pipeline.Pipeline` | Classical (`LogReg`, `RBF-SVM`, `RF`) | **NEVER** applied before splitting; `val` and `test` remain strictly real unsampled images! |

---

## 3. Diagnostic Evaluation Focus
Report both **Macro-F1** and a dedicated **Minority-4 Class Summary** (`Diode-Multi`, `Soiling`, `Hot-Spot-Multi`, `Hot-Spot`), alongside Majority Precision (`No-Anomaly` False Positive Rate) and **Expected Calibration Error (ECE)** / Brier Score to capture precision-recall-calibration trade-offs cleanly.
