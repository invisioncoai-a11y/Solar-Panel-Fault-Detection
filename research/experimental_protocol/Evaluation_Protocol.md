# Standardized Evaluation Protocol

**Phase:** Phase 3 Specification (Executed via `Evaluation_Core` across Phases 6–9)

---

## 1. Metric Definitions and Computation Rules

All predictions—whether classical (`predict_proba`) or deep learning (`softmax(logits)`)—pass through a single standardized `PredictionRecord` -> `EvaluationMetrics` pipeline in `Evaluation_Core`.

### 1.1 Task A (Binary: `0 = Normal`, `1 = Anomaly`)
- **Primary Metrics:**
  - `f1_anomaly` (`pos_label=1`) and `macro_f1`
  - `roc_auc` (exact area under ROC using positive-class probabilities)
  - `pr_auc` (Average Precision for Anomaly class)
  - `balanced_accuracy`
- **Operational Operating-Point Metrics:**
  - `sensitivity_anomaly` (Fault Recall = TP / (TP + FN)) and `specificity_normal` (TN / (TN + FP))
  - `mcc` (Matthews Correlation Coefficient)
  - Calibration: `brier_score` and `ece` (10-bin Expected Calibration Error).

### 1.2 Task B (12-Class: `0..11`)
- **Primary Metrics (Ranking & Selection):**
  1. **`macro_f1`**: $\frac{1}{12} \sum_{c=0}^{11} \text{F1}_c$ (`zero_division=0`) — primary benchmark metric preventing `No-Anomaly` (`50%`) from masking minority failures.
  2. **`balanced_accuracy`**: $\frac{1}{12} \sum_{c=0}^{11} \text{Recall}_c$.
- **Secondary Aggregate Metrics:**
  - `overall_accuracy` (reported explicitly **for historical literature comparison only**, never in isolation)
  - `weighted_f1`
  - `mcc_multiclass`
  - `macro_pr_auc` and `ovr_macro_roc_auc`
  - `top2_accuracy` (diagnoses near-adjacent confusion e.g. `Cell` vs `Cell-Multi`, `Hot-Spot` vs `Hot-Spot-Multi`).
- **Granular Diagnostics (Mandatory for Every Published Finalist):**
  - Full `12 x 12` raw and row-normalized Confusion Matrices.
  - Per-class table (`Precision`, `Recall`, `F1`, `Support`) for all 12 classes.
  - Error Breakdown Audit: `False Negative Rate` (fault predicted as `No-Anomaly`), `False Alarm Rate` (`No-Anomaly` predicted as fault), and `Inter-Fault Semantic Confusion` (e.g., `Hot-Spot` vs `Hot-Spot-Multi`, `Cell` vs `Cell-Multi`).

---

## 2. Computational Cost & Efficiency Metrics

For every evaluated run (`CM-*` and `DL-*`), log:
1. Feature extraction time (`ms/image` CPU, when classical).
2. Preprocessing/resize time (`ms/image`).
3. Training wall-clock time (`s`) and hardware descriptor (`CPU` / `GPU`).
4. Model parameter count (DL) / stored model disk footprint (`MB`).
5. Inference throughput & latency (`batch=1` and `batch=64`, `ms/image`, warmup excluded, averaged over `>=100` batches or full test pass).

---

## 3. Anti-Leakage Evaluation Rules
- Test set evaluation writes immutable JSON/CSV outputs under `Results/experiments/<exp_id>/<run_id>/`.
- No threshold or hyperparameter tuning is permitted using `Test (15%)` labels; any decision-threshold calibration for Task A uses `Val (15%)` or `Train-CV` probabilities only.
