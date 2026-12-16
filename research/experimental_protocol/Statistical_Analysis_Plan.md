# Statistical Analysis Plan

**Phase:** Phase 3 Specification (Executed in Phase 7–9)

---

## 1. Variance & Confidence Interval Estimation

### 1.1 Multi-Seed Variance (`DL` & Stochastic Classical Ensembles)
- Every primary neural and stochastic model run evaluates `3` deterministic seeds (`42, 102, 202`, expandable to `5` for `E8` finalists), reporting **`mean ± std`** across seeds on the locked `15%` Test set (and across `5` `StratifiedGroupKFold` training folds for classical CV selection).

### 1.2 Stratified Bootstrap 95% Confidence Intervals (Test Set)
- On the locked `Test (15%)` partition (`~2,996` samples), compute `B = 1,000` stratified bootstrap resamples (`seed=42`, preserving class counts in each resample).
- Report percentile `95% CI` `[Q_0.025, Q_0.975]` for `Macro-F1`, `Balanced Accuracy`, `Overall Accuracy`, and `Task A ROC-AUC` for every `E8` finalist model.

---

## 2. Formal Pairwise Hypothesis Testing (`E8` Comparisons)

Because models are evaluated on the **exact same `clean_19972` Test items**:

1. **McNemar's Exact / Continuity-Corrected Test (Classification Correctness):**
   - Construct the $2 \times 2$ contingency table $(n_{00}, n_{01}, n_{10}, n_{11})$ comparing per-sample correctness of Model $A$ vs. Model $B$ on the `Test` set.
   - Use exact binomial McNemar when $n_{01} + n_{10} < 25$; continuity-corrected $\chi^2$ otherwise.
2. **Paired Bootstrap Difference Test for `Macro-F1`:**
   - Compute $\Delta \text{Macro-F1}^{(b)} = \text{Macro-F1}_A^{(b)} - \text{Macro-F1}_B^{(b)}$ across `B = 2,000` paired stratified bootstrap resamples of `Test` predictions.
   - Conclude statistical superiority if the `95% CI` of $\Delta \text{Macro-F1}$ excludes `0` (`p_two_sided < 0.05` after correction).
3. **5-Fold Cross-Validation Paired Comparison (Classical Feature/Model Ablations):**
   - Use paired Wilcoxon signed-rank test or Nadeau-Bengio corrected paired t-test across shared `StratifiedGroupKFold` CV folds for `E2` and `E4`.
4. **Multiple-Comparison Family-Wise Error Control:**
   - Apply **Holm-Bonferroni step-down adjustment** ($\alpha = 0.05$) across each hypothesis family (`H1..H7`) rather than claiming raw unadjusted p-values.

---

## 3. Effect Size & Practical Significance
Statistical significance alone ($p < 0.05$) with `N ~ 3,000` test items can detect tiny `<0.2%` differences. Report practical effect size alongside significance:
- $\Delta \text{Macro-F1} \ge +1.0$ percentage point, OR
- Equivalent accuracy at $\ge 10\times$ lower parameter/FLOP count on the Pareto efficiency frontier.
