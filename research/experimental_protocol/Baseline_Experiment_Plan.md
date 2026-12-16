# Baseline Experiment Plan (`E0` and `E1`)

**Phase:** Phase 3 Specification (Executed in Phase 4 / Phase 6)

---

## 1. `E0`: Data Leakage Impact Quantification

### Objective
Empirically measure the optimistic bias caused by uncleaned duplicates (`22` exact pairs) and near-duplicate block adjacency (`69` pairs at `RMSE <= 2.0`) relative to our `clean_19972` similarity-group split.

### Experimental Arms
1. **Arm `E0-A` (Naive Raw Benchmark Proxy):** Stratified `70/15/15` split directly on `20,000` images (leaving exact duplicates and near-duplicates free to cross `train`/`test`).
2. **Arm `E0-B` (Exact-Dedup Only):** Stratified `70/15/15` split on `clean_19972` without near-duplicate grouping.
3. **Arm `E0-C` (Full Leakage-Controlled Primary Track):** `clean_19972` partitioned with constrained stratified near-duplicate connected-component grouping (`RMSE <= 2.0`).

### Fixed Reference Models
- Classical Linear: `LogisticRegression` on `P1 + raw_960`.
- Classical Non-Linear: `RandomForestClassifier` on `P1 + F_all_core`.
- Native Neural: `PVNativeCNN` (`1x40x24`, `P1`).

### Expected Deliverable
Report $\Delta\text{Acc}$ and $\Delta\text{Macro-F1}$ between `E0-A` and `E0-C`, plus exact overlap audit counts on `E0-A` test predictions.

---

## 2. `E1`: Raw-Pixel Classical Baselines

### Objective
Establish transparent null baselines for **Task A (Binary)** and **Task B (12-Class)** on `clean_19972` using raw `960`-dim pixel vectors (`F1`) before introducing any domain-specific feature engineering or deep CNN spatial convolutions.

### Evaluated Models
- `CM-01`: `LogisticRegression` (`P0` and `P1`, with `StandardScaler`).
- `CM-02`: `LinearSVC` & `SVC(kernel='rbf')`.
- `CM-03`: `RandomForestClassifier` (`n_estimators=300`).
- `CM-04`: `KNeighborsClassifier` (`k in {3, 5, 11}`, Euclidean & Cosine).
- Optional Sanity Baselines: `DummyClassifier(most_frequent / stratified)` and `GaussianNB`.

### Acceptance Gate (for Phase 6)
All baseline models produce serialized `RunResult` JSON files, `12x12` confusion matrices, `Task A` ROC/PR curves, and complete CPU wall-clock timings on the identical `clean_19972` Test manifest.
