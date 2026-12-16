# Leakage-Aware Splitting Protocol

**Project:** Leakage-Aware Domain-Specific Pattern Recognition for Low-Resolution Infrared Photovoltaic Fault Classification  
**Phase:** Phase 3 — Research Methodology, Experimental Protocol, and Layered Software Architecture Design  
**Status:** Design Specification Only (No splits materialized in Phase 3)

---

## 1. Purpose and Leakage Threat Model

Phase 1 dataset inspection established four concrete data-leakage vectors in `InfraredSolarModules` (`20,000` images, `24x40` grayscale uint8 JPEG, `12` classes):

1. **Exact Duplicate Leakage (`22` pairs):**
   - `16` within-class exact duplicate pairs (`32` rows): identical SHA-256 pixel/file payloads appearing twice within the same class. Naive random splitting can place one copy in `train` and the identical copy in `val` or `test`.
   - `6` cross-class conflicting exact duplicate pairs (`12` rows: `161/4518`, `450/7484`, `483/6888`, `543/5171`, `1124/7387`, `3915/7027`): identical images carrying contradictory ground-truth labels.
2. **Near-Duplicate Leakage:**
   - `4` near-duplicate pairs at `RMSE <= 1.0`.
   - `69` near-duplicate candidate pairs at `RMSE <= 2.0`.
   - `7,364` near-duplicate candidate pairs at `RMSE <= 5.0` (verified in `Near_Duplicate_Candidates.csv` / `Dataset_Summary.json`).
3. **Numeric ID Contiguous Block & Adjacency Correlation:**
   - Numeric image IDs are arranged in strict contiguous class-specific blocks (`Offline-Module` `0–826`, `Diode-Multi` `827–1001`, ..., `No-Anomaly` `10000–19999`), and adjacent IDs exhibit elevated image similarity. Splitting naively by raw ID order causes catastrophic class and scene leakage.
4. **Absence of Physical Provenance Metadata (Scope Boundary):**
   - `InfraredSolarModules` contains **no GPS coordinates, no solar farm ID, no flight ID, no timestamp, no physical module ID, and no EXIF metadata** (`0` EXIF records). Images originate from both UAVs and manned aircraft without per-image sensor tags.
   - **Critical Methodological Honesty Principle:** Because physical farm/flight/module identifiers do not exist, **no split method can certify farm-level or flight-level disjointness**. Our protocol guarantees **image-identity disjointness** (exact duplicates resolved) and **similarity-cluster disjointness** (near-duplicate connected components grouped), while explicitly disclaiming farm/flight-level generalization claims.

---

## 2. Two-Track Splitting Architecture

To enable both exact benchmark comparability against prior literature and strict leakage-controlled scientific evaluation, Phase 4+ defines two explicitly separated splitting tracks:

### 2.1 Primary Benchmark Track: `70 / 15 / 15` Stratified Similarity-Group Split (`clean_19972`)
- **Input Pool:** `19,972` unique, non-conflicting images (`20,000 - 16 within-class excess duplicates - 12 cross-class conflicting duplicates`).
- **Proportions:** `70%` Train (`~13,980`), `15%` Validation (`~2,996`), `15%` Test (`~2,996`).
- **Group Construction (Connected Components of Near-Duplicates):**
  - Build an undirected similarity graph $G = (V, E)$ over the `19,972` images where $(u, v) \in E$ if pixel `RMSE(u, v) <= tau_group`.
  - Default primary threshold: `tau_group = 2.0` (`69` candidate pairs in raw dataset, forming tight connected components without collapsing distinct modules into giant components as `RMSE <= 5.0` with `7,364` pairs would).
  - Secondary sensitivity audit threshold: `tau_group = 1.0` (`4` candidate pairs) and `tau_group = 3.0` (logged diagnostically in Phase 4 to verify connected-component sizes remain tractable across minority classes).
  - Assign a unique `group_id` to every connected component in $G$; singleton images receive their own unique `group_id`.
- **Why Constrained Stratified Group Assignment Beats Naive `GroupShuffleSplit`:**
  - `InfraredSolarModules` exhibits a `57.14:1` multiclass imbalance ratio (`No-Anomaly = 10,000` vs. `Diode-Multi = 175`).
  - Naive `sklearn.model_selection.GroupShuffleSplit` does **not** stratify by class label, which can starve `Diode-Multi` (`175` samples => `~26` in val and `~26` in test) or severely distort minority class proportions across `70/15/15` partitions.
  - Therefore, primary `70/15/15` partitioning uses **Constrained Stratified Group Splitting** (implemented via two-stage `StratifiedGroupKFold` approximation or deterministic greedy stratified bin-packing over `group_id`s using dominant/unique class strata, seeded with `seed = 42`):
    1. Split `(100%) -> Train (70%) + Holdout (30%)` preserving class proportions and zero shared `group_id`s (e.g., via `StratifiedGroupKFold` or greedy stratified group balancer targeting `0.70 / 0.30` per class).
    2. Split `Holdout (30%) -> Val (15%) + Test (15%)` preserving class proportions and zero shared `group_id`s (`0.50 / 0.50` of Holdout).
- **Binary Task Consistency (`Task A`):**
  - Derived deterministically from the **exact same sample-to-split assignment** as `Task B` (12-class) by mapping `No-Anomaly -> 0 (Normal)` and all 11 fault classes `-> 1 (Anomaly)`. Thus no test image in Task A can ever appear in Task B training or vice versa.

### 2.2 Secondary Classical Cross-Validation Track: Training-Only `StratifiedGroupKFold` (`k = 5`)
- **Scope:** Executed **strictly inside the `70%` Train partition** (`~13,980` images) for classical hyperparameter tuning, feature selection stability, and variance estimation; the `15%` Val and `15%` Test partitions remain completely untouched during CV.
- **Algorithm:** `sklearn.model_selection.StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `group_id` and stratified by 12-class label.
- **Zero-Leakage Guarantee:** All fitted transforms (`StandardScaler`, variance/correlation filters, Mutual Information selector, PCA, LDA, SMOTE/class weights if evaluated inside imbalance experiments) are fit strictly on each CV training fold (`4/5` of Train) and evaluated on the held-out CV fold (`1/5` of Train).

### 2.3 Sensitivity Reference Track: Raw `20,000` Stratified Split (Unfiltered Baseline Audit Only)
- Kept strictly as an audit reference (Experiment `E0`/`E1` boundary check) to quantify how much naive random/unfiltered splitting (`20,000` images with duplicates left in place) inflates validation/test metrics relative to `clean_19972` leakage-controlled splits. Never used to select final winners.

---

## 3. Split Invariants and Automated Verification Rules

Every generated split manifest (in Phase 4+) must pass all assertions below before `Evaluation_Core` or `Training_Core` may consume it:

1. **Disjointness:** `set(train_ids) & set(val_ids) == empty`, `set(train_ids) & set(test_ids) == empty`, `set(val_ids) & set(test_ids) == empty`.
2. **Group Disjointness:** `set(train_groups) & set(val_groups) == empty`, `set(train_groups) & set(test_groups) == empty`, `set(val_groups) & set(test_groups) == empty`.
3. **Complete Coverage:** `len(train_ids) + len(val_ids) + len(test_ids) == 19,972` (for `clean_19972`), with zero excluded cross-class conflicting IDs (`161, 4518, 450, 7484, 483, 6888, 543, 5171, 1124, 7387, 3915, 7027`) present in any split.
4. **Stratification Tolerance:** Every class $c \in \{0,\dots,11\}$ has sample proportion within `±1.5%` absolute (or `±2` samples for `Diode-Multi`) of target `70% / 15% / 15%`, and non-zero representation in `train`, `val`, and `test`.
5. **SHA-256 Disjointness:** `set(train_sha256) & set(val_sha256) == empty`, etc.
6. **Immutability & Fingerprinting:** Each split bundle writes a canonical manifest (`SplitManifest` contract) plus a `split_fingerprint` (SHA-256 over sorted `(image_id, split_role, group_id, label)` tuples) logged in every `ExperimentConfig` and `RunResult`.

---

## 4. Artifact Outputs (Phase 4+ Execution Only)

- **Phase 3 Constraint:** No split files, manifests, or indices are generated in Phase 3.
- **Phase 4+ Target Path:** `dataset/processed/splits/clean_19972_seed42/` (containing `train_manifest.csv`, `val_manifest.csv`, `test_manifest.csv`, `cv5_folds.csv`, and `split_integrity_report.json`).
