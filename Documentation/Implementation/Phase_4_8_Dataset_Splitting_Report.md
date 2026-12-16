# Phase 4.8 — Leakage-Aware Dataset Splitting, Train-Only 5-Fold CV & TestSetLock Report

**Workspace:** `A:\first semester 2027\pattern recognition\project`  
**Split Version:** `clean_19972_group_stratified_70_15_15_seed42_v1`  
**Algorithm:** `constrained_greedy_stratified_group_balancer_v1` (`random_seed = 42`)

---

## 1. Executive Summary
Phase 4.8 partitions the verified `19,972`-sample `clean_19972` dataset atomically by similarity group (`19,959` atomic groups) into leakage-free **Train (`13,965` / `69.9229%`)**, **Validation (`3,005` / `15.0461%`)**, and **Held-Out Test (`3,002` / `15.0310%`)** splits, constructs a strictly training-only **5-fold `StratifiedGroupKFold`** CV scheme inside `13,965` train samples, activates an immutable `TestSetLock`, and generates 10 decoupled diagnostic plots under [visualizations/](file:///a:/first%20semester%202027/pattern%20recognition/project/dataset/processed/splits/clean_19972_group_stratified_70_15_15_seed42_v1/visualizations).

- **Max Class Proportion Deviation:** `0.002436` (`0.24%` vs `0.015` / `1.50%` protocol tolerance)
- **Zero-Overlap Invariants:** `0` overlapping `original_sample_id`, `original_image_id`, `original_filepath`, `file_sha256`, `pixel_sha256`, or `similarity_group_id` across Train/Validation/Test; `0` excluded samples (`28`) anywhere in splits or CV folds; `0` accepted similarity edge violations (`13/13` kept same-partition).
- **Split Fingerprint (SHA-256):** `12a79961ab5d040ef357eade7e6256b9659be2faa4c9cbae7b61dd461c8e809a`
- **CV Fingerprint (SHA-256):** `b6fb217cfdc28e90ec24f4a7f0094f7660ecb68b57d71590d25548fe89b1abb6`

---

## 2. Implemented Modules (`DAL/Data_Splitting/` & `Visualization/`)

| Module | Primary Role |
| --- | --- |
| [dataset_split_config.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Splitting/dataset_split_config.py) | Loads & validates split ratios (`0.70/0.15/0.15`), seed, tolerance & forbidden flags |
| [group_assignment_loader.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Splitting/group_assignment_loader.py) | Loads verified `clean_19972` manifest, similarity groups, excluded IDs & accepted edges |
| [class_target_calculator.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Splitting/class_target_calculator.py) | Computes largest-remainder exact `70/15/15` targets globally and per class |
| [stratified_group_splitter.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Splitting/stratified_group_splitter.py) | Marginal L2-delta atomic group allocation preserving mixed-label groups & minority ratios |
| [split_assignment_builder.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Splitting/split_assignment_builder.py) | Produces deterministic sorted combined and per-partition split manifests |
| [split_distribution_analyzer.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Splitting/split_distribution_analyzer.py) | Audits 12-class, binary & group-level actual vs target balance across partitions |
| [cross_validation_splitter.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Splitting/cross_validation_splitter.py) | Runs `sklearn.model_selection.StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` strictly on `train` |
| [split_leakage_validator.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Splitting/split_leakage_validator.py) | Audits 14 zero-leakage invariants + 6 residual diagnostic similarity thresholds |
| [test_set_guard.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Splitting/test_set_guard.py) | Issues immutable `TestSetLock` (`test_set_lock.json`) and blocks fitting/HPO/resampling |
| [split_fingerprint.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Splitting/split_fingerprint.py) | Canonical SHA-256 computation for outer split and CV fold assignments |
| [split_repository.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Splitting/split_repository.py) | Overwrite guard & atomic persistence of 19 top-level files + `cross_validation/` + 5 folds |
| [splitting_service.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Splitting/splitting_service.py) | End-to-end Phase 4.8 orchestration & decoupled visualization dispatch |

---

## 3. Observed Outer Split Distribution (`clean_19972`)

### 3.1 Partition & Binary Class Balance

| Partition | Total Samples | Target | Actual Share | Groups (Singleton / Multi / Mixed) | Normal | Anomaly |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | `13,965` | `13,980` | `69.9229%` | `13,964` (`13,963` / `1` / `1`) | `7,001` (`70.01%`) | `6,964` (`69.8355%`) |
| `validation` | `3,005` | `2,996` | `15.0461%` | `2,999` (`2,994` / `5` / `1`) | `1,499` (`14.99%`) | `1,506` (`15.1023%`) |
| `test` | `3,002` | `2,996` | `15.0310%` | `2,996` (`2,990` / `6` / `2`) | `1,500` (`15.00%`) | `1,502` (`15.0622%`) |
| **Total** | **`19,972`** | **`19,972`** | **`100.0%`** | **`19,959` (`19,947` / `12` / `4`)** | **`10,000`** | **`9,972`** |

### 3.2 Training-Only 5-Fold `StratifiedGroupKFold` Balance

- **Fold 1:** `11,172` fold-train / `2,793` fold-val (all 12 classes present)
- **Fold 2:** `11,172` fold-train / `2,793` fold-val (all 12 classes present)
- **Fold 3:** `11,173` fold-train / `2,792` fold-val (all 12 classes present)
- **Fold 4:** `11,171` fold-train / `2,794` fold-val (all 12 classes present)
- **Fold 5:** `11,172` fold-train / `2,793` fold-val (all 12 classes present)
- **Disjointness:** `0` outer validation samples, `0` outer test samples, and `0` shared `similarity_group_id` across folds.
