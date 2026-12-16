# Architectural Layer Responsibilities & Boundaries

**Phase:** Phase 3 Architecture Specification

---

| Layer / Package | Primary Core | Core Responsibilities | Strictly Forbidden Actions |
| :--- | :--- | :--- | :--- |
| **`DAL/`** | `DAL_Core` | Read raw metadata/images read-only; verify SHA-256; filter exact & conflicting duplicates; build near-duplicate similarity graph; generate leakage-aware splits; execute `OP-01..OP-18` with train-only stats; yield PyTorch/NumPy batches. | NEVER import `Models`, `Training`, or `Evaluation`; NEVER mutate raw dataset files; NEVER leak val/test pixels into `fit()`. |
| **`Feature_Engineering/`** | `Feature_Engineering_Core` | Compute domain-specific `F1..F8` descriptors over `40x24` arrays; enforce `FeatureSchema`; run train-only scaling, correlation pruning, MI selection, PCA, LDA. | NEVER extract features using any trained neural/YOLO model; NEVER fit PCA/LDA/scalers on combined splits or `test`. |
| **`Models/`** | `Models_Core` | Instantiate uniform Classical (`CM-01..10`) and Deep Learning (`DL-A..E`) models via `ModelSpec`; manage weight/joblib serialization and parameter/FLOP introspection hooks. | NEVER contain training loops, CV splitting loops, dataset file paths, or metric reporting logic. |
| **`Training/`** | `Training_Core` | Execute deterministic `StratifiedGroupKFold(5)` CV + classical refit (including train-fold-only SMOTE); run PyTorch training epochs with weighted/focal loss, train-only flips, and Val Macro-F1 early stopping. | NEVER touch `Test (15%)` labels during hyperparameter search or early stopping. |
| **`Evaluation/`** | `Evaluation_Core` | Convert `PredictionRecord`s into standardized Task A/B metrics, `12x12` confusion matrices, ECE/Brier calibration, `1,000x` Bootstrap CIs, McNemar/Holm-Bonferroni tests, and batch-1/batch-64 latency profiles. | NEVER optimize thresholds on `Test`; NEVER skip reporting `Macro-F1` or minor class F1. |
| **`Experiments/`** | `Experiments_Core` | Orchestrate end-to-end runs `E0..E9` strictly from validated YAML `ExperimentConfig`; enforce seed policy and write immutable `RunResult` manifests. | NEVER bypass `DAL_Core` or `Evaluation_Core`; NEVER run an unapproved phase. |
| **`Visualization/`** | `Visualization_Core` | Render high-DPI vector/PNG figures (confusion heatmaps, Pareto efficiency curves, feature importance bars, fault galleries) from saved `Evaluation_Core` JSON/CSV artifacts. | NEVER recompute metrics inside plotting scripts; plots are downstream projections only. |
| **`UI/`** | `UI_Core` | Provide an optional read-only local browser dashboard inspecting saved `Results/` tables and images. | **ZERO** coupling with experimental pipelines; deleting `UI/` cannot break any experiment (`E0–E9`). |
| **`Configuration/`** | `schema_validator` | Parse YAML templates, merge overrides, validate enums/paths/seeds, and compute `config_hash`. | NEVER hardcode machine-specific local paths without project-relative resolution. |
| **`Contracts/`** | N/A (Types) | Define immutable typed dataclasses for all cross-layer payloads. | Contains NO heavy ML runtime dependencies (`torch`, `cv2`, etc.) at import time. |
| **`Utilities/`** | N/A (Helpers) | Provide deterministic RNG seeding, SHA-256 hashing, JSON/YAML/CSV I/O, structured logging, and `phase_guard`. | Contains NO domain/ML business logic. |
