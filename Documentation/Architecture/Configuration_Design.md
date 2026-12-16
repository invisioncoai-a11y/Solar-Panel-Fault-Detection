# Configuration Management Design

**Phase:** Phase 3 Architecture Specification

---

## 1. Hierarchical Configuration Strategy
All experiments load configuration strictly from versioned YAML/JSON files under `Configuration/`:

1. **`Configuration/base_config.yaml`**: Global project paths (relative to repo root), default seeds `[42, 102, 202]`, `clean_19972` ZIP integrity SHA-256 expectation, logging verbosity, and strict phase approval flags (`approved_phases: [1, 2, 3]`, all execution phases `4..13` locked).
2. **Component Registries (`Configuration/*.yaml`)**:
   - `dataset_clean_19972.yaml`: Duplicate policy, `RMSE <= 2.0` cluster threshold, `70/15/15` ratios, `5`-fold SGKF CV settings.
   - `preprocessing_pipelines.yaml`: Exact parameters for `P0..P5`.
   - `feature_sets.yaml`: Definitions & toggles for `F1..F8` and reduction presets.
   - `classical_models.yaml`: CV parameter grids for `CM-01..CM-10`.
   - `dl_models.yaml`: Architecture dimensions and optimizer/loss defaults for `DL-A..DL-E`.
3. **Experiment Templates (`Configuration/experiments/e0..e9_*.yaml`)**: Compose component IDs into reproducible `ExperimentConfig` bundles validated by `Configuration/schema_validator.py`.

---

## 2. Validation & Hash Lock Rules
- Every loaded YAML dict merges `base_config` + component templates + CLI overrides (if permitted), checks required keys, bounds (`test_ratio + val_ratio + train_ratio == 1.0`, `seed >= 0`), and resolves relative paths against the repository root.
- `schema_validator` produces a canonical sorted-JSON SHA-256 `config_hash` stamped onto every `ExperimentConfig`, `RunResult`, and log entry.
