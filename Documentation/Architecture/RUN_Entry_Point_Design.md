# Unified `RUN.py` Entry Point Design

**Phase:** Phase 3 Architecture Specification

---

## 1. Purpose
`RUN.py` at the project root is the **single canonical CLI entry point** for all future approved phases (`4..13`). During Phase 3, `RUN.py` enforces strict phase-lock governance so no unapproved data mutation, splitting, preprocessing execution, or training can run accidentally.

---

## 2. Planned CLI Interface
```text
python RUN.py [--mode {status,verify,experiment,visualize,ui}]
              [--experiment {E0,E1,E2,E3,E4,E5,E6,E7,E8,E9}]
              [--config Configuration/experiments/e1_raw_baselines.yaml]
              [--task {binary,multiclass_12,both}]
              [--seed 42]
              [--dry-run]
```

## 3. Execution Guard & Dispatch Sequence
1. Parse CLI arguments with `argparse`.
2. Initialize structured logger (`Utilities/logging_utils.py`) and check dataset ZIP immutability (`Utilities/hashing.py`).
3. Inspect `Utilities/phase_guard.py` + `Configuration/base_config.yaml` (`approved_phases`):
   - `--mode status` / `--mode verify --dry-run`: Allowed in Phase 3 (prints architecture status and runs contract/phase-guard smoke tests without touching dataset binaries or running ML).
   - `--mode experiment`, `--mode visualize`, `--mode ui` requiring unapproved phases `4+`: Immediately raises `PhaseLockError` with exit code `2` and prints which phase approval is required.
4. In approved future phases (`4+`), routes cleanly: Config validation -> `Experiments_Core` -> `Evaluation_Core` -> `Visualization_Core` -> optional `UI_Core`.
