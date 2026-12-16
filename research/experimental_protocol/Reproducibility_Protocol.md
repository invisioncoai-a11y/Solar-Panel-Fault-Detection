# Reproducibility and Auditability Protocol

**Phase:** Phase 3 Specification (Enforced across Phases 4–13)

---

## 1. Deterministic Seeding Policy
Every script and `Training_Core` / `Models_Core` entrypoint initializes deterministic RNG state via `Utilities/reproducibility.py`:
- `PYTHONHASHSEED = str(seed)`
- `random.seed(seed)`
- `np.random.seed(seed)`
- `torch.manual_seed(seed)`, `torch.cuda.manual_seed_all(seed)`
- `torch.backends.cudnn.deterministic = True`
- `torch.backends.cudnn.benchmark = False`
- Primary seed: `42`; multi-seed runs: `[42, 102, 202]` (and `[42, 102, 202, 302, 402]` where 5 seeds are configured).

---

## 2. Dataset, Split & Environment Fingerprinting
Every `RunResult` serialized under `Results/` must record:
1. `dataset_zip_sha256`: Expected `b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e` (verified non-mutated).
2. `split_fingerprint`: SHA-256 of canonical `(image_id, split_role, group_id, label)` manifest.
3. `config_hash`: SHA-256 of the resolved immutable YAML/JSON configuration object for that run.
4. `git_commit_or_snapshot`: Workspace code version hash / file timestamp manifest.
5. `environment_manifest`: Python version, OS, CPU/GPU model, `numpy`, `scipy`, `scikit-learn`, `opencv-python`, `scikit-image`, `torch`, `torchvision` exact versions.

---

## 3. Run Directory Artifact Layout (Phase 4+ Output Schema)
```
Results/experiments/<experiment_id>/<run_id>/
  ├── resolved_config.json        # Exact frozen configuration + config_hash
  ├── environment.json            # Hardware & package versions
  ├── train_history.csv           # Per-epoch or per-CV-fold metrics
  ├── val_predictions.parquet     # Out-of-sample Val probabilities & preds
  ├── test_predictions.parquet    # Locked Test probabilities & preds
  ├── metrics_summary.json        # Standardized RunResult contract
  ├── confusion_matrix.csv        # 12x12 or 2x2 counts
  ├── per_class_metrics.csv       # Precision, Recall, F1, Support
  └── artifacts/                  # Saved checkpoint / fitted pipeline (optional)
```

---

## 4. Immutable Ground-Truth Verification Gate
Before any phase begins execution, an integrity check asserts that `dataset/InfraredSolarModules/2020-02-14_InfraredSolarModules.zip` and all `20,000` files + `module_metadata.json` in `dataset/InfraredSolarModules/extracted/` remain bit-for-bit unmodified.
