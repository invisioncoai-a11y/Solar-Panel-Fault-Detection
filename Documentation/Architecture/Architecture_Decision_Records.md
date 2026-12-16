# Architecture Decision Records (ADRs)

**Phase:** Phase 3 Architecture Specification

---

### ADR-001: Preserve `dataset/InfraredSolarModules/` as Strictly Read-Only
- **Context:** Original dataset integrity (`SHA-256 b82c706b...`, `20,000` files) must remain verifiable throughout the master's thesis lifecycle.
- **Decision:** All cleaning (`clean_19972`) and splits are materialized ONLY under `dataset/processed/` in Phase 4+ via deterministic manifests; raw extracted files and `module_metadata.json` are never edited or deleted.
- **Consequence:** Zero risk of destructive data loss and complete reversibility.

### ADR-002: Remove Both Members of Cross-Class Conflicting Duplicate Pairs (`20,000 -> 19,972`)
- **Context:** Phase 1 found `16` within-class exact duplicate pairs (`32` rows) and `6` cross-class conflicting exact pairs (`12` rows: identical images labeled into two different fault classes).
- **Decision:** Collapse each of the `16` within-class pairs to 1 canonical record (`-16`), and exclude **both** conflicting copies of all `6` cross-class pairs (`-12`) without re-labeling -> `19,972` records.
- **Consequence:** Preserves ground-truth label integrity (no synthetic relabeling) while removing mathematically unsolvable ambiguous test/train targets.

### ADR-003: Constrained Stratified Similarity-Group Splitting (`StratifiedGroupKFold` / Balanced Stratification) over Naive `GroupShuffleSplit`
- **Context:** `InfraredSolarModules` has a `57.14:1` imbalance ratio (`10,000` vs `175` `Diode-Multi`) plus near-duplicate image clusters (`69` pairs at `RMSE <= 2.0`). Naive `GroupShuffleSplit` ignores class strata and destabilizes minority splits.
- **Decision:** Group connected components at `RMSE <= 2.0` and partition `70/15/15` via constrained stratified group assignment (plus training-only `StratifiedGroupKFold(5)` for classical CV), while explicitly disclaiming farm/flight-level disjointness because no GPS/farm/flight IDs exist in the dataset.
- **Consequence:** Scientifically honest leakage protection across image identity and similarity clusters without distorting minority evaluation support.

### ADR-004: Dual-Resolution Controlled Comparison (`1x40x24` Native vs. `224x224` Warp vs. Aspect-Preserving Pad)
- **Context:** Literature either uses small custom CNNs or upsamples `24x40 -> 224x224` (~52x pixel increase, `5:3 -> 1:1` distortion) without separating resolution, aspect ratio, and ImageNet pretraining.
- **Decision:** Evaluate compact native `PVNativeCNN (1x40x24)` directly alongside `ResNet-18` (scratch warp, ImageNet warp, ImageNet aspect-preserving padded) under identical splits, weighted losses, and end-to-end latency profiling.
- **Consequence:** Clean causal attribution of performance vs. computational cost.

### ADR-005: Treat `SolarAttnNet` (Qader & Albalooshi, 2025) Explicitly as Paper-Inspired / Approximate Only
- **Context:** Phase 3 verbatim audit revealed no released code, unreported ISM F1-averaging & ISM confusion matrix, Fig. 1 vs. text contradictions (`1x1` vs `7x7` Spatial Attention; `FC(128)` head inclusion), and `~0.44M` analytical block count vs. Table 7 `12.3M / 4.2G` claim.
- **Decision:** Document the audit transparently (`SolarAttnNet_Technical_Analysis.md`) and tag any optional literature comparator as `SolarAttnNet_Approx (Paper-Inspired)` rather than claiming faithful exact replication.
- **Consequence:** Protects academic rigor and thesis defensibility.

### ADR-006: Decouple `UI_Core` Completely from Experimental Pipelines
- **Context:** Coupled GUIs break CLI reproducibility, batch automation, and headless server execution.
- **Decision:** `UI/` (`UI_Core`) reads saved immutable `Results/` and `Configuration/` files only; all `E0–E9` experiments execute cleanly via `RUN.py` -> `Experiments_Core`.
- **Consequence:** Unbreakable CLI reproducibility across all workstations and CI environments.
