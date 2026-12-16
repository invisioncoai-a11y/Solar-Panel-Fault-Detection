# Proposed Research Contributions

To maintain strict scientific honesty, contributions are separated into **Confirmed (Verified in Phases 1–2)**, **Proposed (Planned Implementation)**, **Potential Novelty**, and **Requiring Experimental Verification**.

| # | Contribution Area | Category | Status & Evidence Boundary |
|---:|---|---|---|
| 1 | **Transparent Duplicate, Conflict, & ID-Block Audit** | Confirmed (Phase 1) + Proposed Manifests (Phases 5–6) | **Confirmed:** Exact audit of `22` byte-identical pairs (`6` cross-class conflicts), `69` `RMSE ≤ 2.0` pairs, `544` adjacent-ID similarities, and `-6` README discrepancy. |
| 2 | **Reproducible Leakage-Aware Benchmark Partition** | Proposed Contribution / Potential Novelty | **Potential Novelty:** `0/28` audited studies released SHA-256 + near-duplicate group-aware splits. Requires deterministic manifest generation in Phases 5–6. |
| 3 | **Domain-Specific `24 × 40` Handcrafted Feature Suite** | Proposed Contribution / Potential Novelty | **Potential Novelty:** `0/28` audited ML papers evaluated `GLCM`, `LBP`, `HOG`, spatial-zone/profile stats, and model-independent relative-anomaly-region descriptors on `InfraredSolarModules`. Value requires experimental verification in `E2`. |
| 4 | **Controlled Classical vs. Native CNN vs. Transfer Learning Benchmark** | Proposed Contribution / High Course Relevance | **Requires Verification:** First apples-to-apples comparison on identical clean grouped splits across paradigms (`E1`, `E2`, `E5`, `E8`). |
| 5 | **Model-Independent Preprocessing Ablation** | Proposed Contribution / Requires Verification | **Requires Verification:** Isolates `P0–P5` (global z-score, percentile stretch, CLAHE, denoising) without trained-model leakage (`E3`). |
| 6 | **Native-Resolution vs. Aspect-Preserved vs. Square Upsampled Study** | Proposed Contribution / Requires Verification | **Requires Verification:** Separates `24 × 40` spatial information preservation from `224 × 224` interpolation/receptive-field effects (`E7`). |
| 7 | **Imbalance-Aware Minority Fault Analysis (`57.14:1`)** | Proposed Contribution / Requires Verification | **Requires Verification:** Quantifies per-class gains on `Diode-Multi`, `Soiling`, `Hot-Spot`, `Hot-Spot-Multi` without test contamination (`E6`). |
| 8 | **Reproducible Computational Efficiency & Pareto Benchmark** | Proposed Contribution / Requires Verification | **Requires Verification:** Profiles end-to-end feature+model CPU/GPU latency and memory alongside `Macro-F1` (`E8`). |
