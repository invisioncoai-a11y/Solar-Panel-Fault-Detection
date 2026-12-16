# Phase 3 Comprehensive Technical Report
**Research Methodology, Experimental Protocol, and Layered Software Architecture Design**

**Project Title:** Leakage-Aware Domain-Specific Pattern Recognition for Low-Resolution Infrared Photovoltaic Fault Classification: A Controlled Comparison of Classical Machine Learning and Deep Learning  
**Course:** Master's Pattern Recognition Project, Yarmouk University  
**Submission Deadline Target:** December 31, 2026  
**Benchmark Dataset:** `InfraredSolarModules` (Raptor Maps) — Phase 3 Design Only (Zero execution performed)

---

## Executive Summary

Phase 3 translates the validated findings of Phase 1 (`dataset/inspection_reports/InfraredSolarModules/`) and Phase 2 (`research/literature_review/`)—together with a freshly verified verbatim audit of Qader & Albalooshi (2025, `SolarAttnNet`)—into a complete, leakage-proof research methodology, 10-experiment statistical evaluation protocol (`E0–E9`), and 8-layer modular software architecture.

Key verifiable anchors from this phase:
1. **Verified Cleaning Arithmetic:** Collapsing `16` within-class exact duplicate pairs (`32` rows -> `16` kept) and excluding **both** members of `6` cross-class conflicting exact pairs (`12` rows -> `0` kept) yields exactly **`19,972` clean non-conflicting images** from the original `20,000`.
2. **Verbatim Audit of `SolarAttnNet` (Qader & Albalooshi, *Energies* 2025):** Exposed critical reproducibility gaps (no public source code, unreported ISM F1-averaging method and per-class confusion matrix, Fig. 1 vs. Eq. 2 Spatial Attention kernel contradiction `1x1` vs `7x7`, Fig. 1 vs. Sec. 3.1.5 `FC(128)` head contradiction, and `~0.44M` structural param count vs. Table 7 `12.3M / 4.2G` FLOP claim), establishing that any implementation can only be paper-inspired/approximate.
3. **Methodological Synthesis:** Combines leakage-controlled domain-specific classical Pattern Recognition (`379`-dim `F_all_core` across global thermal stats, histograms, PV spatial zoning/strips, GLCM/LBP/Gabor texture, Sobel/HOG gradients, and model-independent relative anomaly blob descriptors + optional frequency features) with fair, split-locked Deep Learning (`PVNativeCNN` at native `1x40x24` vs. `ResNet-18` at `224x224` warped and aspect-ratio preserved) across **both** Task A (Binary) and Task B (12-Class, `57.14:1` imbalance).
4. **Layered Architecture & Phase Lock:** Created all `38` methodology/protocol/architecture documents, `Configuration/` YAML templates, `21` typed `Contracts/`, `8` Core orchestrator stubs (`DAL_Core`, `Feature_Engineering_Core`, `Models_Core`, `Training_Core`, `Evaluation_Core`, `Experiments_Core`, `Visualization_Core`, `UI_Core`), and `RUN.py` guarded by `phase_guard.py` until Phase 4+ approval.

---

## Artifact Map

- **Methodology (`research/methodology/`):** 13 files defining problem formulation, hypotheses (`H1–H7`), `SolarAttnNet` audit, deduplication, leakage-aware splitting, preprocessing (`OP-01..18`, `P0–P5`), domain features (`F1–F8`), dimensionality reduction (`VarThresh`, `CorrPrune`, `MI`, `PCA`, `LDA`), classical models (`CM-01..10`), and deep models (`DL-A..E`).
- **Experimental Protocol (`research/experimental_protocol/`):** 10 files specifying `E0–E9`, baseline/ablation/imbalance/resolution plans, unified Task A/B metrics (`Macro-F1`, `Balanced Accuracy`, `PR-AUC`, `ECE`), statistical testing (`1,000x` Bootstrap `95% CI`, McNemar + Holm-Bonferroni), and seeding/hashing reproducibility rules.
- **Software Architecture (`Documentation/Architecture/`):** 14 files covering layered DAG design, 13 Mermaid diagrams, `Directory_Structure.md`, `Layer_Responsibilities.md`, `Module_Responsibilities.csv`, `Core_Orchestrator_Design.md`, 21 `Data_Contracts.md`, configuration/CLI/testing/dependency designs, `Implementation_Roadmap.md` (Phases 4–13), `Module_Acceptance_Criteria.csv`, and 6 ADRs.
