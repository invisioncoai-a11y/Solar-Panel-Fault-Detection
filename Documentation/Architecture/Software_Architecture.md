# Layered Software Architecture Specification

**Project:** Leakage-Aware Domain-Specific Pattern Recognition for Low-Resolution Infrared Photovoltaic Fault Classification  
**Phase:** Phase 3 — Architecture Design Specification (No production algorithms implemented in Phase 3)

---

## 1. Architectural Vision & Core Principles

To eliminate experimental drift, ad-hoc scripts, and train/test leakage across Classical ML, Native CNNs, and Transfer Learning, the system implements a **strictly layered, Core-orchestrated modular architecture**:

1. **8 Domain Layers (`*_Core` Orchestrators):**
   - `DAL/` -> `DAL_Core` (Data Access, Integrity, Deduplication, Leakage-Aware Splitting, Preprocessing, PyTorch/Classical Data Providers)
   - `Feature_Engineering/` -> `Feature_Engineering_Core` (Domain PV Feature Extractors, Feature Registry, Fit-Only Reduction/Selection)
   - `Models/` -> `Models_Core` (Classical Model Wrappers & Deep Learning Architectures Behind Uniform Interfaces)
   - `Training/` -> `Training_Core` (Cross-Validation Engine, Classical Fit Runner, PyTorch Trainer, Losses, Callbacks)
   - `Evaluation/` -> `Evaluation_Core` (Task A/B Metrics, Confusion Matrices, Bootstrap CIs, Statistical Significance, Latency/FLOPs Benchmarker)
   - `Experiments/` -> `Experiments_Core` (Experiment Runners `E0–E9` Reading Configs + Invoking Lower Layers)
   - `Visualization/` -> `Visualization_Core` (Publication-Grade Thermal Maps, Confusion Matrices, Pareto Curves, Ablation Charts)
   - `UI/` -> `UI_Core` (Strictly Decoupled Optional Interactive Results Browser / Local Inspection Viewer — **Zero Experiment Dependency**)
2. **4 Cross-Cutting Backbone Packages:**
   - `Configuration/` (YAML/JSON Schemas & Validated Experiment Templates)
   - `Contracts/` (Typed Python Dataclasses / Validation Interfaces Shared Across Layers)
   - `Utilities/` (Seed Lock, Structured Logging, Hashing/Fingerprinting, Path/IO Helpers)
   - `Tests/` (Unit, Leakage-Invariant, Contract, and Smoke Tests)
3. **Single Unified CLI Dispatcher (`RUN.py`):** Routes validated user CLI commands through `Configuration` into `Experiments_Core` or `UI_Core`, enforcing strict phase locks until phases are approved.

---

## 2. Dependency Direction & Anti-Spaghetti Rules

```
[ UI_Core (Optional) ]  <--- reads immutable artifacts only --- [ Results/ ]
         | (optional trigger via RUN/Experiments)
[ RUN.py ] ---> [ Experiments_Core ]
                       |
      +----------------+----------------+----------------+
      v                v                v                v
[ DAL_Core ]   [ FE_Core ]       [ Training_Core ]  [ Evaluation_Core ] ---> [ Visualization_Core ]
      \             |                 /  |                 /
       +-----> [ Models_Core ] <-----+---+                /
                       \                                 /
            All layers depend ONLY downward on:
                [ Contracts/ ] + [ Utilities/ ] + [ Configuration/ ]
```

**Strict Prohibition Rules:**
- `DAL/` NEVER imports `Models/`, `Training/`, or `UI/`.
- `Feature_Engineering/` NEVER reads `Test` split labels directly; all reductions expose `.fit(train)` / `.transform(any)`.
- `Models/` NEVER performs file-system dataset discovery or metric aggregation; it operates purely on tensors/arrays/hyperparameters.
- `Evaluation_Core` NEVER mutates model checkpoints or split manifests.
- `UI/` NEVER contains ML training logic, split logic, or metric definitions; removing `UI/` leaves `100%` of `E0–E9` functional from CLI.
