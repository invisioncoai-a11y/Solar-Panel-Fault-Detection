# Master Experimental Protocol

**Project:** Leakage-Aware Domain-Specific Pattern Recognition for Low-Resolution Infrared Photovoltaic Fault Classification  
**Phase:** Phase 3 — Experimental Design Specification (Zero experiments executed in Phase 3)

---

## 1. Controlled Experiment Matrix (`E0`–`E9`)

Every experiment isolates **one primary independent variable** at a time while locking data split (`clean_19972`, `seed=42`, `70/15/15` constrained stratified similarity-group split), evaluation code (`Evaluation_Core`), and metric definitions:

| ID | Experiment Name | Primary Question / Purpose | Controlled Variables | Independent Variable | Target Execution Phase |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`E0`** | **Leakage Audit Benchmark** | Quantify metric inflation caused by naive `20,000` random splitting vs. `clean_19972` similarity-group splitting. | `LogReg`, `RF`, `PVNativeCNN`; `P1` preprocessing | Split protocol (`naive_20000` vs `clean_19972_within_only` vs `clean_19972_group`) | Phase 4 / 6 |
| **`E1`** | **Raw-Pixel Classical Baselines** | Establish Task A & Task B null baselines using raw `960` pixels (`F1`) under `P0` and `P1`. | `clean_19972`, `P0/P1`, `F1 (raw_960)` | Classifier (`LogReg`, `LinSVM`, `RBF-SVM`, `RF`, `KNN`, optional `NB`/`LDA`) | Phase 6 / 7 |
| **`E2`** | **Domain-Specific Feature Baselines** | Measure gain of domain features (`F_all_core = 379` dims) over `raw_960` across all classical classifiers. | `clean_19972`, `P1`, fixed CV & test | Feature representation (`raw_960` vs `F_all_core`) & classifier | Phase 7 |
| **`E3`** | **Preprocessing Ablation Study** | Evaluate `P0–P4` across both Classical (`RF`, `RBF-SVM`, `LogReg`) and Native DL (`PVNativeCNN`). | `clean_19972`, fixed `F_all_core` / `PVNativeCNN` | Preprocessing pipeline (`P0`, `P1`, `P2`, `P3`, `P4`) | Phase 7 / 8 |
| **`E4`** | **Feature Group & Subspace Ablation** | Leave-one-group-out & cumulative feature selection + PCA/LDA dimensionality reduction study. | `clean_19972`, best `P*`, `LogReg`/`SVM`/`RF`/`KNN` | Feature subsets (`F2..F8`), `MI`, `CorrPrune`, `PCA`, `LDA` | Phase 7 |
| **`E5`** | **Class Imbalance Compensation Study** | Compare unweighted, train-weighted, Focal loss, and train-fold-only SMOTE under `57.14:1` imbalance. | `clean_19972`, `best classical` & `PVNativeCNN` | Imbalance policy (`None`, `ClassWeight`, `Focal`, `TrainFold-SMOTE`) | Phase 7 / 8 |
| **`E6`** | **Native-Resolution Deep Learning Study** | Benchmark native `1x40x24` CNN (`PVNativeCNN`, optional `PVNativeCBAMCNN`) vs classical winners. | `clean_19972`, `P1`, train-only H/V flips | Architecture depth/pooling/attention at `40x24` | Phase 8 |
| **`E7`** | **Resolution & Transfer Learning Study** | Compare native `40x24` vs `224x224` bilinear/bicubic warp vs aspect-padded `ResNet-18` (and optional `MobileNetV3`/`SolarAttnNet_Approx`). | `clean_19972`, weighted CE, same Val early stop | Geometry & backbone (`40x24` vs `224x224` warp vs `224x136` pad) | Phase 8 |
| **`E8`** | **Full Cross-Paradigm Unified Comparison** | Unified Task A & Task B statistical comparison (`Macro-F1`, `Balanced Acc`, `PR-AUC`, `95% CI`, `McNemar`, `FLOPs`, `ms/img`). | Identical `Test (15%)` manifest across all finalists | Paradigm (`Classical Domain`, `Native CNN`, `Transfer CNN`) | Phase 9 |
| **`E9`** | **Optional Ensemble / Hybrid Study** | Investigate whether probability blending or hybrid feature+CNN fusion yields statistically significant gains worth added cost. | Same `Test (15%)` manifest; strictly additive | Hybrid/Ensemble configuration | Phase 9 (Optional) |

---

## 2. Execution Sequencing & Governance Rules

1. **Test Set Quarantine Rule:** Test metrics (`15%` split) are computed **only after** architecture, preprocessing, feature subset, and hyperparameters are frozen on Train-CV / Validation.
2. **Task Parity:** Every model finalist (`CM-01..04`, `DL-A`, `DL-B`) must report results on **both** `Task A (Binary)` and `Task B (12-Class)`.
3. **Budget & Compute Guardrails:** CPU-intensive classical grid searches run with deterministic `n_jobs`, and GPU deep learning runs log mixed-precision/FP32 determinism and wall-clock time.
