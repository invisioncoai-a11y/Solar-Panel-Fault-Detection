# System Architecture Diagrams (13 Canonical Views)

**Phase:** Phase 3 — Architecture Specification

---

## Diagram 1: Layered System Overview
```mermaid
flowchart TB
    RUN["RUN.py (CLI Entry & Phase Guard)"] --> CFG["Configuration (YAML/JSON Schemas)"]
    RUN --> EXP["Experiments_Core (E0..E9 Runners)"]
    RUN -. optional .-> UI["UI_Core (Decoupled Dashboard)"]
    EXP --> DAL["DAL_Core (Data, Cleaning, Splits, Preproc)"]
    EXP --> FE["Feature_Engineering_Core (Extractors + Reduction)"]
    EXP --> TRN["Training_Core (SGKF-CV + PyTorch Trainer)"]
    EXP --> EVL["Evaluation_Core (Metrics, Stats, Profiling)"]
    EXP --> VIZ["Visualization_Core (Charts & Diagnostics)"]
    TRN --> MOD["Models_Core (Classical & Deep Models)"]
    DAL --> CTR["Contracts & Utilities (Schemas, Seeds, Logging)"]
    FE --> CTR
    MOD --> CTR
    TRN --> CTR
    EVL --> CTR
    VIZ --> CTR
    UI -. reads immutable artifacts .-> RES["Results/ & Logs/"]
    EVL --> RES
    VIZ --> RES
```

---

## Diagram 2: Strictly Downward Dependency Graph
```mermaid
flowchart LR
    UI["UI Layer"] -. read-only .-> RES["Results Store"]
    EXP["Experiments Layer"] --> DAL["DAL Layer"]
    EXP --> FE["Feature Engineering Layer"]
    EXP --> TRN["Training Layer"]
    EXP --> EVL["Evaluation Layer"]
    EXP --> VIZ["Visualization Layer"]
    TRN --> MOD["Models Layer"]
    FE --> DAL
    EVL --> VIZ
    EXP --> CON["Contracts / Utilities / Configuration"]
    DAL --> CON
    FE --> CON
    MOD --> CON
    TRN --> CON
    EVL --> CON
```

---

## Diagram 3: End-to-End Experimental Workflow
```mermaid
flowchart LR
    RAW["Raw 20,000 Dataset (Read-Only)"] --> AUD["Integrity & Dedup Filter"]
    AUD --> CLN["clean_19972 Manifest"]
    CLN --> GRP["Near-Dup Graph (RMSE <= 2.0)"]
    GRP --> SPL["Constrained Stratified 70/15/15 Split"]
    SPL --> TR["Train 70%"]
    SPL --> VA["Val 15%"]
    SPL --> TE["Test 15% (Locked)"]
    TR --> PRP["Fit Preprocessing & Reduction on Train"]
    PRP --> CL["Classical Path (5-Fold SGKF)"]
    PRP --> DL["Deep Learning Path (Val Early Stop)"]
    CL --> EV["Evaluation_Core (Single Test Eval)"]
    DL --> EV
    VA --> DL
    TE --> EV
    EV --> OUT["RunResult, Bootstrap CIs, McNemar, Plots"]
```

---

## Diagram 4: Data Integrity & Leakage-Aware Splitting Pipeline
```mermaid
flowchart TD
    IN["module_metadata.json + 20,000 JPGs"] --> HASH["Compute SHA-256 & Pixel Stats"]
    HASH --> WITHIN["16 Within-Class Exact Pairs -> Keep Canonical First"]
    HASH --> CROSS["6 Cross-Class Pairs (12 IDs) -> Exclude All 12"]
    WITHIN --> POOL["clean_19972 Registry"]
    CROSS --> POOL
    POOL --> GRAPH["Undirected Near-Dup Graph (RMSE <= 2.0)"]
    GRAPH --> CC["Connected Components -> group_id"]
    CC --> BIN["Two-Stage Constrained Stratified Group Split (70 / 15 / 15)"]
    BIN --> VER{"Verify Disjointness & Bounds"}
    VER -->|Pass| MAN["Save SplitManifest + split_fingerprint"]
    VER -->|Fail| ERR["Abort with SplitInvariantError"]
```

---

## Diagram 5: Preprocessing & Transform Fit/Apply Boundary
```mermaid
sequenceDiagram
    participant DAL as DAL_Core
    participant PRE as PreprocessingPipeline
    participant TR as Train Split (70%)
    participant VT as Val/Test Splits
    DAL->>PRE: fit(TR images)
    PRE-->>DAL: Fitted stats (mean_train, std_train)
    DAL->>PRE: transform(TR images)
    PRE-->>DAL: Train Tensor / Array
    DAL->>PRE: transform(VT images) [frozen stats]
    PRE-->>DAL: Val/Test Tensor / Array
```

---

## Diagram 6: Domain Feature Engineering & Leakage-Free Reduction Flow
```mermaid
flowchart LR
    IMG["Preprocessed Native 40x24 Batch"] --> EXT["Extractors: F2..F7 (+ opt F8)"]
    EXT --> CAT["Concatenate & Validate FeatureMatrix (379 dims)"]
    CAT --> VT["Fit VarianceThreshold (Train Only)"]
    VT --> SC["Fit StandardScaler (Train Only)"]
    SC --> CP["Fit CorrPruner |r|>0.95 (Train Only)"]
    CP --> SEL["Optional MI / PCA / LDA (Train Only)"]
    SEL --> MOD["Feed Classical Classifier"]
```

---

## Diagram 7: Classical ML 5-Fold StratifiedGroupKFold Training Sequence
```mermaid
sequenceDiagram
    participant EXP as Experiments_Core
    participant TRN as Training_Core
    participant FE as Feature_Engineering_Core
    participant MOD as Models_Core
    EXP->>TRN: run_cv(Train 70%, group_id, param_grid)
    loop For each fold k = 1..5
        TRN->>FE: fit_transform(fold_train)
        FE-->>TRN: X_ftr, fitted_pipeline
        TRN->>FE: transform(fold_val)
        FE-->>TRN: X_fval
        TRN->>MOD: fit(X_ftr, y_ftr, sample_weight)
        MOD-->>TRN: predict_proba(X_fval) -> Fold Macro-F1
    end
    TRN-->>EXP: Best Params + Mean CV Macro-F1 -> Refit Full Train
```

---

## Diagram 8: Deep Learning Training & Early Stopping Lifecycle
```mermaid
stateDiagram-v2
    [*] --> SeedInit: Lock RNG Seeds
    SeedInit --> BuildModel: Init PVNativeCNN / ResNet18
    BuildModel --> EpochLoop: Compute Train Class Weights
    EpochLoop --> TrainStep: Forward + Weighted/Focal Loss + AdamW
    TrainStep --> ValStep: Eval Val Split (No Grad)
    ValStep --> CheckBest: Compute Val Macro-F1
    CheckBest --> SaveBest: Val Macro-F1 Improved
    CheckBest --> PatienceInc: No Improvement
    SaveBest --> EpochLoop: Epochs Remaining
    PatienceInc --> EpochLoop: Patience Not Exhausted
    PatienceInc --> LoadBest: Patience Exhausted
    LoadBest --> TestEval: Single Frozen Test Pass
    TestEval --> [*]: Emit RunResult & Latency Profile
```

---

## Diagram 9: Unified Cross-Paradigm Evaluation Sequence
```mermaid
sequenceDiagram
    participant CL as Classical Predictions
    participant DL as DL Predictions
    participant EVL as Evaluation_Core
    participant STAT as Statistical Engine
    participant VIZ as Visualization_Core
    CL->>EVL: PredictionRecord (Test 15%)
    DL->>EVL: PredictionRecord (Test 15%)
    EVL->>EVL: Compute Macro-F1, BalAcc, PR-AUC, Confusion Matrix
    EVL->>STAT: Compute 1000x Bootstrap 95% CIs
    EVL->>STAT: Paired McNemar & Holm-Bonferroni
    EVL->>VIZ: Export Pareto (Macro-F1 vs FLOPs/Latency)
```

---

## Diagram 10: Core Data Contracts Entity-Relationship View
```mermaid
erDiagram
    DATASET_MANIFEST ||--o{ IMAGE_RECORD : contains
    SPLIT_MANIFEST ||--o{ SPLIT_ASSIGNMENT : assigns
    EXPERIMENT_CONFIG ||--|| PREPROC_SPEC : uses
    EXPERIMENT_CONFIG ||--|| FEATURE_SPEC : uses
    EXPERIMENT_CONFIG ||--|| MODEL_SPEC : uses
    RUN_RESULT ||--|| PREDICTION_RECORD : stores
    RUN_RESULT ||--|| EVALUATION_METRICS : reports
    RUN_RESULT }o--|| SPLIT_MANIFEST : references
```

---

## Diagram 11: Unified `RUN.py` Dispatch & Phase-Lock Guard
```mermaid
flowchart TD
    CLI["python RUN.py --experiment E1 --config cfg.yaml"] --> PARSE["Parse CLI Args & Load YAML"]
    PARSE --> LOCK{"Is Target Phase Approved?"}
    LOCK -->|Phase Locked (Phase 3)| BLOCK["Exit Safely: Raise PhaseLockError"]
    LOCK -->|Approved| VAL["Validate Config Schema & Integrity Gate"]
    VAL --> ROUTE{"Mode?"}
    ROUTE -->|experiment| EXPC["Invoke Experiments_Core"]
    ROUTE -->|verify| TEST["Run Verification Suite"]
    ROUTE -->|ui| UIC["Launch Optional UI_Core Viewer"]
```

---

## Diagram 12: Decoupled UI Boundary (Read-Only Presentation)
```mermaid
flowchart LR
    USER["Researcher / Reviewer"] --> UI["UI_Core (Streamlit/Local App)"]
    UI -->|Reads JSON/CSV/PNG Only| RES["Results/ Artifacts"]
    UI -->|Reads Config Templates| CFG["Configuration/"]
    UI -. NEVER calls .-> TRN["Training_Core / Dataset Mutation"]
```

---

## Diagram 13: End-to-End Implementation & Approval Gate Roadmap (Phases 3–13)
```mermaid
flowchart LR
    P3["P3: Design & Skeleton (LOCKED)"] --> P4["P4: DAL & Splits"]
    P4 --> P5["P5: Preprocessing & FE"]
    P5 --> P6["P6: Classical Baselines (E0/E1)"]
    P6 --> P7["P7: Domain FE + Imbalance Ablation (E2..E5)"]
    P7 --> P8["P8: Native & Transfer DL (E3/E5/E6/E7)"]
    P8 --> P9["P9: Unified Eval & Stats (E8/E9)"]
    P9 --> P10["P10: Interpretability & Viz"]
    P10 --> P11["P11: Optional UI Polish"]
    P11 --> P12["P12: Full Test & Verification"]
    P12 --> P13["P13: Thesis & Submission Package"]
```
