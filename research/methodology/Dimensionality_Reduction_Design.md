# Feature Selection and Dimensionality Reduction Design

**Project:** Leakage-Aware Domain-Specific Pattern Recognition for Low-Resolution Infrared Photovoltaic Fault Classification  
**Phase:** Phase 3 — Research Methodology, Experimental Protocol, and Layered Software Architecture Design  
**Status:** Design Specification Only (No transformations fit or applied in Phase 3)

---

## 1. Strict Zero-Leakage Fit/Transform Protocol

Every feature-processing stage between raw feature extraction (`FeatureMatrix`) and classical classifier ingestion (`Models_Core`) MUST obey the `fit(X_train, y_train)` / `transform(X_any)` contract:
- Parameters (`mean_`, `scale_`, kept column masks, correlation drop lists, MI rankings, PCA eigenvectors, LDA projection matrices) are estimated **exclusively on `train` (or the current CV training fold)** and serialized inside the fold's pipeline bundle.
- `val` and `test` are transformed strictly via `.transform(X)` with zero refitting.

---

## 2. Ordered Feature Sanitization and Reduction Stages

### Stage 1: Missing/Non-Finite Sanitization & Constant Feature Removal
- Check `np.isfinite(X)` (fail fast on unexpected `NaN`/`Inf` from upstream feature bugs; optional median imputer fit on `train` only if explicitly enabled).
- **Zero-Variance / Near-Zero-Variance Filter:** `VarianceThreshold(threshold=1e-8)` fit on unscaled (or post-scaled) `train` features to prune degenerate constant bins (e.g., empty extreme histogram tail bins).

### Stage 2: Feature Scaling
- **`StandardScaler` (default for Linear/SVM/KNN/PCA/LDA):** $z = (x - \mu_{\text{train}}) / \sigma_{\text{train}}$.
- **`RobustScaler` (sensitivity ablation):** Uses train median and IQR `[25, 75]` for skewed blob/kurtosis features.
- Tree ensembles (Random Forest, XGBoost/LightGBM) can operate with or without scaling cleanly; `StandardScaler` is kept standardized in shared pipelines for strict cross-model uniformity unless ablated.

### Stage 3: Redundancy Filtering (Correlation Pruning)
- Compute Pearson $|r_{ij}|$ matrix on `train` standardized features.
- For pairs with $|r_{ij}| > \tau_{\text{corr}}$ (`0.95` default; sensitivity `0.90`), retain the feature with higher `train` univariate ANOVA F-score / Mutual Information with `y_train` and drop the redundant twin. Preserves interpretability better than PCA alone.

### Stage 4: Supervised Feature Selection (Filter & Wrapper Options)
- **Mutual Information (`mutual_info_classif`):** Non-linear dependency ranking on `(X_train, y_train)` (`random_state=42`); retains top $K \in \{50, 100, 150, 250\}$ or top percentile $\{25\%, 50\%, 75\%\}$.
- **L1-Regularized / Tree Importance Screening (Optional Comparison):** `SelectFromModel` using `LinearSVC(penalty='l1')` or `RandomForestClassifier` fit strictly inside `train` / CV fold.

### Stage 5: Linear Subspace Projection (PCA & LDA)
- **Principal Component Analysis (`PCA`):**
  - Unsupervised variance-preserving orthogonal projection fit on standardized `train` features.
  - Evaluated via explained-variance thresholds (`n_components in {0.90, 0.95, 0.99}`) or fixed ranks (`{32, 64, 128}`).
  - Tested both on raw `960`-dim pixels (Eigenmodules baseline) and on engineered domain features (`F_all`).
- **Linear Discriminant Analysis (`LDA`):**
  - Supervised Fisher discriminant projection maximizing between-class to within-class scatter ($S_W^{-1} S_B$).
  - **Mathematical Rank Constraint:** For $C$ classes, LDA produces at most $d \le \min(p, C - 1)$ non-zero discriminant axes:
    - **Task A (Binary, $C=2$):** Maximum **$1$ discriminant component** ($d = 1$).
    - **Task B (12-Class, $C=12$):** Maximum **$11$ discriminant components** ($d \le 11$).
  - Uses Ledoit-Wolf shrinkage (`solver='eigen'` or `'lsqr'`, `shrinkage='auto'`) on `train` so small minority classes (`Diode-Multi`, `n_train ~ 122`) remain numerically well-conditioned without singular covariance matrices.
  - Never conflate LDA as a dimensionality reducer with LDA as a Gaussian generative classifier when reporting ablation results.

---

## 3. Pipeline Serialization Contract

All reduction steps are encapsulated via `scikit-learn` `Pipeline` + custom deterministic transformer wrappers (`ColumnMaskTransformer`, `CorrelationPruner`), persisted per run/fold as a versioned pipeline metadata + state record (`ReductionPipelineArtifact`), ensuring exact reproducibility across re-evaluation.
