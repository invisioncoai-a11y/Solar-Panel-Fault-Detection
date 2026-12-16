# Classical Machine Learning Models Design

**Project:** Leakage-Aware Domain-Specific Pattern Recognition for Low-Resolution Infrared Photovoltaic Fault Classification  
**Phase:** Phase 3 — Research Methodology, Experimental Protocol, and Layered Software Architecture Design  
**Status:** Design Specification Only (No models trained or executed in Phase 3)

---

## 1. Unified Classical Model Interface

Every classical classifier wraps `BaseModel` (`Models/base_model.py`) with uniform methods: `fit(X_train, y_train, sample_weight=None)`, `predict(X)`, `predict_proba(X)` (or calibrated decision function), `get_params()`, and `save()/load()`. Every model must support both **Task A (Binary)** and **Task B (12-Class)** with strict random-seed determinism (`random_state=42`).

---

## 2. Mandatory Core Classical Models (`CM-01` to `CM-04`)

| ID | Model | Mathematical Formulation | Key Hyperparameters (CV Grid) | Imbalance Strategy | Scaling Required? | Persistence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `CM-01` | **Logistic Regression (Softmax / Binary)** | $\min_w \frac{1}{2C}\|w\|_2^2 + \sum_i w_{y_i}\mathcal{L}_{CE}(w; x_i, y_i)$ | `C in {0.01, 0.1, 1.0, 10.0}`, `penalty='l2'`, `solver='lbfgs'`, `max_iter=2000` | `class_weight in {None, 'balanced'}` | **Yes** (`StandardScaler`) | `joblib` + JSON params |
| `CM-02` | **Support Vector Machine (Linear & RBF)** | Margin maximization with kernel $\exp(-\gamma \|x-x'\|^2)$ or $\langle x, x'\rangle$; OvO multiclass + Platt `probability=True` (via internal CV) for AUROC/PR | **Linear:** `C in {0.1, 1, 10}`; **RBF:** `C in {1, 10, 50}`, `gamma in {'scale', 0.01, 0.001}` | `class_weight in {None, 'balanced'}` | **Yes** (`StandardScaler`) | `joblib` + JSON params |
| `CM-03` | **Random Forest** | Bagged ensemble of $T$ Gini/Entropy CART trees over $\sqrt{d}$ feature subsets | `n_estimators in {200, 500}`, `max_depth in {None, 16, 24}`, `min_samples_leaf in {1, 3, 5}`, `max_features='sqrt'` | `class_weight in {None, 'balanced', 'balanced_subsample'}` | No (optional) | `joblib` + JSON params |
| `CM-04` | **K-Nearest Neighbors (KNN)** | Non-parametric distance-weighted neighborhood vote in feature/PCA space | `n_neighbors in {3, 5, 11, 21}`, `metric in {'euclidean', 'manhattan', 'cosine'}`, `weights in {'uniform', 'distance'}` | Distance weighting + PCA/MI metric space | **Yes** (`StandardScaler`) | `joblib` + JSON params |

---

## 3. Optional / Comparative Classical Models (`CM-05` to `CM-10`)

| ID | Model | Role in Research | Key Hyperparameters | Imbalance Handling | Dependency Note |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `CM-05` | **Decision Tree (`DecisionTreeClassifier`)** | Interpretable single-tree rule baseline & variance check vs Random Forest | `max_depth in {6, 10, 16}`, `min_samples_leaf in {5, 10}` | `class_weight in {None, 'balanced'}` | `scikit-learn` |
| `CM-06` | **Gaussian Naive Bayes (`GaussianNB`)** | Lightweight generative baseline; evaluates conditional independence assumption | `var_smoothing in {1e-9, 1e-6, 1e-3}` | Empirical priors / uniform prior test | `scikit-learn` |
| `CM-07` | **Linear Discriminant Analysis Classifier (`LinearDiscriminantAnalysis`)** | Classical Pattern Recognition Mahalanobis-distance linear classifier (distinct from LDA subspace projection) | `solver='lsqr'`, `shrinkage='auto'` | Priors `{empirical, uniform}` | `scikit-learn` |
| `CM-08` | **HistGradientBoosting / Gradient Boosting** | Native `scikit-learn` boosted trees without external dependency | `max_iter in {100, 300}`, `learning_rate in {0.05, 0.1}`, `max_depth in {4, 6}` | `class_weight='balanced'` / sample weights | `scikit-learn` |
| `CM-09` | **XGBoost / LightGBM (Optional External)** | SOTA tabular gradient boosting benchmark on domain features (`F_all`) | `n_estimators=400`, `lr=0.05`, `max_depth=6`, `subsample=0.8` | `sample_weight` inverse class freq | Guarded optional import |
| `CM-10` | **Soft-Voting Classical Ensemble (Optional `E9`)** | Probability calibration blend of top diverse classical families (e.g., RBF-SVM + RF + LogReg / GBDT) | Validation-tuned temperature/weights | Class-balanced base learners | Pure `scikit-learn` |

---

## 4. Hyperparameter Search & Imbalance Evaluation Rules

- All classical hyperparameter selection uses **`StratifiedGroupKFold(n_splits=5)` exclusively inside the `70%` Train set**, optimizing **Macro-F1** (primary for Task B) and **ROC-AUC / F1-Anomaly** (for Task A).
- Once best hyperparameters are frozen from inner CV, the model is refit on the full `70%` Train set, optionally sanity-checked on `15%` Validation (only when comparing cross-paradigm operating thresholds), and evaluated **once** on the locked `15%` Test set.
- Feature importance (`coef_`, Gini importance, permutation importance on Validation) is exported to `Evaluation_Core` for interpretability analysis.
