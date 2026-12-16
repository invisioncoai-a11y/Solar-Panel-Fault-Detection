# Dependency Management Plan

**Phase:** Phase 3 Specification (Zero packages installed during Phase 3)

---

## 1. Core vs. Optional Package Separation

| Tier | Packages | Purpose | Installation Policy |
| :--- | :--- | :--- | :--- |
| **Core Standard / Numerical** | `numpy`, `scipy`, `pandas`, `pyyaml`, `pillow` | Arrays, statistical tests, manifests, YAML configs, image reading | Required (`requirements.txt` core) |
| **Classical ML & Vision** | `scikit-learn`, `scikit-image`, `opencv-python-headless` | SGKF CV, classifiers, PCA/LDA, GLCM/LBP/HOG, bilateral/CLAHE/contours | Required (`requirements.txt` core) |
| **Deep Learning** | `torch`, `torchvision` | `PVNativeCNN`, `ResNet-18` (download deferred to Phase 8), losses | Required for Phase 8+ |
| **Visualization & Testing** | `matplotlib`, `seaborn`, `pytest` | Publication plots & 5-tier verification suite | Required (`requirements.txt` core) |
| **Optional Extensions** | `imbalanced-learn`, `xgboost`, `lightgbm`, `thop`, `statsmodels`, `streamlit` | Train-fold SMOTE, optional GBDT (`CM-09`), FLOP counting fallback, optional UI | Guarded optional imports; never block core `E0–E8` |

---

## 2. Guarded Optional Import Policy
Every optional library (`xgboost`, `lightgbm`, `imbalanced-learn`, `thop`, `streamlit`) MUST be imported inside `try ... except ImportError` with explicit analytical/core fallbacks (`scikit-learn` `HistGradientBoostingClassifier`, manual analytical FLOP counter, pure `scipy`/`numpy` stats) so the core pipeline runs deterministically on clean environments.
