# Recommended Research Directions (Shortlist — Awaiting Researcher Approval)

Per Phase 2 rules, **no final methodology is selected autonomously**. Based on the 16-criterion decision matrix (`Methodology_Decision_Matrix.csv`), two methodologies form the top recommended shortlist for an independent master's-level Pattern Recognition project due before **December 31, 2026**:

## Shortlist Option 1 (Primary Recommendation for Balanced Course + Publication Impact): **Methodology 2 — Classical vs. Deep Learning Comparative Benchmark** (`Score: 71.0 / 80`, `4.44 / 5.0`)
- **Why Shortlisted:** Directly bridges **Classical Pattern Recognition** (engineered `24 × 40` spatial-zone, GLCM, LBP, HOG features + fold-fitted `PCA`/`LDA` + `SVM`/`RF`/`XGBoost`/`KNN`) and **Deep Learning** (native `24 × 40 × 1` compact CNN vs. upsampled `224 × 224` ImageNet transfer models) under a single **duplicate-aware, conflict-audited, leakage-free evaluation protocol** (addressing Gaps A, B, D, E, F, I).
- **Strengths:** Highest academic contribution and publication potential; answers whether `224 × 224` upsampling and deep representations truly outperform engineered `960`-pixel features and native-scale CNNs when duplicates and pre-split augmentation are eliminated.
- **Trade-off:** Moderate GPU runtime required for the `224 × 224` deep learning track (manageable by scoping to 2–3 representative pretrained backbones such as `MobileNetV3-Large`, `ResNet-18`, and `Swin-Tiny`).

## Shortlist Option 2 (Primary Recommendation for Pure Classical Pattern Recognition / Zero-GPU Execution): **Methodology 1 — Leakage-Controlled Classical Pattern Recognition** (`Score: 71.5 / 80`, `4.47 / 5.0`)
- **Why Shortlisted:** Deeply grounded in core Pattern Recognition theory (statistical moments, domain-specific spatial-grid geometry, GLCM, LBP, HOG, Gabor, PCA, LDA, Mutual Information, SVM/RF/XGBoost/KNN, McNemar statistical testing) with full isolated preprocessing ablations (`P0–P4`) and zero GPU dependency.
- **Strengths:** Highest deadline certainty (runs in minutes on CPU), highest interpretability, and fills the exact `0/28` classical feature-classifier gap identified in the literature audit.
- **Trade-off:** Does not experimentally run deep neural architectures locally (though it can contextualize against Tier 1 Group A deep baselines from Phase 2).

## Optional Low-Cost Addition (Can Be Folded Into Either Option): **Methodology 5's Label-Conflict Sensitivity Track**
- Running every top pipeline on both (i) duplicate-grouped raw labels and (ii) conflict-quarantined labels (`6` exact cross-class pairs + `4` sub-1.1-RMSE Normal/Anomaly conflicts) adds minimal runtime while turning Phase 1's discovery into a concrete empirical finding.
