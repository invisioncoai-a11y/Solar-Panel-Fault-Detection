# Research Questions and Hypotheses

Every research question below maps directly to controlled experiments (`E0–E9`), quantitative dependent variables, and formal statistical tests without predicting outcomes.

---

### RQ1 — Dataset Integrity & Leakage Control
**Question:** How does duplicate-aware cleaning and grouping affect the reliability and variance of binary and 12-class photovoltaic fault classification evaluation?
- **Null Hypothesis ($H_{0,1}$):** Evaluating models on duplicate-aware grouped partitions (with exact duplicates deduplicated and cross-class conflicts isolated) yields no statistically significant difference in Macro-F1 or Accuracy compared to naive uncleaned stratified splitting.
- **Alternative Hypothesis ($H_{1,1}$):** Naive uncleaned splits artificially inflate estimated performance or alter per-class error profiles due to duplicate memorization and cross-class label conflicts.
- **Independent Variables:** Dataset protocol (`E0`: Original uncleaned stratified split vs. Exact-duplicate-cleaned split vs. Duplicate-aware grouped split vs. Conservative near-duplicate sensitivity split).
- **Dependent Variables:** Macro-F1, Balanced Accuracy, Accuracy, MCC, per-class F1 on conflict-affected classes (`Offline-Module`, `Cell`, `Cell-Multi`, `Cracking`, `Diode`, `Hot-Spot`).
- **Controlled Variables:** Identical fixed classifier pipelines, hyperparameters, and random seeds across protocols.
- **Required Experiments:** `E0` (`E0-A`, `E0-B`, `E0-C`, `E0-D`).
- **Statistical Analysis:** Multi-seed (`5` seeds) mean ± std, paired bootstrap confidence intervals, and exact conflict-subset error audit.
- **Limitations:** Missing site/flight IDs mean grouping removes pixel/perceptual duplicates, not guaranteed same-farm correlation.

---

### RQ2 — Model-Independent Preprocessing
**Question:** Which model-independent preprocessing techniques improve low-resolution infrared anomaly recognition while preserving discriminative thermal contrast?
- **Null Hypothesis ($H_{0,2}$):** Model-independent preprocessing (`P1` train-fitted scaling, `P2` per-image percentile normalization, `P3` CLAHE/local contrast, `P4` conservative denoising) yields no significant improvement in validation/test Macro-F1 over minimal raw decoding (`P0`).
- **Alternative Hypothesis ($H_{1,2}$):** At least one model-independent preprocessing strategy significantly alters Macro-F1 (e.g., preserving global brightness cues improves `Offline-Module` vs. `No-Anomaly`, whereas destructive per-image stretch degrades it).
- **Independent Variables:** Preprocessing pipeline (`P0`–`P5`, each toggled individually).
- **Dependent Variables:** Validation & Test Macro-F1, Balanced Accuracy, `Offline-Module` F1, `Soiling`/`Cracking` F1.
- **Controlled Variables:** Identical grouped split (`E0-C`), feature extractor / model architecture, random seeds.
- **Required Experiments:** `E3` (`E3-P0` through `E3-P5`).
- **Statistical Analysis:** 5-fold CV paired Wilcoxon signed-rank test / Friedman test across folds + McNemar's test on held-out test predictions.
- **Limitations:** Lossy JPEG `8×8` quantization constrains denoising/sharpening gains.

---

### RQ3 — Domain-Specific Handcrafted Features
**Question:** Can statistical, spatial-zoning, profile, texture, gradient, and relative anomaly-region descriptors effectively distinguish photovoltaic fault categories on `24 × 40` imagery?
- **Null Hypothesis ($H_{0,3}$):** Domain-specific handcrafted feature families do not significantly outperform raw flattened `960`-pixel vectors (`Raw_960`) when paired with identical classical classifiers.
- **Alternative Hypothesis ($H_{1,3}$):** Combining spatial-zoning, texture (`GLCM`/`LBP`), gradient (`HOG`/Sobel), and relative anomaly-region descriptors significantly outperforms raw pixel vectors on 12-class Macro-F1 and Binary ROC-AUC.
- **Independent Variables:** Feature family subsets (`F1` Statistical, `F2` Histogram, `F3` Spatial-Zone & Profiles, `F4` Texture, `F5` Gradient/HOG, `F6` Anomaly-Region, `F7` Optional Frequency, and selected combinations).
- **Dependent Variables:** Macro-F1, Balanced Accuracy, Per-class F1 (`Diode`, `Diode-Multi`, `Cell`, `Cracking`), extraction time.
- **Controlled Variables:** Fixed grouped split, fixed `P0`/winning preprocessing, fixed classical classifiers (`SVM`, `RF`, `LR`, `KNN`).
- **Required Experiments:** `E1` (raw baselines) & `E2` (ablation across feature families).
- **Statistical Analysis:** 5-fold CV paired comparisons + permutation/bootstrap CIs + McNemar's test.
- **Limitations:** Handcrafted descriptors cannot leverage unseen RGB cues (`Cell` vs. thin-film `Hot-Spot`).

---

### RQ4 — Classical Pattern Recognition vs. Deep Learning
**Question:** How do handcrafted feature-based classical classifiers compare against native-resolution CNNs and upsampled pretrained deep learning architectures under identical leakage-controlled splits?
- **Null Hypothesis ($H_{0,4}$):** There is no significant difference in Macro-F1 or Balanced Accuracy between the best classical Pattern Recognition pipeline, native-resolution CNN, and upsampled pretrained transfer-learning baseline under identical clean splits.
- **Alternative Hypothesis ($H_{1,4}$):** Significant differences exist in overall Macro-F1, minority-class recall, and accuracy-per-compute efficiency across paradigms.
- **Independent Variables:** Model paradigm (`Classical PR` vs. `Native 24×40 CNN` vs. `Upsampled Pretrained ResNet18` / optional `MobileNetV3`/`EfficientNet-B0`).
- **Dependent Variables:** Macro-F1, Balanced Accuracy, Accuracy, MCC, Binary ROC-AUC/PR-AUC, inference latency, parameter count.
- **Controlled Variables:** Identical `E0-C` grouped split, identical test set, identical random seeds (`5` seeds).
- **Required Experiments:** `E1`, `E2`, `E5`, `E8`.
- **Statistical Analysis:** Multi-seed mean ± std + McNemar's test on paired held-out test predictions with Holm-Bonferroni correction.
- **Limitations:** Deep baselines depend on optimization budget and pretrained ImageNet domain gap.

---

### RQ5 — Dimensionality Reduction & Feature Selection
**Question:** How do `PCA`, `LDA`, and supervised feature selection (`Mutual Information` / `Variance Threshold` / `Correlation Filter`) affect performance, interpretability, and computational cost?
- **Null Hypothesis ($H_{0,5}$):** Training-fitted dimensionality reduction or feature selection produces no significant change in Macro-F1 or inference latency compared to using the full standardized feature vector.
- **Alternative Hypothesis ($H_{1,5}$):** Training-fitted `PCA`/`LDA`/feature selection significantly reduces feature dimensionality and classifier latency while maintaining or improving generalization (mitigating curse of dimensionality on small minority classes).
- **Independent Variables:** Feature-processing strategy (`None`, `Variance+Corr Filter`, `PCA` `[95%, 99%]`, `LDA` `[C-1]`, `Mutual Information` top-$k$).
- **Dependent Variables:** Macro-F1, retained dimensionality, explained variance ratio, training/inference time.
- **Controlled Variables:** Fixed combined handcrafted feature matrix, fixed `SVM`/`RF`/`KNN`/`LR`, strictly fold-fitted transformers.
- **Required Experiments:** `E4`.
- **Statistical Analysis:** 5-fold paired t-test / Wilcoxon across folds + McNemar test on test set.
- **Limitations:** `LDA` rank is strictly capped at $\min(d, C-1)$ (`1` for binary, `11` for 12-class).

---

### RQ6 — Class Imbalance Handling
**Question:** Which imbalance-handling strategies improve minority-class recognition (`Diode-Multi`, `Soiling`, `Hot-Spot`, `Hot-Spot-Multi`) without contaminating validation or test sets?
- **Null Hypothesis ($H_{0,6}$):** Class weighting, weighted sampling, Focal Loss, and training-only geometric augmentation produce no significant improvement in Macro-F1 or minority-class F1 compared to unweighted training.
- **Alternative Hypothesis ($H_{1,6}$):** Imbalance-aware training (class weights / Focal Loss / training-only augmentation) significantly improves Macro-F1 and minority-class recall on the unmodified held-out test set.
- **Independent Variables:** Imbalance regime (`None`, `Class-Weighted`, `Weighted Random Sampler`, `Focal Loss`, `Training-Only Geometric Aug`).
- **Dependent Variables:** Macro-F1, Balanced Accuracy, per-class F1 for the 4 smallest classes (`Diode-Multi`, `Soiling`, `Hot-Spot-Multi`, `Hot-Spot`), majority `No-Anomaly` recall.
- **Controlled Variables:** Identical unmodified validation/test distributions, identical backbone/classifier.
- **Required Experiments:** `E6`.
- **Statistical Analysis:** Multi-seed Macro-F1 mean ± std + paired bootstrap on minority-class F1.
- **Limitations:** Synthetic augmentation on `24×40` JPEGs cannot invent absent physical defect diversity.

---

### RQ7 — Image Resolution Effects
**Question:** How does native `24 × 40` resolution compare with aspect-ratio-preserving upsampling and conventional square (`224 × 224`) resizing?
- **Null Hypothesis ($H_{0,7}$):** Input resolution (`24 × 40` native vs. aspect-preserved `48 × 80` / padded vs. square `224 × 224` bilinear/bicubic) has no significant effect on CNN classification performance when architecture and training setup are controlled.
- **Alternative Hypothesis ($H_{1,7}$):** Square `224 × 224` upsampling alters aspect-ratio geometry (`1.67×` horizontal stretch) and increases FLOPs dramatically without recovering new spatial information over native/aspect-preserved inputs.
- **Independent Variables:** Input resolution & aspect policy (`24×40` native, `48×80` aspect-preserved, `224×224` padded aspect-preserved, `224×224` squashed square).
- **Dependent Variables:** Macro-F1, Accuracy, FLOPs, GPU memory, inference time.
- **Controlled Variables:** Fixed CNN architecture (`Native_CNN` adapted for adaptive pooling + `ResNet18` stem comparison), identical training hyperparams & splits.
- **Required Experiments:** `E7`.
- **Statistical Analysis:** Multi-seed mean ± std + McNemar test + compute-ratio comparison.
- **Limitations:** Pretrained `ResNet18` kernels were learned at ImageNet scales, confounding pure resolution effects against filter-receptive-field mismatch.

---

### RQ8 — Computational Efficiency & Accuracy Trade-Off
**Question:** Which classical or deep approaches achieve the strongest balance between classification performance (`Macro-F1`), model footprint, and CPU/GPU latency?
- **Null Hypothesis ($H_{0,8}$):** No evaluated method achieves statistically comparable Macro-F1 with an order-of-magnitude lower parameter count, memory footprint, or inference latency.
- **Alternative Hypothesis ($H_{1,8}$):** Classical feature pipelines and compact native-resolution CNNs occupy the Pareto frontier of Macro-F1 per parameter/FLOP/millisecond compared to `224 × 224` transfer models.
- **Independent Variables:** Candidate pipelines from `E2–E7`.
- **Dependent Variables:** Macro-F1, Balanced Accuracy, feature extraction + inference time (CPU & GPU), trainable parameters, serialized model MB, peak RAM/VRAM.
- **Controlled Variables:** Standardized benchmarking hardware, `batch_size = 1` (single-image latency) and `batch_size = 32` (throughput).
- **Required Experiments:** `E8` computational profiling across frozen final models.
- **Statistical Analysis:** Pareto frontier dominance analysis + timing mean ± std across 1,000 test queries.
- **Limitations:** Hardware-specific runtime variance across CPU vs. GPU backends.
