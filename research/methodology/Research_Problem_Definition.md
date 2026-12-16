# Research Problem Definition

## 1. Course & Research Context
- **Course:** Master's-Level Pattern Recognition, Yarmouk University.
- **Original Course Topic:** *Fault Detection in Solar Panels from UAV Images*.
- **Approved Research Direction:** *Leakage-Aware Domain-Specific Pattern Recognition for Low-Resolution Infrared Photovoltaic Fault Classification: A Controlled Comparison of Classical Machine Learning and Deep Learning*.
- **Deadline:** December 31, 2026 (12:00 AM).

## 2. Benchmark Reality & Problem Statement
Although `InfraredSolarModules` (`20,000` `24 × 40` 8-bit grayscale infrared crops, `12` classes) is the primary public benchmark for PV infrared module classification, Phases 1 and 2 established four foundational problems:
1. **Uncontrolled Data Leakage & Label Conflicts:** `22` byte-identical duplicate pairs (`16` within-class, `6` cross-class with conflicting labels), `69` sub-2.0-RMSE near-duplicates (including `4` Normal-vs-Anomaly conflicts at `RMSE ≤ 1.1`), strictly contiguous per-class numeric ID blocks (`0–19999`), and `21.4%` of prior studies applying augmentation/resampling before splitting.
2. **Absence of Classical Pattern Recognition Benchmarks:** `0/28` verified Group A/B empirical studies systematically evaluated classical handcrafted texture, gradient, spatial-zone, and relative-anomaly descriptors (`GLCM`, `LBP`, `HOG`, spatial moments) with fold-fitted `PCA`/`LDA` and classical classifiers (`Logistic Regression`, `SVM`, `Random Forest`, `k-NN`).
3. **Unresolved Resolution vs. Capacity Confounding:** Most deep learning studies upsample `24 × 40` grayscale images (`960` pixels) to `224 × 224` RGB (`50,176` pixels, `52×` pixel inflation with `1.67:1` aspect distortion) without testing whether native-resolution compact CNNs or classical features perform comparably at vastly lower cost.
4. **Severe Multiclass Imbalance (`57.14:1`):** Minority faults (`Diode-Multi` `n=175`, `Soiling` `n=204`, `Hot-Spot-Multi` `n=246`, `Hot-Spot` `n=249`) consistently suffer poor Macro-F1 when evaluated cleanly without test-set contamination.

## 3. Mandatory Scope Boundaries (Derived From Data Provenance)
- Pixel values `[0, 255]` are non-radiometric 8-bit grayscale intensities and **must not** be converted to degrees Celsius (`°C`).
- Upsampling **does not** recover missing physical spatial information.
- Original annotations are **image-level anomaly categories**; object detection and segmentation are unsupported.
- Because solar farm, UAV/manned flight, and module IDs are absent, **site-level generalization cannot be claimed**, and the benchmark **cannot** be described as exclusively UAV-acquired.
- Ground-truth labels remain the fixed reference; no model predictions may alter or generate dataset labels.
