# Structured Paper Analysis — Qader2025

- **Title:** Boosting Solar Panel Reliability: An Attention-Enhanced Deep Learning Model for Anomaly Detection
- **Authors:** M. R. Qader; Fatema A. Albalooshi
- **Year:** 2025
- **Venue:** Energies (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.3390/en18246591
- **URL:** https://doi.org/10.3390/en18246591
- **Local PDF:** `papers/exact_benchmark/2025_Qader_Boosting_Solar_Panel_Reliability_An_Attention.pdf`
- **Group Classification:** **Group A** (Exact_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 20000 (Exact 20,000)
- **Task & Classes:** 12-class (12 classes; Multiclass (12))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=None on ISM; Duplicates=No; Conflicts=No
- **Imbalance Method:** Inverse-frequency weighted cross-entropy

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 70/15/15 stratified (seed 42; 3 independent runs)
- **Augmentation Timing:** Strictly AFTER split (train-only)
- **Split Files Public:** No
- **Leakage Risk Assessment:** Low-Moderate (train-only norm/aug, 3 runs; duplicates unaddressed)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=Yes (on PV Systems-AD)

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 224x224 (Interpolation: Not Reported)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=Yes (implied); Norm=Train mean/std z-score; Enhance=None
- **Augmentation Operations:** H/V flips, +-10 deg rotation (Physical validity: Yes)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** CNN + Channel & Spatial Attention (CBAM-like)
- **Dimensionality Reduction:** None
- **Classical ML Models:** None
- **Deep Learning Models:** SolarAttnNet + 6 scratch baselines (CBAM-ResNet50, DenseNet121, EfficientNetB0, ResNet50)
- **Training Config:** Input=224x224, Pretrain=No (scratch), Loss=Weighted Cross-Entropy, Opt=Adam, LR=0.001 (x0.1/7ep), BS=32, Epochs=25

## 5. Reported Results & Efficiency
- **Binary:** Acc=Not Applicable, F1=Not Applicable
- **Multiclass:** Acc=92.1 +/- 0.2%, F1=91.5 +/- 0.3%
- **Other Metrics:** Other datasets: PV Systems-AD 94.1%, Roboflow 89.6%
- **Compute / Size:** Params=12.3M, FLOPs=4.2 GFLOPs, Inference=18.5 ms (T4)
- **Reproducibility Score:** 4/5
