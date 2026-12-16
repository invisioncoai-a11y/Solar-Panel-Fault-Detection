# Structured Paper Analysis — Ayunts2025

- **Title:** SlantNet: A Lightweight Neural Network for Thermal Fault Classification in Solar PV Systems
- **Authors:** Hrach Ayunts; Sos Agaian; Artyom Grigoryan
- **Year:** 2025
- **Venue:** Electronics (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.3390/electronics14071388
- **URL:** https://doi.org/10.3390/electronics14071388
- **Local PDF:** `papers/exact_benchmark/2025_Ayunts_SlantNet_A_Lightweight_Neural_Network_for.pdf`
- **Group Classification:** **Group A** (Exact_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 20000 (Text 20,000; Table 2 sums 20,006)
- **Task & Classes:** 12-class & Binary (12 classes; Both (12 & 2))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=None; Duplicates=No; Conflicts=No
- **Imbalance Method:** Train-only BIE/TIA + flip aug (16k->88k)

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 80/10/10 (16,000 / 2,000 / 2,000)
- **Augmentation Timing:** Strictly AFTER split (train-only)
- **Split Files Public:** No
- **Leakage Risk Assessment:** Low-Moderate (train-only aug; duplicates unaddressed)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=Yes (val/test kept raw)

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 40x40 (SlantNet) (Interpolation: Not Reported)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=No (1-ch for SlantNet); Norm=Not Reported; Enhance=BIE contrast stretch + INFERNO->TIA decolorization (train aug)
- **Augmentation Operations:** H/V/HV flips, BIE stretch, TIA decolor (Physical validity: Mostly (flips/contrast))

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** 2D Slant Transform orthogonal basis conv filters
- **Dimensionality Reduction:** None
- **Classical ML Models:** None
- **Deep Learning Models:** SlantNet + 8 scratch baselines (EfficientNet, MobileNetV3, Swin, ViT, ResNet50, etc.)
- **Training Config:** Input=1x40x40, Pretrain=No (all from scratch), Loss=Cross-Entropy, Opt=Adam, LR=0.001 (StepLR x0.5/10ep), BS=32, Epochs=50

## 5. Reported Results & Efficiency
- **Binary:** Acc=95.10% (SlantNet), F1=95.10% (calc from P=95.48, R=94.72? Not explicitly printed)
- **Multiclass:** Acc=82.75% (SlantNet), F1=Not Reported (Macro P=69.52%, R=66.83%)
- **Other Metrics:** Spec 98.15%; Val 84.30%
- **Compute / Size:** Params=3.36M, FLOPs=3.55 MMac, Inference=0.018 ms (55,431 img/s)
- **Reproducibility Score:** 4/5
