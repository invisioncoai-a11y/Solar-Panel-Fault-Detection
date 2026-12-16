# Structured Paper Analysis — Ayunts2024

- **Title:** Enhancing Thermal Image Classification with Novel Quality Metric-Based Augmentation Techniques
- **Authors:** Hrach Y. Ayunts
- **Year:** 2024
- **Venue:** Mathematical Problems of Computer Science (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.51408/1963-0125
- **URL:** https://doi.org/10.51408/1963-0125
- **Local PDF:** `papers/modified_benchmark/2024_Ayunts_Enhancing_Thermal_Image_Classification_with_N.pdf`
- **Group Classification:** **Group B** (Modified_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 100000 (10k normal vs 10k anomaly)
- **Task & Classes:** Binary (20k -> 100k aug) (2 classes; Binary)
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=None; Duplicates=No; Conflicts=No
- **Imbalance Method:** Balanced binary (10k vs 10k)

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 80/10/10 (val & test also multiplied 5x to 10k/10k!)
- **Augmentation Timing:** Multiplied val & test sets (Table 2)
- **Split Files Public:** No
- **Leakage Risk Assessment:** High in A1-A4 (augmented test set); Low in A0
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=No

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 224x224 / 227x227 (Interpolation: Not Reported)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=Yes (implied); Norm=Not Reported; Enhance=BIE contrast stretch (A4)
- **Augmentation Operations:** H/V/HV flips + BIE contrast stretch (Physical validity: Yes)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** CNN/Swin deep features
- **Dimensionality Reduction:** None
- **Classical ML Models:** None
- **Deep Learning Models:** MobileNetV3-Small, SwinV2-T, ShuffleNetV2, ResNet50, AlexNet, SqueezeNet
- **Training Config:** Input=224x224 / 227x227, Pretrain=Not Reported, Loss=Cross-Entropy, Opt=SGD, LR=0.001, BS=32, Epochs=30

## 5. Reported Results & Efficiency
- **Binary:** Acc=94.59% (MobileNetV3, A4); 92.65% (A0 raw), F1=Not Reported (P=94.18%, R=94.64%)
- **Multiclass:** Acc=Not Applicable, F1=Not Applicable
- **Other Metrics:** Spec 97.23%; SwinV2 93.85%
- **Compute / Size:** Params=1.2M - 61M, FLOPs=Not Reported, Inference=Not Reported
- **Reproducibility Score:** 3.5/5
