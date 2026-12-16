# Structured Paper Analysis — Zhang2023

- **Title:** Infrared Fault Classification Based on the Siamese Network
- **Authors:** Lili Zhang; Xiuhui Wang; Qifu Bao; Bo Jia; Xuesheng Li; Yaru Wang
- **Year:** 2023
- **Venue:** Applied Sciences (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.3390/app132011457
- **URL:** https://doi.org/10.3390/app132011457
- **Local PDF:** `papers/modified_benchmark/2023_Zhang_Infrared_Fault_Classification_Based_on_the.pdf`
- **Group Classification:** **Group B** (Modified_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 1394 / 1394 (6 ISM-named classes, 24x40 (ambiguous source))
- **Task & Classes:** 6-class Subset (Siamese) (6 classes; Multiclass (6))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=None; Duplicates=No; Conflicts=No
- **Imbalance Method:** Siamese pair sampling

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 9:1 train:test; 20/class val
- **Augmentation Timing:** None
- **Split Files Public:** No
- **Leakage Risk Assessment:** Moderate (provenance ambiguous; pair sampling)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=No

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 24x40 (Interpolation: None (native))
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=Yes (3x24x40); Norm=Not Reported; Enhance=None
- **Augmentation Operations:** None (Physical validity: Not Applicable)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** CNN-AF (Adaptive Coord Attention + FFM)
- **Dimensionality Reduction:** None
- **Classical ML Models:** None
- **Deep Learning Models:** Siamese CNN-AF (0.9M) vs ResNet18/34, MobileNetV2, EfficientNetV2_s
- **Training Config:** Input=3x24x40, Pretrain=No (scratch), Loss=Contrastive + BCE, Opt=Adam, LR=0.01, BS=8, Epochs=75

## 5. Reported Results & Efficiency
- **Binary:** Acc=Not Applicable, F1=Not Applicable
- **Multiclass:** Acc=83.90% (6-class), F1=Not Reported
- **Other Metrics:** 0.10s predict time
- **Compute / Size:** Params=0.9M, FLOPs=Not Reported, Inference=Not Reported
- **Reproducibility Score:** 3/5
