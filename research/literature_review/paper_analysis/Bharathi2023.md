# Structured Paper Analysis — Bharathi2023

- **Title:** A Swin Transformer in the Classification of IR Images of Photovoltaic Module
- **Authors:** S. Bharathi; P. Venkatesan
- **Year:** 2023
- **Venue:** Dogo Rangsang Research Journal (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.36893/drsr.2023.v13i4n13.059-070
- **URL:** https://doi.org/10.36893/drsr.2023.v13i4n13.059-070
- **Local PDF:** `papers/modified_benchmark/2023_SBharathi_A_SWIN_TRANSFORMER_IN_THE_CLASSIFICATION.pdf`
- **Group Classification:** **Group B** (Modified_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 45000 (11 fault classes; No-Anomaly excluded)
- **Task & Classes:** 11-class Fault-Only (DCGAN) (11 classes; Multiclass (11))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=Excluded No-Anomaly; Duplicates=No; Conflicts=No
- **Imbalance Method:** 45k DCGAN synthetic balancing

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 80/20 + val_split 0.1 (43,956/44/1,000 in Table 4)
- **Augmentation Timing:** BEFORE split
- **Split Files Public:** No
- **Leakage Risk Assessment:** Critical (DCGAN before split)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=No

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 (40x28 noted) -> 32x32 (Interpolation: Not Reported)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=Yes (3-ch); Norm=/255; Enhance=None
- **Augmentation Operations:** DCGAN, RandomCrop, RandomFlip (Physical validity: Synthetic)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** Swin Transformer patch embeddings
- **Dimensionality Reduction:** None
- **Classical ML Models:** None
- **Deep Learning Models:** Swin Transformer
- **Training Config:** Input=32x32x3, Pretrain=No (scratch), Loss=Categorical CE (label smooth 0.1), Opt=AdamW, LR=1e-3, BS=128, Epochs=40

## 5. Reported Results & Efficiency
- **Binary:** Acc=Not Applicable, F1=Not Applicable
- **Multiclass:** Acc=92.2% (11-class, 8x8 patch), F1=Not Reported
- **Other Metrics:** Top-5 Acc 99.04%; 4x4 patch collapsed to 1.85%
- **Compute / Size:** Params=Not Reported, FLOPs=Not Reported, Inference=Not Reported
- **Reproducibility Score:** 2/5
