# Structured Paper Analysis — Dekhandji2025

- **Title:** Deep Learning-Powered PV System Fault Identification and Categorization
- **Authors:** Fatma Zohra Dekhandji; Abdelmadjid Recioui; Bouchra Feriel Khaldi; Reguia Ihssane Mekhanet
- **Year:** 2025
- **Venue:** Mitteilungen Klosterneuburg (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.61586/j36ou
- **URL:** https://doi.org/10.61586/j36ou
- **Local PDF:** `papers/modified_benchmark/2025_Dekhandji_Deep_LearningPowered_PV_System_Fault_Identifi.pdf`
- **Group Classification:** **Group B** (Modified_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 20000 (No-Anomaly undersampled to 6k + minority oversampled)
- **Task & Classes:** 12-class (Undersampled + Oversampled) (12 classes; Multiclass (12))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=None; Duplicates=No; Conflicts=No
- **Imbalance Method:** Undersampling + Random Oversampling + Albumentations + Class Weights

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 80/20 train/val + unseen test (counts & order unreported)
- **Augmentation Timing:** Unclear (likely before split)
- **Split Files Public:** No
- **Leakage Risk Assessment:** High (random oversampling order unclear)
- **Mentions Duplicates / Leakage:** Duplicates=No (only oversampling duplication); Leakage=No

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 24x40 (Interpolation: None (native))
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=No (grayscale); Norm=Not Reported; Enhance=None
- **Augmentation Operations:** Rotations, flips, scaling, elastic distortions (Physical validity: Partial)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** Custom CNN features
- **Dimensionality Reduction:** None
- **Classical ML Models:** None (SMOTE tested & dropped)
- **Deep Learning Models:** Custom 5-conv CNN
- **Training Config:** Input=24x40x1, Pretrain=No (scratch), Loss=Weighted CE, Opt=Not Reported, LR=0.0001 / 0.0005, BS=64, Epochs=Not Reported (ES 10)

## 5. Reported Results & Efficiency
- **Binary:** Acc=Not Applicable, F1=Not Applicable
- **Multiclass:** Acc=68.50% (LR=5e-4); 66.81% (LR=1e-4), F1=0.8146 (LR=5e-4); 0.7796 (LR=1e-4)
- **Other Metrics:** AUC-PR 0.7090; G-Mean 0.8522
- **Compute / Size:** Params=Not Reported, FLOPs=Not Reported, Inference=Not Reported
- **Reproducibility Score:** 1.5/5
