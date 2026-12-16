# Structured Paper Analysis — Duranay2023

- **Title:** Fault Detection in Solar Energy Systems: A Deep Learning Approach
- **Authors:** Zeynep Bala Duranay
- **Year:** 2023
- **Venue:** Electronics (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.3390/electronics12214397
- **URL:** https://doi.org/10.3390/electronics12214397
- **Local PDF:** `papers/exact_benchmark/2023_Duranay_Fault_Detection_in_Solar_Energy_Systems.pdf`
- **Group Classification:** **Group A** (Exact_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 20000 (Exact 20,000)
- **Task & Classes:** 12-class (12 classes; Multiclass (12))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=None; Duplicates=No; Conflicts=No
- **Imbalance Method:** None reported

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 80:20 CNN fine-tune + 10-fold CV SVM on extracted features
- **Augmentation Timing:** None
- **Split Files Public:** No
- **Leakage Risk Assessment:** High (CNN trained on 80:20 before 10-fold CV + supervised NCA)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=No

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 224x224 + 16x(56x56) (Interpolation: Not Reported)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=Yes (3-ch implied); Norm=Feature z-score in SVM; Enhance=None
- **Augmentation Operations:** None (Physical validity: Not Applicable)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** Deep EfficientNet-B0 FC features (17x1000=17000)
- **Dimensionality Reduction:** Supervised NCA feature selection
- **Classical ML Models:** Quadratic SVM (OvO, C=1); ANN, KNN, NB, Tree compared
- **Deep Learning Models:** Exemplar EfficientNet-B0 (19 CNNs screened)
- **Training Config:** Input=224x224x3, Pretrain=ImageNet (MATLAB), Loss=Not Reported, Opt=Not Reported, LR=Not Reported, BS=Not Reported, Epochs=Not Reported

## 5. Reported Results & Efficiency
- **Binary:** Acc=Not Reported, F1=Not Reported
- **Multiclass:** Acc=93.93%, F1=89.82% (Avg F1)
- **Other Metrics:** Avg Sens 88.28%, Avg Spec 99.33%, Avg Prec 91.50%
- **Compute / Size:** Params=Not Reported, FLOPs=Not Reported, Inference=Not Reported
- **Reproducibility Score:** 2/5
