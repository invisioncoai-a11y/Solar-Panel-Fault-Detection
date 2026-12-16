# Structured Paper Analysis — Abdulkhaleq2026

- **Title:** Automatic Fault detection of solar system based on data analysis using IRT images and deep learning CNN - LSTM strategy
- **Authors:** Ayman Moustafa Abdulkhaleq; Hagag Maher; Mohamed Fahmy
- **Year:** 2026
- **Venue:** Research Square (Preprint, Peer-Reviewed: No)
- **DOI:** 10.21203/rs.3.rs-9238476/v1
- **URL:** https://doi.org/10.21203/rs.3.rs-9238476/v1
- **Local PDF:** `papers/modified_benchmark/2026_Abdulkhaleq_Automatic_Fault_detection_of_solar_system.pdf`
- **Group Classification:** **Group B** (Modified_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 40000 (Table 1 sums to 40,000 (exact 2x))
- **Task & Classes:** 12-class (Doubled 40,000-image set) (12 classes; Multiclass (12))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=None; Duplicates=No (dataset doubled); Conflicts=No
- **Imbalance Method:** Class-weighted loss (contradicted by Sec. 3.4)

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 70/20/10 stated vs 40,000 test in Table 1
- **Augmentation Timing:** Unexplained 2x doubling
- **Split Files Public:** No
- **Leakage Risk Assessment:** Critical (40,000 exact 2x duplication + contradictions)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=No

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 24x40 / 40x24 (Interpolation: None)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=Yes (OpenCV JET); Norm=None; Enhance=JET pseudo-colormap
- **Augmentation Operations:** None stated (Physical validity: Not Applicable)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** CNN / CNN-LSTM
- **Dimensionality Reduction:** AE+SVM / AE+KNN baselines
- **Classical ML Models:** AE+SVM (65.8%), AE+KNN (64.4%)
- **Deep Learning Models:** CNN-LSTM (523k) / Simple CNN (252k); InceptionV3, VGG16, ResNet50
- **Training Config:** Input=24x40x3, Pretrain=No (scratch), Loss=Weighted CE, Opt=Adam, LR=0.001, BS=Not Reported, Epochs=175

## 5. Reported Results & Efficiency
- **Binary:** Acc=Not Applicable, F1=Not Applicable
- **Multiclass:** Acc=98.82% (40k Table 1); 99.06% (claimed), F1=0.9882
- **Other Metrics:** ResNet50 70.4%, VGG16 70.0%, InceptionV3 69.0%
- **Compute / Size:** Params=252k / 523k, FLOPs=Not Reported, Inference=0.703 - 2.16 ms
- **Reproducibility Score:** 1/5
