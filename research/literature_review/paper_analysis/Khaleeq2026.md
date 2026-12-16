# Structured Paper Analysis — Khaleeq2026

- **Title:** Deep Learning Architectures for Advanced Anomaly Detection in Solar Photovoltaic Systems
- **Authors:** Musab Bin Khaleeq; Mohammad Sarfraz
- **Year:** 2026
- **Venue:** Strategic Planning for Energy and the Environment (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.13052/spee1048-5236.45310
- **URL:** https://doi.org/10.13052/spee1048-5236.45310
- **Local PDF:** `papers/modified_benchmark/2026_Khaleeq_Deep_Learning_Architectures_for_Advanced_Anom.pdf`
- **Group Classification:** **Group B** (Modified_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 13965 (Table 1 sums 20,006 + contiguous IDs; ~2,793 test imgs (~13,965 implied))
- **Task & Classes:** Binary in Results (12/11 in text) (2 classes; Binary (results) / Multiclass (text))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=Manual/auto QA removing degraded/blurry + duplicate removal; Duplicates=Yes (removed train-test duplicates); Conflicts=No
- **Imbalance Method:** Stratified sampling + augmentation

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 80/20 stratified (~2,793 test)
- **Augmentation Timing:** Unclear
- **Split Files Public:** No
- **Leakage Risk Assessment:** Moderate (deduped train-test; internal text/table contradictions)
- **Mentions Duplicates / Leakage:** Duplicates=Yes (Sec. 2.1.4 p. 7); Leakage=Yes (Sec. 2.1.4 + contiguous IDs Table 1)

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 224x224 (Interpolation: Bilinear)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=Yes (method unreported); Norm=Not Reported; Enhance=Contrast adjust in QA
- **Augmentation Operations:** Rot, H/V flip, shear, zoom, brightness/contrast, Gaussian noise, elastic (Physical validity: Partial)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** CNN transfer features
- **Dimensionality Reduction:** None
- **Classical ML Models:** None
- **Deep Learning Models:** ResNet18, VGG16, DenseNet121, EfficientNetV2B0, AlexNet, Baseline CNN
- **Training Config:** Input=224x224x3, Pretrain=ImageNet, Loss=Cross-Entropy, Opt=Adam, LR=0.001, BS=Not Reported, Epochs=20 (ES 5)

## 5. Reported Results & Efficiency
- **Binary:** Acc=91.1% (Table 3) / 91.2% (text) ResNet18, F1=91.5% (ResNet18)
- **Multiclass:** Acc=Not Reported, F1=Not Reported
- **Other Metrics:** Grayscale 24x40 CNN 72.0% Acc
- **Compute / Size:** Params=Not Reported, FLOPs=Not Reported, Inference=Not Reported
- **Reproducibility Score:** 2/5
