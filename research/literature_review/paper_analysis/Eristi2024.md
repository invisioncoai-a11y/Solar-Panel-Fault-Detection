# Structured Paper Analysis — Eristi2024

- **Title:** Early Hotspot Detection in Photovoltaic Modules using Deep Learning Methods
- **Authors:** Belkis Eristi
- **Year:** 2024
- **Venue:** Engineering and Technology Journal (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.47191/etj/v9i09.10
- **URL:** https://doi.org/10.47191/etj/v9i09.10
- **Local PDF:** `papers/modified_benchmark/2024_Eriti_Early_Hotspot_Detection_in_Photovoltaic_Modul.pdf`
- **Group Classification:** **Group B** (Modified_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 995 (495 Hotspot + 500 No-Anomaly (text says 998))
- **Task & Classes:** Binary Subset (Hotspot vs No-Anomaly) (2 classes; Binary (subset))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=Subset to 3 classes merged to 2; Duplicates=No; Conflicts=No
- **Imbalance Method:** Subsampling No-Anomaly to 500 + train aug

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 70/15/15 (697/149/149)
- **Augmentation Timing:** Strictly train-only
- **Split Files Public:** No
- **Leakage Risk Assessment:** Moderate (small 149-img test set)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=No

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> Not Reported (Interpolation: Not Reported)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=Yes (Jet colormap); Norm=Not Reported; Enhance=Jet false-color mapping
- **Augmentation Operations:** H-flip, +-45 deg rot, +-4 px shift (Physical validity: Yes)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** CNN transfer features
- **Dimensionality Reduction:** None
- **Classical ML Models:** None
- **Deep Learning Models:** ResNet-18, MobileNetV2, InceptionV3
- **Training Config:** Input=Not Reported, Pretrain=ImageNet (MATLAB), Loss=Not Reported, Opt=SGDM, LR=1e3 (typo in Table 2), BS=32, Epochs=60

## 5. Reported Results & Efficiency
- **Binary:** Acc=96.64% (Jet); 93.96% (orig), F1=96.69% (MobileNetV2 Jet); 96.64% (ResNet18 Jet)
- **Multiclass:** Acc=Not Applicable, F1=Not Applicable
- **Other Metrics:** Spec 96.0% (ResNet18 Jet)
- **Compute / Size:** Params=Not Reported, FLOPs=Not Reported, Inference=Not Reported
- **Reproducibility Score:** 2.5/5
