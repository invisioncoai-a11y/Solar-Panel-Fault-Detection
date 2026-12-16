# Structured Paper Analysis — Acikgoz2022

- **Title:** Classification of Hotspots in Photovoltaic Modules with Deep Learning Methods
- **Authors:** Hakan Acikgoz; Deniz Korkmaz; Cigdem Dandil
- **Year:** 2022
- **Venue:** Turkish Journal of Science and Technology (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.55525/tjst.1158854
- **URL:** https://doi.org/10.55525/tjst.1158854
- **Local PDF:** `papers/modified_benchmark/2022_Akgz_Classification_of_Hotspots_in_Photovoltaic_Mo.pdf`
- **Group Classification:** **Group B** (Modified_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 10495 (495 Hotspot + 10000 No-Anomaly)
- **Task & Classes:** Binary Subset (Hotspot vs No-Anomaly) (2 classes; Binary (subset))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=Excluded 9 other fault classes; Duplicates=No; Conflicts=No
- **Imbalance Method:** Train aug (347->1388) + No-Anomaly undersampling (to 1388 train, 74 test)

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 70/15/15 (test = 74+74 = 148)
- **Augmentation Timing:** After split (train-only per Sec. 2)
- **Split Files Public:** No
- **Leakage Risk Assessment:** Moderate (tiny 148-img test set; 495 hotspot includes 249+246)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=No

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 227x227 / 224x224 (Interpolation: Not Reported)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=Yes (3-ch); Norm=Not Reported; Enhance=Gaussian sharpen/filter as aug
- **Augmentation Operations:** 180-deg rot, 2D Gaussian filter, Gaussian sharpen (SD=1.5) (Physical validity: Yes)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** CNN transfer features
- **Dimensionality Reduction:** None
- **Classical ML Models:** None
- **Deep Learning Models:** AlexNet, MobileNet-v2, ShuffleNet, GoogLeNet, SqueezeNet, ResNet-50
- **Training Config:** Input=227x227x3 / 224x224x3, Pretrain=ImageNet (MATLAB), Loss=Not Reported, Opt=SGDM, LR=1e-3, BS=32, Epochs=40

## 5. Reported Results & Efficiency
- **Binary:** Acc=98.65% (AlexNet), F1=98.67% (AlexNet)
- **Multiclass:** Acc=Not Applicable, F1=Not Applicable
- **Other Metrics:** MobileNetV2 97.30%, ResNet50 94.59%
- **Compute / Size:** Params=1.24M - 61M, FLOPs=Not Reported, Inference=Not Reported
- **Reproducibility Score:** 3/5
