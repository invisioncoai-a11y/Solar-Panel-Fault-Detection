# Structured Paper Analysis — Aksoy2025

- **Title:** Benchmarking Vision Transformers and CNNs for Thermal Photovoltaic Fault Detection with Explainable AI Validation
- **Authors:** Serra Aksoy
- **Year:** 2025
- **Venue:** arXiv / SSRN (Preprint, Peer-Reviewed: No)
- **DOI:** 10.2139/ssrn.5430928
- **URL:** https://arxiv.org/abs/2509.07039
- **Local PDF:** `papers/modified_benchmark/2025_Aksoy_Benchmarking_Vision_Transformers_and_CNNs_for.pdf`
- **Group Classification:** **Group B** (Modified_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 10000 (20,000 binary; 10,000 11-class fault-only)
- **Task & Classes:** Binary (20k) & 11-class Fault-Only (10k) (11 classes; Both (2 & 11))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=Removed No-Anomaly for 11-class; Duplicates=No; Conflicts=No
- **Imbalance Method:** None (intentionally preserved)

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 70/15/15 stratified (14k/3k/3k; 7k/1.5k/1.5k)
- **Augmentation Timing:** None (omitted)
- **Split Files Public:** No
- **Leakage Risk Assessment:** Low-Moderate (clean protocol; duplicates unaddressed)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=No

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 128x128 (CNN) / 224x224 (ViT) (Interpolation: Cubic)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=Yes (3x replication); Norm=/255 or mean/std 0.5; Enhance=None
- **Augmentation Operations:** None (explicitly omitted) (Physical validity: Not Applicable)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** ViT / Swin / CNN features + XRAI XAI
- **Dimensionality Reduction:** None
- **Classical ML Models:** None
- **Deep Learning Models:** Swin-Tiny, ViT-Tiny, ResNet-18, EfficientNet-B0
- **Training Config:** Input=128x128x3 / 224x224x3, Pretrain=ImageNet, Loss=Cross-Entropy, Opt=Adam, LR=1e-4, BS=64 / 32, Epochs=10 / 15

## 5. Reported Results & Efficiency
- **Binary:** Acc=94% (ViT-Tiny, Swin-Tiny), F1=0.94 Macro F1
- **Multiclass:** Acc=73% (11-cl Swin-Tiny), F1=0.70 Macro F1 (Swin-Tiny)
- **Other Metrics:** Weighted F1 0.73; Soiling F1 0.27
- **Compute / Size:** Params=Not Reported, FLOPs=Not Reported, Inference=Not Reported
- **Reproducibility Score:** 4/5
