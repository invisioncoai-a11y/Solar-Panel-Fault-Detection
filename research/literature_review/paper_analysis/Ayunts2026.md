# Structured Paper Analysis — Ayunts2026

- **Title:** Solar Photovoltaic System Fault Classification via Hierarchical Deep Learning with Imbalanced Multi-Class Thermal Dataset
- **Authors:** Hrach Ayunts; Sos S. Agaian; Artyom M. Grigoryan
- **Year:** 2026
- **Venue:** Energies (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.3390/en19020462
- **URL:** https://doi.org/10.3390/en19020462
- **Local PDF:** `papers/modified_benchmark/2026_Ayunts_Solar_Photovoltaic_System_Fault_Classificatio.pdf`
- **Group Classification:** **Group B** (Modified_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 19173 (Removed Offline-Module (827); merged multi-variants)
- **Task & Classes:** 8-Class Hierarchical (19,173 imgs) (8 classes; Hierarchical (2 + 7 = 8))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=Removed Offline-Module + merged Cell/Diode/HS pairs; Duplicates=No; Conflicts=Quantified 92% SSIM overlap
- **Imbalance Method:** Hierarchical 2-stage + train-only contrast-preserving MixUp (15.3k->22.5k)

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 80/10/10 stratified (15,337/1,916/1,920)
- **Augmentation Timing:** Strictly AFTER split (train-only)
- **Split Files Public:** No
- **Leakage Risk Assessment:** Low (strictly post-split; explicitly notes missing site/flight IDs)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=Yes (explicitly prevented + metadata gap noted)

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 80x80 (SlantNet) / 224x224 (Interpolation: Not Reported)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=No (SlantNet) / Yes (others); Norm=Contrast-preserving MixUp; Enhance=STD-matched MixUp
- **Augmentation Operations:** H/V flips + contrast-preserving MixUp (Physical validity: Yes)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** SlantNet orthogonal transform + Swin-T
- **Dimensionality Reduction:** None (HOG/LBP for similarity audit only)
- **Classical ML Models:** None
- **Deep Learning Models:** Swin-T, EfficientNet-V2, MobileNet-V3, SlantNet, ShuffleNetV2, ResNet50, AlexNet, SqueezeNet, ViT-B/16
- **Training Config:** Input=80x80x1 / 224x224x3, Pretrain=Not Reported, Loss=Cross-Entropy (+WCE/LS ablation), Opt=AdamW, LR=1e-3 / 5e-4, BS=32, Epochs=50

## 5. Reported Results & Efficiency
- **Binary:** Acc=96.41% (MobileNet-V3); 96.25% (Swin-T), F1=96.19% (MobileNet-V3)
- **Multiclass:** Acc=89.48% (8-cl Swin-T); 86.15% (SlantNet), F1=80.50% Macro F1 (Swin-T); 73.03% (SlantNet)
- **Other Metrics:** Weighted F1 89.43%; SlantNet 21M FLOPs, 0.76 ms
- **Compute / Size:** Params=55.17M (Swin) / 26.36M (SlantNet), FLOPs=4680M (Swin) / 21M (SlantNet), Inference=57.08 ms (Swin) / 0.76 ms (SlantNet)
- **Reproducibility Score:** 4.5/5
