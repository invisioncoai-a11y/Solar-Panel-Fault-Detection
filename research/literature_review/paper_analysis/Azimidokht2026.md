# Structured Paper Analysis — Azimidokht2026

- **Title:** Joint-Embedding Predictive Architecture for Solar PV Panel Fault Classification
- **Authors:** Seyyedhamid Azimidokht; Mehdi Monemi; Abdelhak Kharbouch; Farid Hamzehaghdam; Mehdi Rasti; Jamshid Aghaei; Emil Kurvinen
- **Year:** 2026
- **Venue:** arXiv (Preprint, Peer-Reviewed: No)
- **DOI:** 10.48550/arxiv.2607.09205
- **URL:** https://arxiv.org/abs/2607.09205
- **Local PDF:** `papers/exact_benchmark/2026_Azimidokht_JointEmbedding_Predictive_Architecture_for_So.pdf`
- **Group Classification:** **Group A** (Exact_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 20000 (Exact 20,000)
- **Task & Classes:** 12-class & Binary (12 classes; Both (12 & 2))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=None; Duplicates=No; Conflicts=No
- **Imbalance Method:** Inverse train-freq class-weighted CE

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 81/9/10 stratified (16,200/1,800/2,000), 10 runs
- **Augmentation Timing:** Strictly AFTER split (train-only)
- **Split Files Public:** GitHub code
- **Leakage Risk Assessment:** Low-Moderate (10 runs, train-only aug; duplicates unaddressed)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=No

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 224x224 (Interpolation: Not Reported)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=Yes (3-ch ImageNet); Norm=ImageNet mean/std; Enhance=None
- **Augmentation Operations:** H/V flips (p=0.5), brightness jitter (0.5) (Physical validity: Mostly (brightness alters intensity))

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** StoP-JEPA ViT-B/16 + EfficientNetV2-S dual fusion
- **Dimensionality Reduction:** Linear+LayerNorm+GELU projection
- **Classical ML Models:** None
- **Deep Learning Models:** JEFFNet + 10 baselines (GEPFNet, MobileNetV4, EfficientNetV2, SwinV2, ResNet50, ViT-S)
- **Training Config:** Input=224x224x3, Pretrain=ImageNet-1k (StoP-JEPA), Loss=Class-Weighted CE, Opt=Not Reported, LR=3e-4 / 1e-5, BS=128, Epochs=100 (10 frozen + 90)

## 5. Reported Results & Efficiency
- **Binary:** Acc=94.78 +/- 0.56%, F1=94.69 +/- 0.59%
- **Multiclass:** Acc=83.88 +/- 0.73%, F1=72.60 +/- 1.96% (Macro)
- **Other Metrics:** Macro AUC 96.47%, MCC 77.33% (12-cl)
- **Compute / Size:** Params=108.6M, FLOPs=Not Reported, Inference=Not Reported
- **Reproducibility Score:** 4.5/5
