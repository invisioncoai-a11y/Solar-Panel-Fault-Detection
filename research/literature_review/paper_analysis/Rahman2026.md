# Structured Paper Analysis — Rahman2026

- **Title:** Photovoltaic panel failure detection using class-conditioned generative adversarial networks
- **Authors:** Md Moshfiqure Rahman; Paroma Chatterjee; Varsha Sen; Kamrul Hasan; Prashnna Gyawali; Anurag K. Srivastava
- **Year:** 2026
- **Venue:** Scientific Reports (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.1038/s41598-026-67806-1
- **URL:** https://doi.org/10.1038/s41598-026-67806-1
- **Local PDF:** `papers/exact_benchmark/2026_Rahman_Photovoltaic_panel_failure_detection_using_cl.pdf`
- **Group Classification:** **Group A** (Exact_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 20000 (Table 4 sums 20,006)
- **Task & Classes:** 12-class (and 11-class) (12 classes; Multiclass (12 & 11))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=None; Duplicates=No; Conflicts=No
- **Imbalance Method:** AC-GAN vs Conv Aug vs Oversampling vs Weighted CE (train-only)

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 80/20 held-out real test (4,000 test); train pool split 80/20 train/val; 5 seeds
- **Augmentation Timing:** Strictly AFTER split (train-only)
- **Split Files Public:** No
- **Leakage Risk Assessment:** Low-Moderate (strict holdout, 5 seeds; duplicates unaddressed)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=Yes (explicitly protects test set)

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 24x40 (AC-GAN); Not Reported (MobileNetV3) (Interpolation: Not Reported)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=Not Reported; Norm=[-1, 1] for AC-GAN; Enhance=None
- **Augmentation Operations:** H-flip, +-10 deg rot, 5% shift, mild Gaussian noise, intensity scale (Physical validity: Yes)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** MobileNetV3-Large deep features
- **Dimensionality Reduction:** None
- **Classical ML Models:** None
- **Deep Learning Models:** MobileNetV3-Large (ImageNet) + AC-GAN / WGAN-GP / cGAN
- **Training Config:** Input=1x24x40 (GAN), Pretrain=ImageNet-1k (classifier), Loss=CE w/ label smoothing 0.1, Opt=Adam, LR=3e-4 -> 1e-4 -> 5e-5, BS=64 (GAN), Epochs=20 (cls) / 200 (GAN)

## 5. Reported Results & Efficiency
- **Binary:** Acc=Not Applicable, F1=Not Applicable
- **Multiclass:** Acc=80.99 +/- 0.31% (Conv Aug); 78.35 +/- 0.46% (AC-GAN), F1=0.6777 (Conv Aug); 0.6168 (AC-GAN)
- **Other Metrics:** ECE 0.0150 (AC-GAN); 11-cl Acc 69%
- **Compute / Size:** Params=2.0M (AC-GAN), FLOPs=Not Reported, Inference=7.07 ms (T4)
- **Reproducibility Score:** 4.5/5
