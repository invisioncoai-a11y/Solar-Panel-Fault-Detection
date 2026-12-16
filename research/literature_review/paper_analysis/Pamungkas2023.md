# Structured Paper Analysis — Pamungkas2023

- **Title:** A Novel Approach for Efficient Solar Panel Fault Classification Using Coupled UDenseNet
- **Authors:** Radityo Fajar Pamungkas; Ida Bagus Krishna Yoga Utama; Yeong Min Jang
- **Year:** 2023
- **Venue:** Sensors (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.3390/s23104918
- **URL:** https://doi.org/10.3390/s23104918
- **Local PDF:** `papers/modified_benchmark/2023_Pamungkas_A_Novel_Approach_for_Efficient_Solar.pdf`
- **Group Classification:** **Group B** (Modified_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 120000 (Raw 20,000; aug 88k/110k/120k)
- **Task & Classes:** 12-class, 11-class, Binary (Raw + Aug) (12 classes; Both (2, 11, 12))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=None; Duplicates=No; Conflicts=No
- **Imbalance Method:** GT and GT+DCGAN oversampling to 10k/class

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 70/20/10, 75/20/5, 80/10/10
- **Augmentation Timing:** BEFORE split (for GT/GAN); Raw also reported
- **Split Files Public:** No
- **Leakage Risk Assessment:** Critical for GT/GAN (aug before split); Moderate for Raw
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=No

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 24x40 (Interpolation: None (native))
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=No (1-ch); Norm=Not Reported; Enhance=Brightness aug
- **Augmentation Operations:** H/V flip, shift, brightness, DCGAN (Physical validity: Mostly)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** Coupled U-Net + DenseNet features
- **Dimensionality Reduction:** None
- **Classical ML Models:** None
- **Deep Learning Models:** Coupled UDenseNet (13.9M params)
- **Training Config:** Input=24x40x1, Pretrain=No (scratch), Loss=Binary/Categorical CE, Opt=AdamW, LR=0.001, BS=32, Epochs=200 (ES 20)

## 5. Reported Results & Efficiency
- **Binary:** Acc=93.91% (raw); 99.39% (GT pre-split), F1=94% (raw); 99.39% (GT)
- **Multiclass:** Acc=80.4% (raw 12-cl); 95.72% (GT pre-split), F1=65% (raw 12-cl); 96-97% (GT)
- **Other Metrics:** 11-cl raw 67.9%, GT 96.65%
- **Compute / Size:** Params=13.9M, FLOPs=Not Reported, Inference=Not Reported
- **Reproducibility Score:** 3.5/5
