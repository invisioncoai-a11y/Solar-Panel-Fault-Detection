# Structured Paper Analysis — Disken2026

- **Title:** Fault Detection in Solar Panels with a Lightweight Differential Convolutional Network and One-Class Classification
- **Authors:** Nihal Bayramoglu Disken
- **Year:** 2026
- **Venue:** Sustainability (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.3390/su18052247
- **URL:** https://doi.org/10.3390/su18052247
- **Local PDF:** `papers/modified_benchmark/2026_Diken_Fault_Detection_in_Solar_Panels_with.pdf`
- **Group Classification:** **Group B** (Modified_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 20000 (Table 2 sums 20,006; test=994 fault)
- **Task & Classes:** Binary (Fault vs No-Fault) (2 classes; Binary)
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=None; Duplicates=No; Conflicts=No
- **Imbalance Method:** One-class TOC-Softmax loss + binary merge

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 80/10/10 fixed seed + 10-fold CV
- **Augmentation Timing:** Strictly AFTER split (online train-only)
- **Split Files Public:** No
- **Leakage Risk Assessment:** Low-Moderate (train-only aug; duplicates unaddressed)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=Yes (critiques [38] pre-split aug)

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 40x24 (native) (Interpolation: None (native))
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=No (1-ch grayscale); Norm=Not Reported; Enhance=None
- **Augmentation Operations:** H/V flip, <=10% shift, [0.8,1.2] brightness (Physical validity: Yes)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** Fixed 4-direction Differential Convolution filters
- **Dimensionality Reduction:** 128-D FC embedding
- **Classical ML Models:** None
- **Deep Learning Models:** Lightweight DiffConv CNN + TOC-Softmax / OC-Softmax / ArcFace / AM-Softmax
- **Training Config:** Input=1x40x24, Pretrain=No (scratch), Loss=TOC-Softmax, Opt=AdamW, LR=1e-3 (x0.5/10ep), BS=32, Epochs=50 (ES 10)

## 5. Reported Results & Efficiency
- **Binary:** Acc=94.98% (aug); 93.68% (raw); 92.27 +/- 0.98% (10-fold CV), F1=0.946
- **Multiclass:** Acc=Not Applicable, F1=Not Applicable
- **Other Metrics:** Subclass recalls 71.95%-98.94% (Offline-Module lowest)
- **Compute / Size:** Params=1.4M, FLOPs=Not Reported, Inference=Not Reported
- **Reproducibility Score:** 4/5
