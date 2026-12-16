# Structured Paper Analysis — Millendorf2020

- **Title:** Infrared Solar Module Dataset for Anomaly Detection
- **Authors:** Matthew Millendorf; Edward Obropta; Nikhil Vadhavkar
- **Year:** 2020
- **Venue:** ICLR 2020 Workshop on AI for Earth Sciences (Workshop Paper, Peer-Reviewed: Yes)
- **DOI:** Not Assigned
- **URL:** https://ai4earthscience.github.io/iclr-2020-workshop/papers/ai4earth22.pdf
- **Local PDF:** `papers/exact_benchmark/2020_Millendorf_Infrared_Solar_Module_Dataset_Anomaly_Detection.pdf`
- **Group Classification:** **Group A** (Original_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 20000 (Table 1 sums to 20006)
- **Task & Classes:** Dataset Benchmark Definition (12 classes; Both defined (11+1))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=None (dataset release); Duplicates=No; Conflicts=No
- **Imbalance Method:** None (highlighted as open problem)

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** Not Applicable (no model evaluated)
- **Augmentation Timing:** Not Applicable
- **Split Files Public:** No
- **Leakage Risk Assessment:** Low (no ML run)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=No

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> 24x40 (Interpolation: Not Applicable)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=No (1-ch L); Norm=Not Reported; Enhance=None
- **Augmentation Operations:** None (Physical validity: Not Applicable)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** None
- **Dimensionality Reduction:** None
- **Classical ML Models:** None
- **Deep Learning Models:** None (benchmarking listed as Milestone 1)
- **Training Config:** Input=24x40x1, Pretrain=Not Applicable, Loss=Not Applicable, Opt=Not Applicable, LR=Not Applicable, BS=Not Applicable, Epochs=Not Applicable

## 5. Reported Results & Efficiency
- **Binary:** Acc=Not Reported, F1=Not Reported
- **Multiclass:** Acc=Not Reported, F1=Not Reported
- **Other Metrics:** Real-world anomaly rate 2.2% cited (Fig. 2)
- **Compute / Size:** Params=Not Applicable, FLOPs=Not Applicable, Inference=Not Applicable
- **Reproducibility Score:** 5/5 (dataset+paper)
