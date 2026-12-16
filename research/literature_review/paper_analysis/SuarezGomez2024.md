# Structured Paper Analysis — SuarezGomez2024

- **Title:** Integrated Thermal Monitoring System for Solar PV Panels: An Approach Based on TinyML and Edge Computing
- **Authors:** Andres David Suarez-Gomez; Jorge Orlando Bareno Quintero
- **Year:** 2024
- **Venue:** CEUR Workshop Proceedings (ICAIW 2024) (Workshop Paper, Peer-Reviewed: Yes)
- **DOI:** Not Assigned
- **URL:** https://ceur-ws.org/Vol-3795/icaiw_waai_2.pdf
- **Local PDF:** `papers/exact_benchmark/2024_SurezGmez_Integrated_Thermal_Monitoring_System_for_Sola.pdf`
- **Group Classification:** **Group A** (Exact_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 20000 (Exact 20,000)
- **Task & Classes:** 12-class & Binary (12 classes; Both (12 & 2))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=None; Duplicates=No; Conflicts=No
- **Imbalance Method:** None

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** 80/20 per-label train/test (Edge Impulse)
- **Augmentation Timing:** None
- **Split Files Public:** No
- **Leakage Risk Assessment:** Moderate (duplicates unaddressed)
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=No

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> Not Reported (Interpolation: Not Reported)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=Not Reported; Norm=Edge Impulse default; Enhance=None
- **Augmentation Operations:** None (Physical validity: Not Applicable)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** Learned CNN features
- **Dimensionality Reduction:** None
- **Classical ML Models:** None
- **Deep Learning Models:** Edge Impulse TinyML 2D CNN (Model 1a/1b/2a/2b; float32 & int8)
- **Training Config:** Input=Not Reported, Pretrain=No (scratch), Loss=Not Reported, Opt=Not Reported, LR=Not Reported, BS=Not Reported, Epochs=20-30

## 5. Reported Results & Efficiency
- **Binary:** Acc=87.7% (float32 & int8), F1=Not Reported
- **Multiclass:** Acc=69.0% (float32) / 68.8% (int8), F1=Not Reported
- **Other Metrics:** ROC-AUC 0.90 (12-cl), 0.88 (bin)
- **Compute / Size:** Params=Not Reported, FLOPs=Not Reported, Inference=190 ms (12-cl int8) / 132 ms (bin int8) on Arduino
- **Reproducibility Score:** 2/5
