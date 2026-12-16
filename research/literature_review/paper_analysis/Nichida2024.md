# Structured Paper Analysis — Nichida2024

- **Title:** Computer vision and artificial intelligence for anomaly detection in photovoltaic panels
- **Authors:** Cleiber Nichida; Jose Luis Domingos; Carlos Roberto da Silveira Junior; Raphael Aquino Gomes; Ricardo Henrique Alves; Edipo Henrique Cremon; Renato Afonso Junior
- **Year:** 2024
- **Venue:** Revista de Gestao e Secretariado (GeSec) (Journal Article, Peer-Reviewed: Yes)
- **DOI:** 10.7769/gesec.v15i12.4570
- **URL:** https://doi.org/10.7769/gesec.v15i12.4570
- **Local PDF:** `papers/exact_benchmark/2024_Nichida_Computer_vision_and_artificial_intelligence_f.pdf`
- **Group Classification:** **Group A** (Exact_Benchmark)

## 1. Dataset Preparation & Cleaning
- **Original / Retained Samples:** 20000 / 20000 (Verified 20,000 counts in Table 1)
- **Task & Classes:** 12-class (Scen 1); 3-class (Scen 4) (12 classes; Multiclass (12 & 3))
- **Cleaning / Duplicate Handling / Conflict Handling:** Cleaning=None; Duplicates=No; Conflicts=No
- **Imbalance Method:** None in Scen 1; Aug balancing in Scen 2-4

## 2. Dataset Splitting & Leakage Audit
- **Split Protocol:** Scen 1: Not Reported; Scen 2-4: K-fold CV (K Not Reported)
- **Augmentation Timing:** Before CV in Scen 2-4
- **Split Files Public:** No
- **Leakage Risk Assessment:** High in Scen 2-4 (aug before CV); Unclear in Scen 1
- **Mentions Duplicates / Leakage:** Duplicates=No; Leakage=No

## 3. Preprocessing & Augmentation
- **Resolution:** 24x40 -> Not Reported (Interpolation: Not Reported)
- **Grayscale-to-RGB / Normalization / Enhancement:** RGB=Not Reported; Norm=[0, 1] scaling; Enhance=None
- **Augmentation Operations:** Rotations, H/V flips, brightness/contrast (Scen 2-4) (Physical validity: Partial)

## 4. Features, Dimensionality Reduction & Models
- **Feature Extraction:** Learned CNN features
- **Dimensionality Reduction:** None
- **Classical ML Models:** None
- **Deep Learning Models:** LeNet-5-based TensorFlow CNN
- **Training Config:** Input=Not Reported, Pretrain=No (scratch), Loss=Not Reported, Opt=Not Reported, LR=Not Reported, BS=Not Reported, Epochs=Not Reported

## 5. Reported Results & Efficiency
- **Binary:** Acc=Not Applicable, F1=Not Applicable
- **Multiclass:** Acc=Not Reported (Avg Recall 50.80% raw; 85.29% Scen 3), F1=Not Reported
- **Other Metrics:** 3-class O&M Avg Recall 95.23%
- **Compute / Size:** Params=Not Reported, FLOPs=Not Reported, Inference=Not Reported
- **Reproducibility Score:** 1/5
