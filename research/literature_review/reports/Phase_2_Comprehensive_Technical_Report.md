# Phase 2 Comprehensive Technical Report — Systematic Literature Review, Benchmark Analysis, and Research Gap Identification

**Project:** Independent Master's-Level Pattern Recognition Project — *Fault Detection in Solar Panels from UAV Images*  
**Direction:** *Low-Resolution Infrared Photovoltaic Fault Classification Using Classical and Deep Learning Pattern Recognition Techniques*  
**Benchmark Dataset:** `InfraredSolarModules` (Raptor Maps Inc.)  
**Inspection & Review Cutoff Date:** December 2, 2026  

---

## 1. Executive Summary

This report synthesizes a systematic, full-text-verified literature review of `InfraredSolarModules` research from its 2020 release through December 2, 2026, grounded directly in Phase 1's empirical dataset audit (`20,000` `24 × 40` 8-bit grayscale JPEGs, `12` classes, `22` exact duplicate pairs including `6` cross-class label conflicts, `69` near-duplicates at `RMSE ≤ 2.0`, `57.14:1` multiclass imbalance, contiguous ID blocks, and zero radiometric/site/flight metadata).

From **265** unique solar/PV candidates retrieved across OpenAlex, Crossref, arXiv, Semantic Scholar, and web searches, **39** full-text PDFs were downloaded and audited line-by-line: **9** Group A studies (including `Millendorf et al., 2020` + 8 empirical exact-benchmark studies), **20** Group B modified/subset/pre-split-augmented studies, **5** Group C related-dataset studies, and **5** Group D reviews/surveys; **10** prominent paywalled/blocked papers are strictly logged as Group E (`FULL TEXT UNAVAILABLE`).

**Core Conclusions:**
- **Original Paper Baseline:** `Millendorf et al. (2020)` presented no baseline classifiers or accuracy metrics, leaving benchmarking as Milestone 1.
- **Verified Leak-Free Performance:** Under Group A 12-class protocols preserving raw held-out test sets, `Qader & Albalooshi (2025)` report `92.1 ± 0.2%` accuracy (`91.5 ± 0.3%` F1, average type unspecified), `Azimidokht et al. (2026)` report `83.88 ± 0.73%` accuracy (`72.60 ± 1.96%` Macro-F1 across 10 runs), `Ayunts et al. (2025)` report `82.75%` accuracy (`SlantNet`), and `Rahman et al. (2026)` report `80.99 ± 0.31%` accuracy (`67.77 ± 0.67%` Macro-F1 across 5 seeds). Higher numbers (`95.72%–99.39%`) occur only in Group B papers with pre-split augmentation/synthesis, doubled datasets, or narrow subsets.
- **Unresolved Gaps:** `0/28` verified Group A/B ML studies evaluated handcrafted classical texture/gradient classifiers (`GLCM`, `LBP`, `HOG`, spatial-zone thermal moments), `0/28` detected or resolved the `6` cross-class exact duplicate conflicts, `0/28` released duplicate-aware split files, and `0/39` ran pure unsupervised one-class anomaly detection on `No-Anomaly` alone.

---

## 2. Research Search Strategy & 3. Inclusion / Exclusion Criteria & 4. Screening Results

- **Queries & Sources:** Detailed in `reports/Literature_Search_Log.csv` and `reports/PRISMA_Style_Search_Summary.md`. Queried OpenAlex (metadata + full-text index), Crossref, arXiv, Semantic Scholar, and targeted web search on December 2, 2026 for publications `2020–2026`.
- **Inclusion Criteria:** Verified full-text PDF accessible legally; investigates `InfraredSolarModules` (Group A/B) or directly informs PV infrared fault classification/methodology (Group C/D).
- **Exclusion Criteria:** Off-topic physics/materials/astrophysics (`n=126` filtered before retrieval, `n=36` post-download score `<2`), or inaccessible paywalled/anti-bot-blocked full text (`Group E`, `n=10`, strictly marked `FULL TEXT UNAVAILABLE`).
- **Screening Breakdown (`reports/Paper_Screening_Report.csv`):** `265` unique solar/PV candidates -> `139` priority OA targets -> `75` PDFs parsed -> **`39` included** (`9` Group A, `20` Group B, `5` Group C, `5` Group D) + **`10` Group E excluded (`FULL TEXT UNAVAILABLE`)**.

---

## 5. Original Benchmark Paper Analysis (`Millendorf et al., 2020`)

See `reports/Original_Benchmark_Paper_Analysis.md` for full page/table citations:
- Published at ICLR 2020 AI for Earth Sciences workshop (`ai4earth22.pdf`, 5 pages).
- Collected via **piloted (manned) aircraft and UAVs** carrying MWIR/LWIR (`3–13.5 μm`) and RGB cameras at `3.0–15.0 cm/pixel` GSD (Sec. 3.1, p. 2).
- Human experts labeled `24 × 40` module crops while **cross-referencing paired RGB imagery** (omitted from the public release).
- Reported **no baseline classifier results** (benchmarking listed as Milestone 1, Sec. 4, p. 4).
- **Discrepancy Confirmed:** Table 1 (p. 2) and `README.md` counts sum to **`20,006`** (`Cracking 941`, `Hot-Spot 251`, `Hot-Spot-Multi 247`, `Soiling 205`, `Offline-Module 828`), whereas the packaged ZIP (`2020-02-14_InfraredSolarModules.zip`) contains **`20,000`** images (`940`, `249`, `246`, `204`, `827`). Uncompressed paper claim of `81.9 MB` (p. 4) also differs from extracted `12.63 MB`. Root cause cannot be verified from released artifacts (`Unable to Verify`).

---

## 6–8. Included Studies Summary (Groups A, B, C)

- **Group A (Exact 20,000 / 12-Class, 8 empirical ML + 1 benchmark definition):** `Millendorf2020`, `Duranay2023`, `SuarezGomez2024`, `Nichida2024` (Scen. 1), `Ayunts2025`, `Qader2025`, `Azimidokht2026`, `Rahman2026`, `Herve2026` (reporting gaps).
- **Group B (Modified / Subset / Binary / Cleaned / Pre-Split-Augmented, 20 studies):** `Acikgoz2022` (`10,495` binary hotspot), `Bharathi2022` (45k GAN pre-split), `Dhamale2023` (`3,640` 4-class), `Lee2023` (K-means `K=8`), `Pamungkas2023` (88k–120k GT/GAN pre-split + raw), `Bharathi2023` (11-class + DCGAN pre-split), `Zhang2023` (`1,394` 6-class), `Ayunts2024` (5× augmented val/test), `Eristi2024` (`995` binary hotspot + Jet), `Aksoy2025` (20k binary + 10k 11-class), `Dekhandji2025` (undersampled/oversampled), `Kim2025` (`10,682` binary IR + EL), `Silveira2025` (WGAN/DDPM on full 10k/20k), `Abdulkhaleq2026` (40k doubled table), `Agbonifo2026` (20k binary), `Ayunts2026` (`19,173` hierarchical 8-class), `Disken2026` (20k native binary DiffConv), `Khaleeq2026` (deduped/QA subset, binary matrices), `Wang2026` (20k binary + in-house 2k), `Yu2026` (12-class Mixup pre-split).
- **Group C (Related PV Datasets, 5 studies):** `Corley2025` (Zeitview 6,155 farms; brief 84.0% RF mention on ISM), `Tella2023` (SAKAKA + ELPV SegFormer/YOLOS-PV), `Qureshi2024` & `Qureshi2025` (radiometric UAV IRT), `Karim2023` (40 visible images).

---

## 9–14. Methodology, Preprocessing, Features, & Models Synthesis

Full per-paper matrices are saved in `paper_analysis/Paper_*_Comparison.csv` and 29 individual `.md` files in `paper_analysis/`:
- **Preprocessing (`Paper_Preprocessing_Comparison.csv`):** Only `5` studies preserve native `24 × 40` (`40 × 24`) grayscale (`Pamungkas 2023`, `Zhang 2023` 3-ch, `Dekhandji 2025`, `Silveira 2025`, `Disken 2026`); most upsample to `224 × 224` / `227 × 227` RGB without aspect-ratio preservation or resolution ablation. `Eristi (2024)` and `Abdulkhaleq (2026)` apply Jet colormaps; `Ayunts (2025)` applies BIE contrast stretching + TIA decolorization.
- **Feature Extraction & Dimensionality Reduction (`Paper_Feature_Extraction_Comparison.csv`):** `26/28` rely exclusively on CNN/ViT learned features. `Duranay (2023)` uses EfficientNet-B0 FC features (`17,000`) + supervised `NCA` + `Quadratic SVM`; `Abdulkhaleq (2026)` cites `AE+SVM`/`AE+KNN` baselines; `Ayunts (2026)` computes `HOG`/`LBP` strictly for inter-class similarity auditing. **Zero studies** evaluate handcrafted `GLCM`, `LBP`, `HOG`, `Gabor`, or spatial-zone thermal features with classical `SVM`/`RF`/`XGBoost`/`KNN` + `PCA`/`LDA`.
- **Deep Learning Architectures (`Paper_Model_Architecture_Comparison.csv`):** Span compact custom/transform CNNs (`LIRNet` `0.9M`, `DiffConv` `1.4M`, `SlantNet` `3.36M`, `SolarAttnNet` `12.3M`, `Coupled UDenseNet` `13.9M`), ImageNet CNNs (`AlexNet`, `ResNet-18/50`, `MobileNetV2/V3`, `EfficientNet-B0/V2`), Transformers (`ViT-Tiny/Small/B-16`, `Swin-Tiny/V2-T`), and dual-branch JEPA fusion (`JEFFNet` `108.6M`).

---

## 15–18. Benchmark Results & Comparability

Full tables are saved in `benchmark_results/*.csv` and `benchmark_results/Benchmark_Comparability_Report.md`:
- **Binary Classification (20,000 images, clean/train-only aug):** `Ayunts et al. (2025, SlantNet)` **`95.10%`** Acc; `Dişken (2026, DiffConv + TOC-Softmax)` **`94.98%`** Acc / **`0.946`** F1 (`93.68%` raw, `92.27 ± 0.98%` 10-fold CV); `Azimidokht et al. (2026, JEFFNet)` **`94.78 ± 0.56%`** Acc / **`94.69 ± 0.59%`** F1 (10 runs); `Aksoy (2025, Swin-Tiny/ViT-Tiny)` **`94%`** Acc / **`0.94`** Macro-F1 (no aug).
- **Original 12-Class Classification (20,000 images, post-split/raw test):** `Qader & Albalooshi (2025, SolarAttnNet)` **`92.1 ± 0.2%`** Acc / **`91.5 ± 0.3%`** F1 (3 runs); `Azimidokht et al. (2026, JEFFNet)` **`83.88 ± 0.73%`** Acc / **`72.60 ± 1.96%`** Macro-F1 (10 runs); `Ayunts et al. (2025, SlantNet)` **`82.75%`** Acc (`69.52%` P / `66.83%` R); `Rahman et al. (2026, MobileNetV3 + Conv Aug)` **`80.99 ± 0.31%`** Acc / **`67.77 ± 0.67%`** Macro-F1 (5 seeds); `Pamungkas et al. (2023, Raw UDenseNet)` **`80.4%`** Acc / `65%` F1; `Suárez-Gómez (2024, TinyML 1b)` **`69.0%`** (`int8`: `68.8%`). *(Note: `Duranay (2023)` reports `93.93%` Acc / `89.82%` Avg F1 using 10-fold CV + NCA after 80:20 CNN training, which introduces cross-fold leakage risk.)*
- **Efficiency (`Computational_Efficiency_Comparison.csv`):** `SlantNet` (`3.36M`, `3.55 MMac`, `55,431 img/s`), `LIRNet` (`0.9M`, `0.01G MACs`, `1.3 ms`), `DiffConv` (`1.4M`, native `40×24`), `TinyML Model 1b int8` (`331.3K` Flash, `36.1K` RAM, `190 ms` on Arduino).

---

## 19–23. Methodological Quality, Leakage, Duplicates, Imbalance & Resolution

Detailed audits are in `reports/Data_Leakage_Literature_Audit.md`, `Duplicate_Handling_Literature_Review.md`, `Label_Conflict_Literature_Review.md`, `Class_Imbalance_Literature_Review.md`, `Low_Resolution_Recognition_Review.md`, `Methodological_Quality_Assessment.csv`, and `Reproducibility_Assessment.csv`:
- **Leakage:** `6/28` studies augmented/synthesized before splitting (+`15–43 pp` inflation), `1/28` multiplied val/test sets (`Ayunts 2024`), `1/28` doubled dataset counts (`Abdulkhaleq 2026`), and `1/28` leaked across 80:20 CNN + 10-fold CV + NCA (`Duranay 2023`).
- **Duplicates & Conflicts:** Only `1/28` (`Khaleeq 2026`) removed train-test duplicates (without counts/hashing); `0/28` addressed the `6` cross-class byte-identical label conflicts or `4` sub-1.1-RMSE Normal/Anomaly conflicts.
- **Reproducibility:** Only `1/28` (`Azimidokht 2026`) links a public code repository (`Azimi2kht/JEFFNet`), and `0/28` publish split index files.

---

## 24–28. Research Gaps, Candidate Methodologies, Decision Matrix & Feasibility

- **Strongest Verified Gaps (`research_gaps/Research_Gap_Analysis.md`):** Gap A (Leakage-Controlled Benchmark Evaluation), Gap C (Low-Resolution `24 × 40` Domain-Specific Handcrafted Feature Extraction), Gap D (Controlled Classical vs. Deep Pattern Recognition), Gap F (Native `24 × 40` vs. Upsampled `224 × 224` Ablation), Gap I (Isolated Model-Independent Preprocessing Ablations), Gap B (Fold-Fitted Percentile/Contrast Normalization), and Gap E (Post-Split Cost-Sensitive Minority Handling). Gaps H (`Ayunts 2026`) and J (`Ayunts 2025/2026`, `Lee 2023`, `Dişken 2026`) are downgraded as partially addressed.
- **5 Candidate Methodologies (`proposed_methodologies/Candidate_Research_Methodologies.md` & `Methodology_Decision_Matrix.csv`):**
  1. **M1 (Classical PR Focus — `71.5/80`, `4.47/5`):** Leakage-controlled classical PR (`Stats + Spatial-Zone + GLCM + LBP + HOG` + `PCA/LDA` + `SVM/RF/XGBoost/KNN` + P0–P4 preprocessing ablations).
  2. **M2 (Classical vs. DL Comparative — `71.0/80`, `4.44/5`):** Unified 3-track comparison (Classical PR vs. Native `24×40` Compact CNN vs. Upsampled `224×224` Pretrained Backbones) on identical duplicate-aware splits.
  3. **M3 (Hybrid Handcrafted + Native CNN Fusion — `64.5/80`, `4.03/5`).**
  4. **M4 (2-Stage Hierarchical 12-Class Screening & Diagnosis — `66.0/80`, `4.13/5`).**
  5. **M5 (Unsupervised One-Class Screening + Label-Conflict Audit — `67.5/80`, `4.22/5`).**
- **Recommended Shortlist (`Recommended_Research_Directions.md`):** **Methodology 2** (if GPU access is available and a unified Classical-vs-DL comparison is desired) or **Methodology 1** (if prioritizing pure Classical Pattern Recognition, maximum interpretability, and zero-GPU deadline certainty before December 31, 2026), optionally incorporating M5's conflict-sensitivity track.

---

## 29–32. Complete File Inventory, Limitations & Mandatory Final Answers

All deliverables are stored in `research/literature_review/` (`papers/`, `references/`, `paper_analysis/`, `benchmark_results/`, `research_gaps/`, `proposed_methodologies/`, `figures/`, `reports/`). See conversation response for full answers to the 15 Mandatory Final Questions and the complete bibliography (`references/references.bib`).
