# Systematic Literature Review — InfraredSolarModules (2020–2026)

## 1. Scope and Corpus Overview
This systematic review evaluates scientific literature using or directly informing the **Raptor Maps `InfraredSolarModules`** benchmark dataset (`20,000` grayscale IR images, `24 × 40` px, `12` classes) from its publication in **February/April 2020** through **December 2, 2026**. From **265** unique solar/PV candidates retrieved across OpenAlex, Crossref, arXiv, Semantic Scholar, and web searches, **39** full-text PDFs were downloaded and verified:
- **Group A (Exact 20k / 12-Class Benchmark):** **9** papers (`Millendorf et al. 2020` + `8` empirical ML studies: `Duranay 2023`, `Suárez-Gómez 2024`, `Nichida 2024`, `Ayunts 2025`, `Qader 2025`, `Azimidokht 2026`, `Rahman 2026`, `Herve 2026`).
- **Group B (Modified / Subset / Binary / Resampled / Pre-Split-Augmented):** **20** papers (`Açıkgöz 2022`, `Bharathi 2022`, `Dhamale 2023`, `Lee 2023`, `Pamungkas 2023`, `Bharathi 2023`, `Zhang 2023`, `Ayunts 2024`, `Eristi 2024`, `Aksoy 2025`, `Dekhandji 2025`, `Kim 2025`, `da Silveira Junior 2025`, `Abdulkhaleq 2026`, `Agbonifo 2026`, `Ayunts 2026`, `Dişken 2026`, `Khaleeq 2026`, `Wang 2026`, `Yu & Ge 2026`).
- **Group C (Related PV Datasets):** **5** papers (`Tella 2023`, `Karim 2023`, `Qureshi 2024`, `Qureshi 2025`, `Corley 2025`).
- **Group D (Reviews / Surveys):** **5** papers (`Buerhop-Lutz 2022`, `Spajić 2024`, `Barraz 2025`, `Matusz-Kalász 2025`, `Zhao 2026`).
- **Group E (`FULL TEXT UNAVAILABLE`):** **10** prominent paywalled/blocked papers (`Fonseca Alves 2021`, `Le 2021`, `Korkmaz & Açıkgöz 2022`, `Sinap 2024`, `Gopalakrishnan 2024`, `Aggio 2025`, `Candia 2025`, `Kani 2025`, `Guermoui 2026`, `Mondal 2026`).

## 2. Synthesis of Methodology Across the 28 Empirical Group A/B Studies

1. **Preprocessing Trends:**
   - Only **5** studies keep native `24 × 40` (or `40 × 24`) grayscale resolution (`Pamungkas 2023`, `Zhang 2023` [3-ch], `Dekhandji 2025`, `da Silveira Junior 2025`, `Dişken 2026`; plus `Rahman 2026` for its AC-GAN). Most studies upsample by `5.6×–9.3×` per axis to `224 × 224` or `227 × 227` RGB for ImageNet backbones, yet **none** ablated `24 × 40` native vs. `224 × 224` upsampled performance under identical model capacity and interpolation controls.
   - `Eristi (2024)` showed Jet false-color mapping improved `ResNet-18`/`MobileNetV2` on a 995-image hotspot subset from `93.96%` to `96.64%`. `Ayunts et al. (2025)` introduced BIE-guided contrast stretching and INFERNO-to-TIA decolorization (`80.30% -> 84.30%` validation accuracy on `SlantNet`).
   - Almost no study isolates individual model-independent preprocessing steps (e.g., percentile normalization, CLAHE, denoising) via controlled ablation.
2. **Feature Extraction & Classical Pattern Recognition:**
   - Overwhelmingly dominated by end-to-end CNNs and Vision Transformers (`26/28` ML studies).
   - **Handcrafted Texture/Gradient Classifiers:** `0/28` verified Group A/B studies trained classical classifiers (`SVM`, `RF`, `KNN`, `XGBoost`) on handcrafted `GLCM`, `LBP`, `HOG`, `Gabor`, or statistical intensity features (`Ayunts et al. 2026` used HOG/LBP strictly to quantify inter-class similarity; `Corley et al. 2025` mentioned an `84.0%` RF baseline without specifying features or splits; `Duranay 2023` fed deep EfficientNet-B0 features into Quadratic SVM).
   - **Transform-Inspired Compact Networks:** `Ayunts et al. (2025)` (`SlantNet` 2D Slant Transform filters) and `Dişken (2026)` (`DiffConv` 4-direction differential filters) demonstrate strong native/low-resolution accuracy with `1.4M–3.36M` parameters.
3. **Imbalance & Split Integrity:**
   - Under leak-free 12-class protocols (`Azimidokht 2026`, `Rahman 2026`, `Ayunts 2025`), test accuracy spans **`80.99%–83.88%`** and Macro-F1 spans **`67.77%–72.60%`**, whereas `Qader & Albalooshi (2025)` reaches `92.1%` Acc / `91.5%` F1 (average type unspecified) with channel+spatial attention (`SolarAttnNet`).
   - By contrast, papers that oversampled/augmented **before splitting** (`Bharathi 2022`, `Pamungkas 2023` GT/GAN, `Bharathi 2023`, `da Silveira Junior 2025`, `Yu & Ge 2026`) or doubled counts (`Abdulkhaleq 2026`) report `85.18%–99.39%` due to synthetic/transformed leakage across partitions.
   - Across all 28 ML studies, **only 1** (`Khaleeq & Sarfraz 2026`) reported duplicate removal between train and test, **0** reported or resolved the **6 cross-class byte-identical label conflicts**, and **0** released duplicate-aware benchmark split files.
