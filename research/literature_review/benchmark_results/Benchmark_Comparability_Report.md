# Benchmark Comparability Report — InfraredSolarModules

## 1. Why a Single Global Ranking Is Methodologically Invalid

Across the 28 full-text empirical studies analyzed, reported test accuracies range from **66.81%** to **99.39%**, but most numbers are **not directly comparable** because studies differ on six structural axes:
1. **Task Granularity:** Binary (`Normal vs. Anomaly`, 20k balanced) vs. 12-class original vs. 11-class fault-only (`No-Anomaly` dropped) vs. 8-class merged (`Lee 2023`, `Ayunts 2026`) vs. 3/4/6-class subsets.
2. **Sample Retention:** `20,000` full dataset vs. `995` (`Eristi 2024`), `1,394` (`Zhang 2023`), `3,640` (`Dhamale 2023`), `10,495` (`Açıkgöz 2022`), `10,682` (`Kim 2025`), `19,173` (`Ayunts 2026`), or `40,000` doubled (`Abdulkhaleq 2026`).
3. **Augmentation & Balancing Timing (Critical Confounder):** Pre-split augmentation/GAN/DDPM synthesis (`Pamungkas 2023` GT/GAN, `da Silveira Junior 2025`, `Bharathi 2022/2023`, `Yu & Ge 2026`) and test-set augmentation (`Ayunts 2024`) leak near-identical synthetic distributions into evaluation splits, inflating accuracy by `+10 to +16` percentage points over raw/post-split runs (e.g., `Pamungkas 2023` raw 12-class `80.4%` vs. pre-split GT `95.72%`; `da Silveira Junior 2025` raw 11-class `47.01%` vs. pre-split DDPM `89.83%`).
4. **Metric Definitions:** Several papers report unweighted **Macro-F1** (`Azimidokht 2026` `72.60%`, `Rahman 2026` `67.77%`, `Aksoy 2025` `70%`), whereas others report weighted/micro F1 (`Yu & Ge 2026` where `Recall == Accuracy`), or omit F1 averaging type (`Qader 2025` `91.5%`, `Duranay 2023` `89.82%`).
5. **Split Variance:** Only `Azimidokht (2026)` (10 runs), `Rahman (2026)` (5 seeds), `Qader (2025)` (3 seeds), and `Dişken (2026)` (10-fold CV) report multi-run variance; most studies report a single unspecified random split without published split indices.
6. **Duplicate & Conflict Exposure:** `22` exact duplicate pairs (`6` cross-class conflicts) and `69` sub-2.0-RMSE pairs remain unhandled in `27/28` ML studies.

## 2. Comparability Tiers

- **Tier 1 — High-Rigor Indicative 12-Class Studies (20,000 images, post-split aug only, multi-seed/clean protocol):**
  - `Qader & Albalooshi (2025)` (`SolarAttnNet`: `92.1 ± 0.2%` Acc, `91.5 ± 0.3%` F1, 3 runs)
  - `Azimidokht et al. (2026)` (`JEFFNet`: `83.88 ± 0.73%` Acc, `72.60 ± 1.96%` Macro F1, 10 runs)
  - `Ayunts et al. (2025)` (`SlantNet`: `82.75%` Acc, Macro P `69.52%`, R `66.83%`, 1 run)
  - `Rahman et al. (2026)` (`MobileNetV3-Large + Conv Aug`: `80.99 ± 0.31%` Acc, `67.77 ± 0.67%` Macro F1, 5 seeds)
  - `Pamungkas et al. (2023) Raw Baseline` (`Coupled UDenseNet`: `80.4%` Acc, `65%` F1)
  - `Suárez-Gómez & Bareño Quintero (2024)` (`TinyML 1b`: `69.0%` float32 / `68.8%` int8 Acc)
- **Tier 2 — High-Rigor Indicative Binary 20,000-Image Studies:**
  - `Ayunts et al. (2025)` (`SlantNet`: `95.10%` Acc)
  - `Dişken (2026)` (`DiffConv + TOC-Softmax`: `94.98%` Acc / `0.946` F1 aug; `93.68%` raw; `92.27 ± 0.98%` 10-fold CV)
  - `Azimidokht et al. (2026)` (`JEFFNet`: `94.78 ± 0.56%` Acc / `94.69 ± 0.59%` F1, 10 runs)
  - `Aksoy (2025)` (`Swin-Tiny` & `ViT-Tiny`: `94%` Acc / `0.94` Macro F1, no aug)
- **Tier 3 — Non-Comparable (Caveats / Leakage / Modified Subsets):** All pre-split augmented, 40k-doubled, subsetted, or merged-taxonomy runs (`Abdulkhaleq 2026`, `Pamungkas 2023 GT/GAN`, `da Silveira Junior 2025`, `Yu & Ge 2026`, `Bharathi 2022/2023`, `Duranay 2023` [80:20 CNN + 10-fold CV + NCA], etc.). Note also that **none** of Tier 1 or Tier 2 controlled for the 22 exact duplicates / 6 cross-class conflicts found in Phase 1, meaning future leakage-controlled splits cannot be equated numerically with prior uncleaned splits without re-running baselines on the exact same clean partition.
