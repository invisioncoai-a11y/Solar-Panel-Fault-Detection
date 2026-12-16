# Data Leakage Literature Audit — InfraredSolarModules

## 1. Overview Across 28 Empirical Group A & B Studies
Data leakage is the single largest threat to benchmark validity in `InfraredSolarModules` literature. Across the 28 full-text empirical studies audited:

| Leakage Mechanism | Observed Prevalence | Verified Examples & Evidence |
|---|---|---|
| **Pre-split synthetic / geometric augmentation** | **6 / 28** confirmed (`21.4%`), plus **4** unclear/contradictory | `Bharathi & Venkatesan (2022)` (45k GAN before 80/20 + 5-fold CV, p. 3–5); `Pamungkas et al. (2023)` (GT/GAN to 88k–120k before split, Table 3 pp. 6–7); `Bharathi & Venkatesan (2023)` (45k DCGAN before split, p. 5); `da Silveira Junior et al. (2025)` (WGAN/DDPM/GT trained on entire 10k/20k dataset, pp. 9–10, 21); `Yu & Ge (2026)` (Mixup before 8:1:1 split, p. 6); `Nichida et al. (2024)` (Scen. 2–4 augmented before CV, p. 9) |
| **Test-set augmentation** | **1 / 28** confirmed | `Ayunts (2024)` (Table 2 p. 7 explicitly expands validation and test sets 4×–6× alongside training set) |
| **Pre-split resampling before CV** | **2 / 28** confirmed | `Lee et al. (2023)` (Phase 1 K-means + under/oversampling before 8:2 split, pp. 4–7); `Dekhandji et al. (2025)` (order of random oversampling vs split unreported) |
| **Feature-selector / CNN cross-fold leakage** | **1 / 28** confirmed | `Duranay (2023)` (EfficientNet-B0 fine-tuned on 80:20 split, then 17k features extracted & filtered with supervised NCA before 10-fold CV SVM, pp. 4–9) |
| **Exact duplicates left across splits** | **27 / 28** unaddressed | Only `Khaleeq & Sarfraz (2026)` (Sec. 2.1.4, p. 7) removed duplicates between train and test |
| **Near-duplicates / sequential flight correlation** | **28 / 28** unaddressed | `0 / 28` clustered near-duplicates or controlled for contiguous ID / flight autocorrelation (`Ayunts et al. 2026` explicitly noted site/flight metadata is absent, p. 8) |
| **Unexplained dataset doubling** | **1 / 28** confirmed | `Abdulkhaleq et al. (2026)` (Table 1 p. 7 lists 40,000 exact 2× counts as test/support) |

## 2. Quantified Inflation From Pre-Split Leakage
Direct within-paper ablations prove how strongly pre-split leakage inflates reported accuracy:
- `Pamungkas et al. (2023)`: Raw 12-class `80.4%` (`F1 65%`) vs. pre-split GT `95.72%` (`+15.32 pp`); raw 11-class `67.9%` vs. pre-split GT `96.65%` (`+28.75 pp`).
- `da Silveira Junior et al. (2025)`: Balanced raw 11-class `47.01%` vs. pre-split DDPM `89.83%` (`+42.82 pp`).
- `Dişken (2026)` (Sec. 2, pp. 3–4) explicitly critiqued `da Silveira Junior et al. (2025)` for this exact leakage mechanism, while `Ayunts et al. (2025, 2026)` and `Rahman et al. (2026)` explicitly isolated augmentation and balancing strictly inside training folds.
