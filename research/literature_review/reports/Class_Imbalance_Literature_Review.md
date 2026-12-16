# Class Imbalance Literature Review — InfraredSolarModules

## 1. Benchmark Imbalance Profile (Verified in Phase 1)
- Binary (`Normal` vs. `Anomaly`): `10,000` vs. `10,000` (`1.00:1`).
- 12-Class Overall: `No-Anomaly` (`10,000`, `50.0%`) vs. `Diode-Multi` (`175`, `0.875%`) — **`57.14:1`** imbalance ratio.
- 11-Class Anomaly-Only: `Cell` (`1,877`) vs. `Diode-Multi` (`175`) — **`10.73:1`** ratio (`Soiling = 204`, `Hot-Spot-Multi = 246`, `Hot-Spot = 249`).

## 2. Comparative Synthesis of Imbalance Treatments Evaluated on ISM

| Strategy | Studies Evaluating It | Test Set Preserved Raw? | Observed Effect & Minority Class Impact |
|---|---|---|---|
| **No Imbalance Treatment (Baseline)** | `Suárez-Gómez (2024)`, `Nichida (2024 Scen. 1)`, `Pamungkas (2023 Raw)`, `Aksoy (2025)` | Yes | Majority bias & weak minority recall: `Nichida (2024)` avg recall `50.80%`; `Aksoy (2025)` 11-class Macro-F1 `0.70` (`Soiling` F1 `0.27`). |
| **Class-Weighted Cross-Entropy** | `Qader & Albalooshi (2025)`, `Azimidokht et al. (2026)`, `Rahman et al. (2026)`, `Ayunts et al. (2026)` | Yes | `Rahman (2026)` showed weighted CE alone performed poorly on MobileNetV3 (`61.73%` Acc, `0.4927` Macro-F1, ECE `0.1378`); `Azimidokht (2026)` paired it with train-only aug + JEPA (`83.88%` Acc, `72.60%` Macro-F1). |
| **Class-Balanced Focal Loss** | `Yu & Ge (2026)` | No (pre-split Mixup) | Ablation improved EfficientNetV2 from `81.26%` to `83.65%` (+`2.39 pp`), though `Cell-Multi` recall remained `0.38` (Fig. 5). |
| **Train-Only Geometric / Thermal Augmentation** | `Ayunts et al. (2025)`, `Rahman et al. (2026)`, `Ayunts et al. (2026)` (MixUp) | Yes | `Rahman (2026)` proved train-only conv aug (`80.99%` Acc, `0.6777` Macro-F1) **outperformed** both Oversampling (`77.29% / 0.6263`) and AC-GAN (`78.35% / 0.6168`) on 5-seed held-out real test! |
| **Train-Only AC-GAN Balancing** | `Rahman et al. (2026)` | Yes (`4,000` real test) | Best calibration (`ECE = 0.0150` vs `0.1378` weighted CE), though slightly lower Macro-F1 (`0.6168`) than conv aug (`0.6777`); `Soiling` F1 `0.27` vs `0.33`. |
| **Random Oversampling / Undersampling** | `Dekhandji (2025)`, `Rahman (2026)`, `da Silveira Junior (2025)` | Mixed | `da Silveira Junior (2025)` showed severe undersampling to `175/class` collapses 11-class CNN accuracy to `47.01%`; `Dekhandji (2025)` dropped SMOTE on flattened images due to instability. |
| **Pre-Split GAN / DDPM / GT Synthesis** | `Bharathi (2022, 2023)`, `Pamungkas (2023)`, `da Silveira Junior (2025)`, `Yu & Ge (2026)` | **No** (leakage) | Artificially boosts reported accuracy (`85.18%–99.39%`) by exposing CV/test splits to synthetic/augmented distributions. |
| **Hierarchical (2-Stage) Classification** | `Ayunts et al. (2026)` (8-class), `da Silveira Junior (2025)` (2+11) | Yes (`Ayunts 2026`) | Decouples `No-Anomaly` dominance (`50%`) from fine-grained fault discrimination; `Ayunts (2026)` reached `89.48%` Acc / `80.50%` Macro-F1 on refactored 8 classes. |
| **One-Class Margin Loss (Binary)** | `Dişken (2026)` (`TOC-Softmax`) | Yes | Compacts `No-Anomaly` representation while pushing heterogeneous anomalies outside margin (`94.98%` binary Acc). |

## 3. Unexplored Imbalance Directions on Exact 12-Class ISM
Controlled post-split comparisons of **Logit Adjustment**, **Balanced Softmax**, **cost-sensitive classical ensembles (Balanced RF / class-weighted SVM)**, and **2-stage hierarchical classification on the full 12 original classes** (with Macro-F1 and per-class minority F1 on `Diode-Multi`, `Soiling`, `Hot-Spot`, `Hot-Spot-Multi`) remain unverified in the literature.
