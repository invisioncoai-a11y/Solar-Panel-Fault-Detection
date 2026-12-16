# Preprocessing Ablation Plan (`E3`)

**Phase:** Phase 3 Specification (Executed in Phase 7 & Phase 8)

---

## 1. Objective
Test Hypothesis `H3`: determine whether contrast enhancement (`CLAHE`), bilateral denoising, per-image normalization, or background subtraction improves `24x40` PV fault classification or degrades radiometric cues separating cold disconnected modules (`Offline-Module`) and weak hot spots (`Hot-Spot`, `Cell`).

---

## 2. Controlled Pipeline Arms (`P0`–`P4`)

| Arm | Pipeline Sequence | Key Hypothesis Tested |
| :--- | :--- | :--- |
| **`P0`** | `raw_float (/255.0)` | Baseline unstandardized intensity. |
| **`P1`** | `raw_float -> train_global_zscore` | Preserves inter-image radiance (`Offline-Module` dark, `Hot-Spot` bright) while normalizing scale. |
| **`P2`** | `raw_float -> bilateral(d=3) -> per_image_zscore` | Tests relative intra-module thermal contrast invariance across varying UAV ambient temperatures. |
| **`P3`** | `clahe(clip=2.0, grid=4x4) -> raw_float -> train_global_zscore` | Tests local contrast enhancement for low-contrast `Cracking`, `Soiling`, and `Shadowing`. |
| **`P4`** | `raw_float -> dual_channel([global_zscore, tophat_bg_sub])` | Tests explicit background subtraction alongside global thermal map for localized hot anomalies. |

*Note: For single-channel `PVNativeCNN`, `P4` swaps input `in_channels` from `1` to `2` transparently as a controlled variant (`E3-DL-P4`).*

---

## 3. Fixed Downstream Evaluators

To avoid single-model bias, every preprocessing arm `P0–P4` is evaluated by **both** paradigms on `clean_19972`:
1. **Classical Evaluators (using `F_all_core`):** `LogisticRegression`, `SVC(rbf)`, `RandomForestClassifier`.
2. **Native Deep Evaluator:** `PVNativeCNN` (`1x40x24`, fixed `AdamW`, fixed seed schedule).

---

## 4. Analysis Metrics
- Aggregate `Task B` **Macro-F1**, **Balanced Accuracy**, and **Weighted-F1**.
- **Per-Class F1 Sensitivity Table:** Specifically inspect delta F1 on `Offline-Module`, `Hot-Spot`, `Cracking`, `Soiling`, `Vegetation`, and `No-Anomaly` (to detect contrast-induced false positives).
