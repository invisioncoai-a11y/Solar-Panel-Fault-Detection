# Data Leakage Risk Assessment — InfraredSolarModules

## 1. Executive Risk Summary

Although `InfraredSolarModules` contains 20,000 labeled module crops, **group metadata is completely absent** (`solar_farm_id`, `flight_id`, `module_id`, GPS coordinates, and timestamps are not provided), while programmatic inspection revealed **strong structural and visual leakage vectors**. Standard naive random `train/val/test` splitting will yield overly optimistic generalization estimates due to exact duplicates, near-duplicates, and intra-flight / intra-farm autocorrelation.

---

## 2. Quantified Leakage Vectors Found During Inspection

### 2.1 Exact Byte-Identical Duplicates Across Splits (Confirmed)
- **Total exact duplicate groups:** **22 groups** (**44 images**, i.e., 22 excess copies).
- Every group is **byte-for-byte identical** (`file_sha256` identical AND decoded `pixel_sha256` identical).
- **16 within-class duplicate groups** (32 images):
  - `Shadowing`: 11 groups (22 images)
  - `Offline-Module`: 2 groups (4 images)
  - `Diode`: 2 groups (4 images)
  - `Vegetation`: 1 group (2 images)
- **6 cross-class duplicate groups** (12 images) with **contradictory labels**:
  1. `161.jpg` (`Offline-Module`) == `4518.jpg` (`Cell-Multi`)
  2. `450.jpg` (`Offline-Module`) == `7484.jpg` (`Cracking`)
  3. `483.jpg` (`Offline-Module`) == `6888.jpg` (`Hot-Spot`)
  4. `543.jpg` (`Offline-Module`) == `5171.jpg` (`Cell`)
  5. `1124.jpg` (`Diode`) == `7387.jpg` (`Cracking`)
  6. `3915.jpg` (`Cell-Multi`) == `7027.jpg` (`Cracking`)
- **Leakage Impact:** Under random splitting, duplicates can land in both train and test sets (memorization leakage), and cross-class duplicates create unsolvable label conflicts (`100%` guaranteed error on one copy if the other is memorized).

### 2.2 Candidate Near-Duplicates Across Splits (Confirmed)
- **Pixel RMSE ≤ 5.0 (excluding exact duplicates):** **7,364 pairs** forming **552 connected components** across **3,413 images** (`17.07%` of the dataset).
  - **RMSE ≤ 3.0:** 505 pairs (7 cross-class).
  - **RMSE ≤ 2.0:** 69 pairs (4 cross-class).
  - **RMSE ≤ 1.0:** 4 pairs (3 cross-class, max pixel diff ≤ 2: `5687`/`15571`, `1448`/`16999`, `1594`/`13046`; plus `4616`/`10147` at RMSE = `1.0973`).
- **High-Confidence Cross-Class Near-Duplicate Conflicts:** Four Normal-vs-Anomaly pairs (`Cell`, `Diode` ×2, `Cell-Multi` vs `No-Anomaly`) are visually and numerically near-identical (RMSE `0.459`–`1.097`), likely representing JPEG re-encodings or minor shifts of the same module with conflicting labels.
- **Note on Low-Contrast Smooth Modules:** At `24 × 40` resolution, some smooth low-contrast `No-Anomaly` images exhibit small pairwise RMSE (`~1.5`–`5.0`) simply because both are relatively uniform gray rectangles (verified via `dHash` Hamming distances of 11–20 on some `No-Anomaly` pairs despite low RMSE). Therefore, near-duplicate grouping in future methodology should combine pixel RMSE with perceptual hash / structural similarity rather than using a loose RMSE threshold alone.

### 2.3 Contiguous Numeric Image IDs Encoding Ground Truth (Confirmed)
Every single class occupies **one single contiguous integer ID range** (`0` to `19999`), with zero interleaving:

| ID Range | Count | Class |
|---|---|---|
| `0 – 826` | 827 | `Offline-Module` |
| `827 – 1001` | 175 | `Diode-Multi` |
| `1002 – 2500` | 1,499 | `Diode` |
| `2501 – 3556` | 1,056 | `Shadowing` |
| `3557 – 4844` | 1,288 | `Cell-Multi` |
| `4845 – 6721` | 1,877 | `Cell` |
| `6722 – 6970` | 249 | `Hot-Spot` |
| `6971 – 7910` | 940 | `Cracking` |
| `7911 – 8156` | 246 | `Hot-Spot-Multi` |
| `8157 – 8360` | 204 | `Soiling` |
| `8361 – 9999` | 1,639 | `Vegetation` |
| `10000 – 19999` | 10,000 | `No-Anomaly` |

- **Leakage Impact:**
  - `image_id` / filename predicts the exact label with **100% accuracy** without looking at a single pixel. Any pipeline that feeds `image_id`, file path, or unshuffled file order as a feature, or uses unshuffled sequential splits, suffers catastrophic leakage.

### 2.4 Sequential Autocorrelation Within Class ID Blocks (Confirmed)
- **Adjacent ID pairs (`|id1 - id2| = 1`, same class):** Mean pixel RMSE = **36.973**, Median = **30.719**, 10th percentile = **10.210**, and **544 / 19,988 pairs (`2.72%`) have RMSE ≤ 5.0**.
- **Random same-class pairs (20,000 sampled):** Mean pixel RMSE = **44.248**, Median = **37.101**, 10th percentile = **18.819**, and **0 / 20,000 pairs (`0.00%`) have RMSE ≤ 5.0**.
- Additionally, **1,413** same-class near-duplicate pairs (`RMSE ≤ 5.0`) occur within `|id1 - id2| ≤ 10`.
- **Interpretation (Inferred from statistical evidence):** Sequential IDs within each class likely preserve extraction order along solar array rows, UAV flights, or solar farms. Consequently, adjacent modules from the same flight/site share ambient thermal background, sensor calibration, viewing angle, and lighting/irradiance conditions.

### 2.5 Missing Group Identifiers (Confirmed)
The following group-splitting identifiers are **completely absent** from `module_metadata.json`, filenames, and JPEG headers:
- Physical solar module ID (cannot verify whether repeated sightings from overlapping drone passes exist beyond exact/near pixel matches).
- UAV / manned flight ID (cannot isolate flight-level ambient/camera domain shifts).
- Solar farm / site ID (cannot perform leave-one-farm-out evaluation).
- Sensor / platform indicator (UAV vs. manned aircraft, MWIR vs. LWIR, GSD).

**Conclusion on Group-Aware Splitting:** Available metadata does **not** natively support site-level or flight-level group splitting. The only observable grouping signals available are (a) exact/near-duplicate connected components computed from pixel content, and (b) sequential ID proximity (which is only a weak proxy and cannot reliably separate sites).

### 2.6 Potential Class-Dependent Artifacts & Preprocessing Leakage Risks
- **Class-Dependent Mean Intensity / Background Brightness:** Classes differ substantially in global mean pixel intensity (e.g., `Shadowing` mean `148.75`, `No-Anomaly` mean `150.90`, vs. `Hot-Spot-Multi` mean `183.65`, `Diode-Multi` mean `177.30`, `Offline-Module` mean `173.20`). If images were contrast-stretched per flight or per anomaly export batch by the creators, global brightness/background intensity could act as a spurious dataset artifact rather than a physical fault signature.
- **Future Preprocessing Leakage Risk:** Computing global dataset mean/std, PCA/LDA projections, feature selection, SMOTE/oversampling, or threshold tuning **before** splitting into train/val/test will leak test distribution statistics into training. All statistical scalers, dimensionality reduction, and resampling (if used later) must be fit strictly inside training folds.
