# Comprehensive Dataset Inspection Report — InfraredSolarModules

**Inspection Date:** 2026-12-02  
**Project Root:** `A:\first semester 2027\pattern recognition\project`  
**Original Archive:** `dataset/InfraredSolarModules/2020-02-14_InfraredSolarModules.zip` (preserved intact)  
**Extracted Directory:** `dataset/InfraredSolarModules/extracted/`  
**Mode:** Strictly read-only audit & validation (no image preprocessing, resizing, normalization, relabeling, deletion, balancing, splitting, or ML execution performed).

---

## 1. Executive Summary

`InfraredSolarModules` is a 20,000-image benchmark dataset of `24 × 40` pixel single-channel 8-bit grayscale infrared JPEG crops representing individual solar photovoltaic (PV) modules across 12 classes (11 fault/anomaly categories totaling 10,000 images, and 1 nominal `No-Anomaly` class totaling 10,000 images).

All 20,000 image files are readable, non-empty, uniform in dimensions (`24 × 40`), color mode (`L`), and data type (`uint8`), with a 1-to-1 correspondence between `module_metadata.json` and `images/*.jpg`. However, the inspection identified five critical caveats that directly govern downstream Pattern Recognition research:
1. **README vs. Actual Count Discrepancy:** `README.md` class counts sum to `20,006`, whereas the actual archive contains `20,000` images (5 classes differ by 1–2 samples).
2. **Non-Radiometric 8-bit Grayscale Imagery:** Pixel intensities `[0, 255]` cannot legitimately be converted to degrees Celsius (`°C`). No EXIF, sensor, calibration, or radiometric temperature matrices are present.
3. **Exact & Near-Duplicate Label Conflicts:** There are **22 exact byte-identical duplicate pairs** (44 images), including **6 cross-class duplicate pairs** with conflicting anomaly labels, plus **4 near-identical cross-class pairs** (`RMSE = 0.459–1.097`) where an anomaly image and a `No-Anomaly` image are virtually identical.
4. **Severe Multiclass Imbalance:** While binary Normal vs. Anomaly is 50/50 (`10,000` vs. `10,000`), the 12-class distribution has a `57.14:1` overall imbalance ratio (`No-Anomaly` = 10,000 vs. `Diode-Multi` = 175) and `10.73:1` anomaly-only imbalance (`Cell` = 1,877 vs. `Diode-Multi` = 175).
5. **Contiguous ID Blocks & Missing Group Metadata:** Numeric image IDs (`0`–`19999`) are grouped into 12 strictly contiguous per-class blocks with statistically significant adjacent-ID similarity and zero farm/flight/module group identifiers, creating high data leakage risk under naive splits if IDs or duplicates are mishandled.

---

## 2. Dataset Extraction and Structure

- **ZIP File Size:** `15,495,990` bytes (`14.78 MiB`)
- **ZIP SHA-256:** `b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e`
- **ZIP Integrity (`zipfile.testzip()`):** `None` (0 corrupted entries)
- **Total ZIP Entries:** `20,005` (`2` directories, `20,003` files)
- **Extracted Contents (`dataset/InfraredSolarModules/extracted/`):**
  - `InfraredSolarModules/images/` — `20,000` `.jpg` files (`0.jpg` through `19999.jpg`)
  - `InfraredSolarModules/module_metadata.json` — `1,559,447` bytes
  - `InfraredSolarModules/.DS_Store` — `8,196` bytes (macOS metadata artifact)
  - `__MACOSX/InfraredSolarModules/._.DS_Store` — `120` bytes (macOS archive artifact)
- **Total Extracted Size:** `12,633,778` bytes (`12.05 MiB`) across `20,003` files.

---

## 3. Ground Truth Annotation Validation

- **Format & Schema:** Single JSON object (`module_metadata.json`) mapping string key `"<id>"` to `{"image_filepath": "images/<id>.jpg", "anomaly_class": "<class_name>"}`.
- **Annotation Granularity:** Single-label, image-level classification per cropped module (`24 × 40`). No bounding boxes, segmentation masks, confidence scores, or numeric class IDs exist in the raw JSON.
- **Validation Counts (`20,000` records vs. `20,000` disk files):**
  - Images without labels: `0`
  - Labels without images: `0`
  - Duplicate annotation keys / filepaths: `0`
  - Missing required metadata fields: `0`
  - Invalid class names (outside the 12 documented names): `0`
  - `image_filepath` vs. key ID mismatches: `0`

---

## 4. Complete Class Distribution

Note: `module_metadata.json` contains string labels only; numeric `Class ID` (`0`–`11`) below is assigned deterministically for tabular indexing.

| Class ID | Original Class Name | Number of Images | Percentage | Normal or Anomaly | README Count | Delta |
|---:|---|---:|---:|---|---:|---:|
| 0 | `Cell` | 1,877 | 9.385% | Anomaly | 1,877 | 0 |
| 1 | `Cell-Multi` | 1,288 | 6.440% | Anomaly | 1,288 | 0 |
| 2 | `Cracking` | 940 | 4.700% | Anomaly | 941 | -1 |
| 3 | `Hot-Spot` | 249 | 1.245% | Anomaly | 251 | -2 |
| 4 | `Hot-Spot-Multi` | 246 | 1.230% | Anomaly | 247 | -1 |
| 5 | `Shadowing` | 1,056 | 5.280% | Anomaly | 1,056 | 0 |
| 6 | `Diode` | 1,499 | 7.495% | Anomaly | 1,499 | 0 |
| 7 | `Diode-Multi` | 175 | 0.875% | Anomaly | 175 | 0 |
| 8 | `Vegetation` | 1,639 | 8.195% | Anomaly | 1,639 | 0 |
| 9 | `Soiling` | 204 | 1.020% | Anomaly | 205 | -1 |
| 10 | `Offline-Module` | 827 | 4.135% | Anomaly | 828 | -1 |
| 11 | `No-Anomaly` | 10,000 | 50.000% | Normal | 10,000 | 0 |
| **Total** | **12 Classes** | **20,000** | **100.000%** | **50% / 50%** | **20,006** | **-6** |

- **Binary Distribution:** `10,000` Normal (`50.00%`) vs. `10,000` Anomaly (`50.00%`), binary ratio `1.00:1`.
- **Overall Majority / Minority:** `No-Anomaly` (`10,000`) / `Diode-Multi` (`175`); imbalance ratio = `57.1429:1`.
- **Anomaly-Only Majority / Minority:** `Cell` (`1,877`) / `Diode-Multi` (`175`); imbalance ratio = `10.7257:1`.

---

## 5. Image Integrity and Characteristics

- **Format / Mode / Dimensions:** `100%` (`20,000/20,000`) JPEG, single-channel grayscale (`L` mode), `24 × 40` pixels (`W=24, H=40`, aspect ratio `0.60`), `1` channel, `uint8` (`8-bit`).
- **Integrity:** `0` corrupted/unreadable images, `0` empty (0-byte) files, `0` constant-intensity images (`min_std = 1.5561`), `0` completely black or white images.
- **Metadata / Headers:** `0` images contain EXIF, GPS, camera, farm, flight, or module identifiers. Only JFIF tags (`jfif`, `jfif_version`, `jfif_unit`, `jfif_density`) are present.
- **Global Pixel Intensity Statistics (across `19,200,000` pixels):**
  - Pixel range: `[0, 255]`
  - Global pixel mean: `157.8903`, global pixel std: `39.5137`
  - Per-image mean intensity: min `10.7479`, max `250.8542`, avg `157.8902` (std across image means `33.7150`)
  - Per-image std dev (RMS contrast): min `1.5561`, max `74.4701`, avg `18.9681`
  - Per-image intensity range (`max - min`): avg `104.6297`
  - Per-image Michelson contrast `(max - min) / (max + min)`: avg `0.37769`
- **Modality & Temperature Conversion Verdict:** Grayscale infrared intensity only (not RGB, not false-color, not raw radiometric sensor output). Pixel values **cannot** legitimately be converted into degrees Celsius (`°C`).

---

## 6. Duplicate and Near-Duplicate Audit

- **Duplicate Filenames:** `0`
- **Exact Binary Duplicates (File SHA-256):** `22` groups (`44` images, `22` excess copies).
- **Exact Pixel Duplicates (Decoded Array SHA-256):** `22` groups (`44` images) — identical to the binary duplicate set:
  - `16` within-class groups (`11` `Shadowing`, `2` `Offline-Module`, `2` `Diode`, `1` `Vegetation`).
  - `6` cross-class groups with conflicting labels (`161`/`4518`, `450`/`7484`, `483`/`6888`, `543`/`5171`, `1124`/`7387`, `3915`/`7027`).
- **Exact Geometric Transforms (`hflip`, `vflip`, `rot180`):** `0` exact transformed matches (`0` pairs with `RMSE ≤ 1.0`).
- **Candidate Near-Duplicates (Non-identical, Pixel RMSE):**
  - `RMSE ≤ 1.0`: `4` pairs (`3` cross-class Normal-vs-Anomaly conflicts: `5687`/`15571`, `1448`/`16999`, `1594`/`13046`).
  - `RMSE ≤ 2.0`: `69` pairs (`4` cross-class, adding `4616`/`10147` at `RMSE = 1.0973`).
  - `RMSE ≤ 3.0`: `505` pairs (`7` cross-class).
  - `RMSE ≤ 5.0`: `7,364` pairs forming `552` connected components across `3,413` images (`519` cross-class pairs; note that at `24 × 40`, higher RMSE thresholds `~3–5` also capture smooth, low-contrast `No-Anomaly` modules that are not necessarily the same physical panel).

---

## 7. Benchmark Suitability & Conclusions

- **Well-Supported Tasks:** Binary anomaly detection (`Normal` vs. `Anomaly`), 12-class fault classification, classical Pattern Recognition feature engineering (statistical intensity moments, GLCM, LBP, HOG, PCA/LDA, SVM, Random Forest, KNN), compact/custom CNNs, transfer learning (requiring documented upsampling outside raw data), and unsupervised anomaly detection (`No-Anomaly` baseline).
- **Unsupported Tasks:** Object detection, semantic segmentation, exact fault localization (no spatial masks/boxes), radiometric temperature measurement / absolute `°C` estimation, and thermal severity grading (no temperature delta or power-loss ground truth).
- **Conclusion:** Despite `24 × 40` low resolution, severe multiclass imbalance, missing farm/flight group IDs, and minor duplicate/label noise (`22` exact duplicates + `4` sub-1.1-RMSE cross-class conflicts), `InfraredSolarModules` is **suitable** for an independent master's-level Pattern Recognition research project, provided future experiments enforce duplicate-aware splitting, strict fold-level preprocessing, imbalance-aware metrics (macro-F1, balanced accuracy, per-class PR/ROC), and explicit acknowledgment of resolution and non-radiometric constraints.
