# Domain-Specific Feature Engineering Design

**Project:** Leakage-Aware Domain-Specific Pattern Recognition for Low-Resolution Infrared Photovoltaic Fault Classification  
**Phase:** Phase 3 — Research Methodology, Experimental Protocol, and Layered Software Architecture Design  
**Status:** Design Specification Only (Zero feature extraction executed in Phase 3)

---

## 1. Domain Rationale for `24x40` Photovoltaic Thermal Imagery

At `24x40` (`960` pixels per module), classical pattern recognition does not fail from lack of depth; prior literature underperformed because generic or underspecified features ignored **PV module physical geometry** (cell matrix symmetry, bypass-diode string strips, whole-module cold disconnection, sharp hot-spot concentration vs. diffuse soiling/shading). Every feature family below is mathematically explicit, reproducible from raw `I` (`40x24`), and **strictly model-independent** (no neural/YOLO/classifier-derived descriptors).

---

## 2. Feature Groups Specification (`F1`–`F8`)

### `F1`: Raw Flattened Pixel Baseline (`raw_960`, dim = `960`)
- Row-major vectorization of preprocessed `40x24` normalized float image (`OP-01` or `P1`). Serves as the algebraic null baseline to prove domain features add non-trivial inductive bias.

### `F2`: Global Thermal Intensity & Higher-Order Statistics (`global_stats`, dim = `18`)
Computed on raw `[0, 255]` or `[0, 1]` scale before per-image Z-scoring so absolute relative radiance (`Offline-Module` vs `Hot-Spot`) is preserved:
- Central tendency & dispersion: `mean`, `std`, `variance`, `mad` (median absolute deviation), `iqr` ($Q_{75}-Q_{25}$), `range` ($\max - \min$), `cv` ($\sigma / (\mu + \epsilon)$).
- Extremes & percentiles: `min`, `max`, `p01`, `p05`, `p25`, `p50` (median), `p75`, `p95`, `p99`.
- Distributional shape: `skewness` (positive tail signals localized `Hot-Spot`/`Cell`), `excess_kurtosis` (peakedness vs uniform `No-Anomaly`), `shannon_entropy` (16-bin intensity entropy).

### `F3`: Quantized Thermal Histogram Descriptors (`hist_features`, dim = `16` or `32`)
- Normalized intensity histogram over $B \in \{16, 32\}$ uniform bins in `[0, 1]`, plus cumulative thermal tail ratios (`frac_above_mu_plus_1std`, `frac_above_mu_plus_2std`, `frac_below_mu_minus_1std`). Captures bimodal distributions common in `Diode`, `Shadowing`, and `Vegetation`.

### `F4`: PV Spatial Zoning & Directional Thermal Profiles (`spatial_zoning`, dim = `52`)
Exploits rectangular `H=40 x W=24` module orientation to distinguish **bypass-diode substrings** (`Diode`, `Diode-Multi`), **border intrusions** (`Vegetation`, `Shadowing`), and **single-cell vs distributed faults**:
- **Regular Grid Pooling (`4x2` = `8` zones of `10x12` px + `5x3` = `15` zones of `8x8` px):** Per-zone `mean` and `std` (`8*2 + 15*2 = 46` dims? Let's keep canonical fixed configuration: **`5x3` grid = `15` cells**, `mean` & `std` = `30` dims; **`3` vertical column strips** matching typical PV substrings (`8 px` width each) `mean`, `std`, `max` = `9` dims; **`5` horizontal row strips** (`8 px` height each) `mean` & `std` = `10` dims).
- **Spatial Asymmetry & Center-vs-Border Descriptors (`3` dims):**
  - Left-right symmetry score: $\|I[:, :12] - \text{flip}(I[:, 12:])\|_1 / (40 \times 12)$.
  - Top-bottom symmetry score: $\|I[:20, :] - \text{flip}(I[20:, :])\|_1 / (20 \times 24)$.
  - Border-to-interior thermal ratio: $\mu_{\text{border}(3\text{px})} / (\mu_{\text{interior}} + \epsilon)$ (sensitive to `Vegetation` / frame `Shadowing`).

### `F5`: Texture Descriptors — GLCM, LBP & Gabor (`texture`, dim = `72`)
- **GLCM (Gray-Level Co-occurrence Matrix, quantized to `16` levels):** Distances $d \in \{1, 2\}$, averaged + directional differences across $\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$; 6 Haralick properties (`contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`, `ASM`) across `2` distances = `12` dims + horizontal-vs-vertical anisotropy (`|0° - 90°|`) = `6` dims -> `18` dims total.
- **LBP (Uniform Local Binary Patterns):** Radius $R=1, P=8$ (`uniform` mapping = `10` histogram bins) + $R=2, P=8$ (`10` bins) -> `20` dims. Separates grainy `Soiling`/`Vegetation` from smooth `No-Anomaly`/`Offline-Module`.
- **Multi-Scale Oriented Gabor Filter Bank:** Orientations $\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$ $\times$ wavelengths $\lambda \in \{4, 8\}$ px (`mean` and `std` of filter response energy) -> `4 * 2 * 2 = 16` dims + orientation dominance ratio (`2` dims) = `18` dims.
- *Optional sub-ablation toggles isolate GLCM (`18`), LBP (`20`), and Gabor (`18`) independently (`56` combined texture dims).*

### `F6`: Gradient, Edge & HOG Descriptors (`gradient_hog`, dim = `180`)
- **Sobel Directional Gradient Summary (`10` dims):** Mean, std, max, and 95th percentile of $|G_x|$, $|G_y|$, and $\|\nabla I\|_2$, plus **vertical-to-horizontal edge energy ratio** $\sum G_x^2 / (\sum G_y^2 + \epsilon)$ (strongly highlights longitudinal `Diode` substring steps vs transverse cracks).
- **Canny / Multi-Threshold Edge Density (`6` dims):** Edge pixel fraction at low/medium/high Otsu/percentile thresholds plus center-interior edge density.
- **Compact Low-Res HOG (`hog`, dim = `144`):** `orientations=9`, `pixels_per_cell=(8, 8)` (yielding `5 x 3` cells), `cells_per_block=(2, 2)` -> `4 * 2 * 36`? Exact formula: `5x3` cells with `2x2` blocks gives `(5-1)*(3-1) = 4*2 = 8` blocks $\times 4 \times 9 = 288$ dims, OR `pixels_per_cell=(10, 8)` (`4x3` cells -> `3*2 = 6` blocks $\times 36 = 216$ dims), OR `orientations=6, pixels_per_cell=(8,8), cells_per_block=(2,2)` -> `8 * 4 * 6 = 192` dims. Let us fix the exact spec: `orientations=6, pixels_per_cell=(8, 8), cells_per_block=(2, 2)` on `40x24` -> `(5-1) x (3-1) = 8` blocks $\times (2 \times 2 \times 6) = 192$ dims (compact, deterministic, exact integer cell division `40/8=5`, `24/8=3`).

### `F7`: Model-Independent Relative Anomaly Region Descriptors (`thermal_blob`, dim = `26`)
Directly captures PV fault morphology **without using any trained model**:
- Relative z-score hot mask $M_{\text{hot}} = \mathbb{I}(I > \mu_I + k \sigma_I)$ for $k \in \{1.5, 2.0, 2.5\}$ and cold mask $M_{\text{cold}} = \mathbb{I}(I < \mu_I - 1.5 \sigma_I)$:
  - Hot pixel area fractions (`k=1.5, 2.0, 2.5`), cold pixel area fraction (`k=1.5`): `4` dims.
  - 8-connected component analysis on $M_{\text{hot}}(k=1.5)$ and $M_{\text{hot}}(k=2.0)$ (`skimage.measure.label` / `cv2.connectedComponentsWithStats`):
    - `num_hot_components` (`k=1.5`, `k=2.0`): `2` dims (separates single `Hot-Spot` / `Cell` from `Hot-Spot-Multi` / `Cell-Multi`).
    - Largest hot component area fraction, mean area fraction, aspect ratio ($\max(w,h)/\min(w,h)$), eccentricity / solidity, normalized centroid `(cy/40, cx/24)`, peak-to-background contrast $(\mu_{\text{comp}} - \mu_{\text{bg}})/(\sigma_{\text{bg}} + \epsilon)$, and spatial spread (std of component centroids when count $\ge 2$): `10` dims.
  - Same compact region descriptors for largest cold component on $M_{\text{cold}}(k=1.5)$ (`num_cold_components`, `largest_cold_area`, `cold_aspect_ratio`, `cold_border_overlap`): `4` dims.
  - Local peak count (3x3 local maxima exceeding $\mu_I + 2\sigma_I$) and peak spatial dispersion: `6` dims.

### `F8`: Frequency-Domain Descriptors (`frequency_dct_fft`, optional ablation group, dim = `32`)
- **2D DCT Low-Frequency Zig-Zag Coefficients (`20` dims):** Top 20 low-frequency 2D-DCT log-magnitude coefficients capturing coarse spatial bands (`Diode`, `Shadowing`).
- **2D FFT Radial & Directional Power Bands (`12` dims):** Log-power in 4 radial frequency rings + horizontal/vertical spectral energy ratio.

---

## 3. Canonical Feature Registry & Schema Contract

Every feature extractor implements `BaseFeatureExtractor.extract(image_batch, config) -> FeatureMatrix`:
- **Column Naming Convention:** `<group>__<subfeature_name>` (e.g., `global_stats__skewness`, `thermal_blob__num_hot_comp_k20`, `hog__b0_o2`).
- **Metadata Tracking:** Outputs a `FeatureSchema` containing ordered `feature_names`, `group_map`, `dimension`, `preprocessing_id`, and `extractor_version`.
- **Full Engineered Vector (`F_all_core` = `F2 + F3 + F4 + F5 + F6 + F7`):** `18 + 19 + 52 + 56 + 208 + 26 = 379` interpretable dimensions (or `+32 = 411` with optional `F8`, vs. `960` raw pixels), all bounded and auditable via SHAP/permutation importance and ANOVA F-scores in Phase 6–8.
