# Preprocessing Design Specification

**Project:** Leakage-Aware Domain-Specific Pattern Recognition for Low-Resolution Infrared Photovoltaic Fault Classification  
**Phase:** Phase 3 — Research Methodology, Experimental Protocol, and Layered Software Architecture Design  
**Status:** Design Specification Only (No preprocessing executed in Phase 3)

---

## 1. Design Principles

1. **Physical Semantics of Raw Intensity (`24x40`, `uint8`, `L`):** Because `InfraredSolarModules` stores relative grayscale thermal brightness (`0–255`) without absolute temperature calibration, **radiance/contrast transforms must be explicitly audited** so faulty hot spots are not suppressed or conflated with background sky/ground temperatures.
2. **Train-Only Fit Discipline:** Any operation requiring dataset statistics (`global_standardize`, histogram reference, etc.) MUST fit exclusively on `train` split pixels and apply fixed parameters to `val`/`test`.
3. **Determinism & Testability:** Every preprocessing operator takes an input array $I \in \mathbb{R}^{40 \times 24}$ (preserving exact `(H=40, W=24)` geometry in native pipelines) and an explicit parameter dict, returning an immutable transformed tensor/array without mutating `dataset/InfraredSolarModules/extracted/`.

---

## 2. Complete Candidate Preprocessing Operators (`OP-01` to `OP-18`)

| ID | Operator Name | Mathematical Definition | Key Parameters | Thermal / Fault Class Impact | Fit on Train Only? | Deterministic? | Failure / Distortion Risks |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `OP-01` | **Raw Cast (`raw_float`)** | $I' = I / 255.0 \in [0, 1]$ | `scale=255.0` | Preserves native relative thermal contrast across all 12 classes. | No (stateless) | Yes | Sensitivity to inter-flight global brightness shifts. |
| `OP-02` | **Per-Image Z-Score (`per_image_zscore`)** | $I' = \frac{I - \mu_I}{\sigma_I + \epsilon}$ | `eps=1e-6` | Removes global scene temperature offset; highlights relative intra-module peaks (`Hot-Spot`, `Cell`). | No (per-image) | Yes | Can amplify noise in uniform `Offline-Module` / `No-Anomaly` images (`sigma_I` near 0). |
| `OP-03` | **Per-Image Min-Max (`per_image_minmax`)** | $I' = \frac{I - \min(I)}{\max(I) - \min(I) + \epsilon}$ | `eps=1e-6` | Stretches every module to `[0, 1]`. | No (per-image) | Yes | Single-pixel outlier compresses entire module dynamic range; erases low-vs-high radiance cues in `Offline-Module`. |
| `OP-04` | **Train-Set Global Z-Score (`global_zscore`)** | $I' = \frac{I - \mu_{\text{train}}}{\sigma_{\text{train}} + \epsilon}$ | `mean_train`, `std_train`, `eps=1e-6` | Preserves inter-image radiance differences (`Offline-Module` stays dark; severe `Hot-Spot` stays bright). | **Yes** | Yes | Less invariant if test flight has shifted ambient background. |
| `OP-05` | **Robust Per-Image Scaling (`robust_iqr`)** | $I' = \frac{I - \text{median}(I)}{\text{IQR}(I) + \epsilon}$ | `q_low=25`, `q_high=75`, `eps=1e-6` | Centers background module temperature robustly against small intense `Hot-Spot` pixels. | No | Yes | `IQR == 0` when quantized background is flat (`Offline-Module`). |
| `OP-06` | **Percentile Clipping (`percentile_clip`)** | $I' = \text{clip}(I, P_a(I), P_b(I))$ then rescale | `p_low=1.0`, `p_high=99.0` | Suppresses dead/hot sensor pixel spikes. | No | Yes | Aggressive `p_high` clipping (`<99`) may truncate peak `Hot-Spot` core (`1–4` px at `24x40`). |
| `OP-07` | **Histogram Equalization (`hist_eq`)** | CDF remapping $I'(x) = 255 \cdot \text{CDF}_I(I(x))$ | `nbins=256` | Maximizes global contrast. | No | Yes | Severe noise blow-up on healthy `No-Anomaly` modules; distorts monotonic thermal gradients. |
| `OP-08` | **CLAHE (`clahe`)** | Tile-clipped adaptive histogram equalization | `clip_limit=2.0`, `tile_grid=(4,4)` | Enhances weak `Cracking`, `Soiling`, and `Shadowing` edges while bounding noise. | No | Yes | Tile boundary artifacts on `24x40`; large `clip_limit` creates false hot textures in `No-Anomaly`. |
| `OP-09` | **Gamma Correction (`gamma`)** | $I' = (I / 255.0)^{\gamma}$ | `gamma in {0.7, 1.5}` | Compresses (`<1`) dark cold faults or expands (`>1`) bright `Hot-Spot` peaks. | No | Yes | Requires class-agnostic tuning; hurts opposite end of dynamic range. |
| `OP-10` | **Gaussian Denoising (`gaussian_blur`)** | $I' = I * G_\sigma$ | `ksize=(3,3)`, `sigma=0.6` | Suppresses JPEG 8x8 block ringing and sensor shot noise. | No | Yes | Even `sigma >= 1.0` blurs 1–2 px `Hot-Spot` / thin `Cracking` signatures at `24x40`. |
| `OP-11` | **Median Denoising (`median_filter`)** | $I'(p) = \text{median}_{q \in \mathcal{N}_3(p)} I(q)$ | `ksize=3` | Removes salt-and-pepper sensor impulses while preserving `Diode` step edges. | No | Yes | Erases single-pixel `Hot-Spot` or thin 1-px `Cracking` lines! |
| `OP-12` | **Bilateral Denoising (`bilateral`)** | Edge-preserving spatial+range kernel filter | `d=3`, `sigma_color=15`, `sigma_space=1.5` | Smooths flat cell interiors while keeping sharp `Diode` / `Shadowing` boundaries. | No | Yes | Sensitive to `sigma_color` relative to low-contrast `Soiling`. |
| `OP-13` | **NLM Denoising (`nlm_denoise`)** | Non-local means patch similarity denoising | `h=5`, `patch=3`, `search=7` | Denoises repeating PV cell grid structure. | No | Yes | Slow CPU cost across `20k` images; can hallucinate cell patterns across `Cracking`. |
| `OP-14` | **Gradient / Sobel Magnitude (`sobel_mag`)** | $\|\nabla I\|_2 = \sqrt{G_x^2 + G_y^2}$ | `ksize=3` | Isolates `Diode` rectangular boundaries, `Cracking` discontinuities, and cell borders. | No | Yes | Loses absolute polarity (cold `Shadowing` vs hot `Diode`); better as feature channel than standalone image. |
| `OP-15` | **Laplacian / LoG Sharpening (`unsharp_mask`)** | $I' = I + \alpha (I - I * G_\sigma)$ | `alpha=0.5`, `sigma=0.8` | Accentuates subtle `Cracking` and `Cell` hot edges after JPEG compression. | No | Yes | Amplifies JPEG 8x8 blocking artifacts. |
| `OP-16` | **Background Subtraction (`tophat_bg_sub`)** | $I' = I - \text{GaussianBlur}(I, \sigma_{\text{bg}})$ | `sigma_bg=5.0` | Suppresses slow irradiance/vignetting gradients; isolates localized `Hot-Spot` / `Cell` peaks. | No | Yes | Cancels uniform module-wide faults (`Offline-Module`). |
| `OP-17` | **Morphological Top-Hat (`white_tophat`)** | $I' = I - (I \circ B_{k})$ | `kernel_ellipse=(5,5)` | Extracts bright small thermal blobs smaller than structuring element (`Hot-Spot`, `Cell`). | No | Yes | Destroys cold faults (`Offline-Module`, `Shadowing`, `Vegetation`) and large `Diode` blocks. |
| `OP-18` | **Controlled Spatial Resizing (`resize_op`)** | $I' = \text{Interp}(I, (H_{\text{out}}, W_{\text{out}}))$ | `target_size`, `interp in {bilinear, bicubic, lanczos}` | Adapts `40x24` to transfer backbones (`224x224` or aspect-preserving `224x136` padded `224x224`). | No | Yes | Interpolation blurs micro-anomalies; bilinear aspect-ratio warping (`24:40 -> 1:1`) distorts `Diode` strip geometry unless padded. |

---

## 3. Canonical Preprocessing Pipelines (`P0`–`P5`) for Controlled Ablation

All experiments lock geometry to native `40x24` (`H=40, W=24`) unless explicitly evaluating resolution transfer (`E6`/`E7`):

- **`P0` (Native Raw Cast):** `OP-01` (`raw_float` `/ 255.0`). Minimalist baseline preserving exact pixel relationships.
- **`P1` (Train-Global Standardized):** `OP-01` -> `OP-04` (`global_zscore` fit on Train). Standard reference for CNN & linear models preserving inter-module intensity levels.
- **`P2` (Per-Image Relative Thermal + Gentle Noise Suppression):** `OP-01` -> `OP-12` (`bilateral d=3, sc=0.06, ss=1.5`) -> `OP-02` (`per_image_zscore`). Tests invariance to flight brightness offset while protecting cell edges.
- **`P3` (CLAHE Contrast-Enhanced):** `OP-08` (`clahe clip=2.0, grid=(4,4)`) -> `OP-01` -> `OP-04`. Evaluates whether local contrast enhancement helps subtle `Cracking`/`Soiling` or harms `No-Anomaly` precision.
- **`P4` (Thermal Anomaly Isolation / Background Subtraction Variant):** `OP-01` -> `OP-16` (`tophat_bg_sub`) stacked alongside `OP-04` (only for dual-channel / classical feature extraction comparison).
- **`P5` (Transfer-Learning Geometry Wrapper):** `P1` (or `P0`) followed by `OP-18` with either (a) Direct Square Warp (`224x224` bicubic + ImageNet channel repeat/stats) or (b) Aspect-Preserving Resize + Zero/Edge Pad (`224x136 -> 224x224`).

---

## 4. Mandatory Unit Test Specifications (for Phase 5)

1. `test_determinism`: Applying any pipeline `Pi` twice to identical inputs produces `max_abs_diff == 0.0`.
2. `test_shape_and_dtype`: Native pipelines `P0–P4` output `float32` array of exact shape `(40, 24)` with zero `NaN`/`Inf`.
3. `test_zero_variance_guard`: Constant input (`all 0` or `all 255`) passed to `OP-02`, `OP-03`, `OP-05` produces finite zero-valued output (no `ZeroDivisionError` or `NaN`).
4. `test_train_only_fit`: Fitting `P1` on `train` never changes `mean_train` / `std_train` when transforming `val`/`test`.
5. `test_immutability`: Source `uint8` array and source file checksums remain untouched after pipeline execution.
