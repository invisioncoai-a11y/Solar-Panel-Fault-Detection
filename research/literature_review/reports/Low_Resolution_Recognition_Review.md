# Low-Resolution (`24 × 40`) Image Recognition Review — InfraredSolarModules

## 1. Fundamental Constraints of `24 × 40` (`960`-Pixel) Infrared Crops
- Each image contains only `960` 8-bit grayscale intensities compressed via lossy `8 × 8` JPEG DCT blocks (`3 × 5` macroblocks per image!).
- At aerial GSD of `3.0–15.0 cm/pixel`, fine physical defects (`Cracking`, `Soiling`, single-cell boundaries) span only `1–4` pixels, making high-frequency edge details indistinguishable from JPEG quantization noise.
- **Information-Theoretic Reality:** Upsampling `24 × 40` to `224 × 224` (`5.6×` height, `9.33×` width — an anisotropic distortion of `1.67:1` aspect ratio if resized to square!) adds **zero new spatial information**; it only interpolates smoothed sub-pixel grids and increases CNN/ViT FLOPs by **~30×–200×** (e.g., `Ayunts et al. 2026` Table 13: `SlantNet` `21M` FLOPs vs. `Swin-T` `4,680M` FLOPs = `223×` compute).

## 2. How Prior Studies Handled `24 × 40` Resolution

| Resolution Handling Regime | Studies | Key Empirical Observations |
|---|---|---|
| **Native `24 × 40` (or `40 × 24`) Grayscale** | `Pamungkas (2023)`, `Dekhandji (2025)`, `da Silveira Junior (2025)`, `Dişken (2026)`, `Zhang (2023)` (3-ch), `Rahman (2026)` (GAN) | `Dişken (2026)` achieved `94.98%` binary Acc at native `1×40×24` (`1.4M` params) using fixed 4-direction differential filters — outperforming `224×224` `Swin-Tiny`/`ViT-Tiny` (`94%`, `Aksoy 2025`) and matching `224×224` `JEFFNet` (`94.78%`, `108.6M` params)! |
| **Compact Low-Res (`32×32`, `40×40`, `62×62`, `80×80`)** | `Ayunts (2025)` (`40×40`), `Ayunts (2026)` (`80×80`), `Bharathi (2022)` (`62×62`), `Bharathi (2023)` (`32×32`) | `Ayunts (2025)` (`SlantNet`, `40×40×1`, `3.55 MMac`) outperformed scratch `ResNet50`/`Swin`/`ViT` (`224×224`) on both binary (`95.10%`) and 12-class (`82.75%`). Note `Bharathi (2023)` showed Swin patch size `4×4` collapsed (`1.85%`) vs. `8×8` (`92.2%`) on `32×32` inputs. |
| **Heavy Upsampling to `224×224` / `227×227` RGB** | `Açıkgöz (2022)`, `Dhamale (2023)`, `Duranay (2023)`, `Ayunts (2024)`, `Aksoy (2025)`, `Qader (2025)`, `Kim (2025)`, `Azimidokht (2026)`, `Khaleeq (2026)` | Necessary only to match ImageNet/ViT input stems; `Azimidokht (2026)` (`108.6M` params) achieved `83.88%` 12-class Acc / `72.60%` Macro-F1, only `+1.13 pp` accuracy above `40×40` `SlantNet` (`3.36M` params, scratch) despite `32×` more parameters! |
| **Jet / Pseudo-Color Mapping** | `Eristi (2024)`, `Abdulkhaleq (2026)`, `Ayunts (2025)` (INFERNO->TIA decolor) | `Eristi (2024)` reported `+2.68 pp` gain from Jet colormap on a 995-image subset, but pseudo-coloring imposes arbitrary non-linear RGB transitions onto non-radiometric 8-bit values. |

## 3. Verified Literature Gaps in Low-Resolution Recognition
1. **Zero Controlled Native-vs-Upsampled Ablations:** No study tested the *same* backbone/classifier across native `24 × 40` (aspect-preserving) vs. `128 × 128` vs. `224 × 224` bilinear/bicubic upsampling.
2. **Zero Handcrafted Low-Resolution Pattern Recognition Baselines:** Classical `960`-pixel descriptors (`GLCM`, `LBP`, `HOG`, spatial grid moments, intensity percentiles, `PCA`/`LDA`) paired with `SVM`/`RF`/`XGBoost`/`KNN` have never been rigorously benchmarked against CNNs under identical leak-free splits.
