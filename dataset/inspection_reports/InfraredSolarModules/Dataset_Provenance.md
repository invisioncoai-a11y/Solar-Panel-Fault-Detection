# Dataset Provenance — InfraredSolarModules

## 1. Identification and Authorship

| Attribute | Documented Detail | Source / Verification |
|---|---|---|
| **Official Dataset Name** | `InfraredSolarModules` | `README.md`, GitHub repository (`RaptorMaps/InfraredSolarModules`) |
| **Authors / Creators** | Matthew Millendorf, Edward Obropta, Nikhil Vadhavkar | Workshop paper (`ai4earth22.pdf`); Git history (`eobropta` / `Eddie Obropta <eddie@raptormaps.com>`) |
| **Organization** | Raptor Maps, Inc. | `LICENSE` (`Copyright (c) 2020 Raptor Maps, Inc.`), `README.md` |
| **Archive Release Date** | February 14, 2020 (`2020-02-14_InfraredSolarModules.zip`) | Filename & git commit `3e34f67` (`Fri Feb 14 21:38:21 2020 -0500`) |
| **Paper / Workshop Publication** | ICLR 2020 Workshop on AI for Earth Sciences (April 2020; README updated April 26, 2020) | `README.md`, git commit `fd18e29`–`88e2d1f` |
| **Associated Paper Title** | *Infrared Solar Module Dataset for Anomaly Detection* | ICLR 2020 AI for Earth Sciences Workshop (`ai4earth22.pdf`) |
| **Official Paper URL** | https://ai4earthscience.github.io/iclr-2020-workshop/papers/ai4earth22.pdf | `README.md` |
| **Official Repository** | https://github.com/RaptorMaps/InfraredSolarModules | `README.md` / project specification |

### Official Citation

From the associated ICLR 2020 AI for Earth Sciences Workshop publication:

```bibtex
@inproceedings{millendorf2020infrared,
  title={Infrared Solar Module Dataset for Anomaly Detection},
  author={Millendorf, Matthew and Obropta, Edward and Vadhavkar, Nikhil},
  booktitle={ICLR 2020 Workshop on AI for Earth Sciences},
  year={2020},
  url={https://ai4earthscience.github.io/iclr-2020-workshop/papers/ai4earth22.pdf}
}
```

---

## 2. License and Academic Usage Terms

- **License Type:** MIT License (`LICENSE`, lines 1–21).
- **Copyright Holder:** Raptor Maps, Inc. (2020).
- **Permissions:** Free of charge to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the dataset/software, subject to including the copyright notice and permission notice in all copies or substantial portions.
- **Warranty / Liability:** Provided "AS IS", without warranty of any kind.
- **Academic Usage Restrictions:** **None** under the MIT License beyond retaining the copyright and permission notice in derivative distributions or publications (plus standard academic citation practices). No non-commercial or redistribution restrictions exist in `LICENSE`.

---

## 3. Data Collection and Image Acquisition Methodology

### Documented Facts (Paper & Repository)
- **Acquisition Platforms:** Dual aerial platforms — **Unmanned Aerial Systems (UAS / UAVs)** and **manned (piloted) aircraft** aggregated by Raptor Maps from real-world solar farm inspections (paper `ai4earth22.pdf`). No ground-based handheld camera acquisition is documented.
- **Thermal Sensors:** Mid-wave infrared (MWIR) or long-wave infrared (LWIR) thermal imaging cameras (3–13.5 μm spectral band) paired with visible-spectrum (RGB) cameras during aerial inspection flights (paper `ai4earth22.pdf`).
- **Original Spatial Ground Sampling Distance (GSD):** Approximately **3.0 to 15.0 cm/pixel**, depending on flight altitude and camera payload (paper `ai4earth22.pdf`).
- **Original Image Processing by Creators:**
  1. Individual solar PV modules were **cropped** out of larger aerial orthomosaics / inspection frames (`24 × 40` pixels per module image).
  2. Images in the distributed archive are **single-channel 8-bit grayscale JPEGs** (`L` mode, `uint8` `[0, 255]`) with all EXIF, GPS, timestamp, sensor, and farm metadata stripped (verified programmatically across all 20,000 files).
- **Original Labeling Methodology:**
  - Labels were assigned by **trained domain experts / inspection professionals** at Raptor Maps (paper `ai4earth22.pdf`).
  - During labeling, **co-registered visible-spectrum (RGB) imagery** was cross-referenced alongside the infrared imagery to disambiguate physical causes such as shadowing, vegetation, soiling, and surface cracking (paper `ai4earth22.pdf`).
  - Note: RGB reference images are **not** included in the public `InfraredSolarModules` release; only the 24×40 grayscale infrared module crops and `module_metadata.json` are distributed.
- **Benchmark Status:** Yes — `InfraredSolarModules` is an established, widely cited public benchmark dataset for PV infrared anomaly classification (ICLR 2020 AI4Earth workshop, hosted on GitHub and Kaggle).

---

## 4. Documented Facts vs. Undocumented / Unverified Aspects

| Aspect | Status | Notes |
|---|---|---|
| Authors, organization, license, ICLR 2020 paper | **Documented** | Verified in `README.md`, `LICENSE`, git log, and workshop paper metadata |
| Aerial acquisition (UAV + manned aircraft), MWIR/LWIR, RGB cross-reference, expert human labeling | **Documented** | Reported in the associated ICLR 2020 workshop paper (`ai4earth22.pdf`) |
| Exact count of solar farms, geographic regions, dates, weather/irradiance conditions | **Undocumented** | Not included in `README.md` or `module_metadata.json` |
| Exact per-image platform (UAV vs. manned) or sensor model/GSD | **Undocumented** | No EXIF or camera/flight fields exist in the released files |
| Exact intensity normalization / contrast-stretching formula applied before 8-bit JPEG export | **Undocumented** | Cannot be inferred from JPEG headers (only standard JFIF density tags present) |
| Module manufacturer, cell technology (mono/poly-Si vs. thin-film) per image | **Partially Implied Only** | `Hot-Spot` / `Hot-Spot-Multi` are defined as thin-film in `README.md`, whereas `Cell` / `Cell-Multi` correspond to crystalline silicon cells; no per-image technology field exists |
| Physical module IDs, array row/string IDs, and flight IDs | **Undocumented** | Completely omitted from `module_metadata.json` |
| Discrepancy between `README.md` class counts (sum = 20,006) and actual dataset (20,000) | **Observed Fact** | Verified directly against `module_metadata.json` and `images/` (differences in `Cracking`, `Hot-Spot`, `Hot-Spot-Multi`, `Soiling`, `Offline-Module`) |
