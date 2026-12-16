# Original Benchmark Paper Analysis — Millendorf, Obropta, & Vadhavkar (2020)

- **Full Title:** *Infrared Solar Module Dataset for Anomaly Detection*
- **Authors:** Matthew Millendorf, Edward Obropta, and Nikhil Vadhavkar (Raptor Maps Inc., Somerville, MA, USA)
- **Venue & Year:** ICLR 2020 Workshop on AI for Earth Sciences (Published April 2020; archive committed February 14, 2020)
- **Official Paper URL:** https://ai4earthscience.github.io/iclr-2020-workshop/papers/ai4earth22.pdf
- **Official Repository:** https://github.com/RaptorMaps/InfraredSolarModules
- **Local Verified PDF:** `papers/exact_benchmark/2020_Millendorf_Infrared_Solar_Module_Dataset_Anomaly_Detection.pdf` (5 pages)

---

## 1. Extracted Technical Details (Verified by Page/Section/Table)

1. **Research Motivation (Abstract, Sec. 1–2, pp. 1–2):**
   - Cites 485 GW global PV capacity (>1.5 billion modules) and 29% annual growth; notes 1.6% annual power loss identified in 2019 aerial inspections (Sec. 5, p. 4).
   - Aerial infrared thermography (aligned with IEC TS 62446-3:2017) traditionally requires manual expert review; public IR datasets were lacking compared to RGB/EL datasets.
2. **Data Collection, Platforms, & Sensors (Sec. 3.1, p. 2):**
   - Aggregated by Raptor Maps from real-world solar farms using **both piloted (manned) aircraft and unmanned aerial systems (UAVs)**.
   - Payloads carried **midwave or longwave infrared (3–13.5 μm)** cameras alongside **visible-spectrum (RGB)** cameras.
   - Aerial Ground Sampling Distance (GSD) ranged from **3.0 to 15.0 cm/pixel**.
3. **Cropping, Image Transformations, & Annotations (Sec. 3.1, p. 2):**
   - Anomalies were cropped to individual solar modules (**24 × 40 pixels** each) and separated into 12 classes (11 anomaly types + `No-Anomaly`).
   - **Co-registered visible-spectrum (RGB) images were used by human labelers during classification to increase accuracy**, though RGB images are omitted from the public release.
   - No intensity scaling formula, colormap conversion, or bit-depth normalization procedure is documented in the paper.
4. **Original Benchmark Methodology & Results (Sec. 4, p. 4):**
   - **Crucial Fact:** The original paper **neither trained nor reported any baseline classifier, accuracy, or split protocol**. Instead, *"Benchmarking classification results that can be shared broadly with the community"* is explicitly listed as **Milestone 1** for future work (Sec. 4, p. 4).
   - **Figure 2 (p. 3) & Sec. 3.2 (p. 2):** Compares dataset proportions (50% `No-Anomaly`) against real-world aerial inspection findings (`2.2%` anomaly rate per Ewanich et al.), explaining that `10,000` `No-Anomaly` images were deliberately sampled so researchers could readjust proportions or detect out-of-taxonomy anomalies (Milestone 2).
   - **Milestone 3 (p. 4):** Algorithm optimization for real-time edge-computing deployment.

---

## 2. Comparison Against Phase 1 Local Dataset Inspection

| Attribute | Documented in Paper (2020) & `README.md` | Observed in Local Archive (`2020-02-14_InfraredSolarModules.zip`) | Verification Status |
|---|---|---|---|
| Total Image Count | Prose says `20,000`; Table 1 sums to **`20,006`** | **`20,000`** `.jpg` files & `20,000` JSON keys | **Discrepancy Confirmed (-6)** |
| `Cracking` Count | `941` (Table 1, p. 2) | **`940`** | `-1` discrepancy |
| `Hot-Spot` Count | `251` (Table 1, p. 2) | **`249`** | `-2` discrepancy |
| `Hot-Spot-Multi` Count | `247` (Table 1, p. 2) | **`246`** | `-1` discrepancy |
| `Soiling` Count | `205` (Table 1, p. 2) | **`204`** | `-1` discrepancy |
| `Offline-Module` Count | `828` (Table 1, p. 2) | **`827`** | `-1` discrepancy |
| Remaining 7 Classes | Exact match (`Cell` 1877, `Cell-Multi` 1288, `Shadowing` 1056, `Diode` 1499, `Diode-Multi` 175, `Vegetation` 1639, `No-Anomaly` 10000) | Exact match | Verified |
| Resolution & Format | `24 by 40 pixels` | `24 × 40` px (`W=24, H=40`), 8-bit grayscale (`L`), JPEG | Verified |
| Uncompressed Size | Paper Sec. 4.1 (p. 4) states **`81.9 MB`** | Archive = `15.50 MB`; extracted files = `12.63 MB` (`12.05 MiB`) | **Discrepancy Confirmed** (81.9 MB likely refers to an earlier/uncompressed/RGB-inclusive bundle or typo) |
| Duplicates / Conflicts | Not mentioned | `22` exact duplicate pairs (`6` cross-class conflicts); contiguous ID blocks `0–19999` | Undocumented in paper |

### Investigation of the `20,006` vs. `20,000` Discrepancy
- `README.md` (committed April 26, 2020) reproduces Table 1 of `ai4earth22.pdf` verbatim (`20,006` sum), while the ZIP archive (`2020-02-14_InfraredSolarModules.zip`, committed February 14, 2020) contains exactly `20,000` images (`0.jpg`–`19999.jpg`).
- Notice that `Nichida et al. (2024)` (Table 1, p. 6) and `Bharathi & Venkatesan (2022)` (Table 1, p. 2) report the **verified 20,000 counts** (`940`, `249`, `246`, `204`, `827`), whereas `Ayunts et al. (2025)` (Table 2), `Dişken (2026)` (Table 2), `Rahman et al. (2026)` (Table 4), `Yu & Ge (2026)` (Table 1), `Khaleeq & Sarfraz (2026)` (Table 1), and `Herve et al. (2026)` (Table 1) copy the `README.md` / paper Table 1 counts summing to `20,006` while loading the `20,000`-image archive.
- **Root Cause Determination:** The exact reason 6 entries differ between Table 1 and the packaged ZIP cannot be verified from released files or git history (`Unable to Verify`; likely minor post-tabulation curation or rounding/filtering when packaging the 20,000-image release).
