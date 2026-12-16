# Phase 5.3 — Independent Contrast Enhancement

Status: **COMPLETE_AND_VERIFIED**. Report date: **2026-12-05 (Asia/Amman)**. Authorized scope ends at Phase 5.3. Phase 5 as a whole and Phases 5.4–5.9 and 6–13 remain locked.

## Executive summary and recovery reference

Four stateless algorithm families and nine independent configurations processed 13,965 training and 3,005 validation images each. Coverage is 152,730 transformations over 16,970 unique authorized source images. Each production output was checked for shape, channel count, dtype, finite values, mathematical bounds, input immutability and exact repeatability. Separate NumPy implementations independently reproduced every output SHA-256. No dataset-level fitting, test decoding, feature extraction, annotation generation or model initialization/training occurred.

The workspace has no Git repository; none was initialized. Before implementation, 409 source/documentation files were preserved in `Results/phase5_3_implementation/source_before.zip` and 387 existing processed artifacts were inventoried. Archive/annotation bytes, prior artifact hashes, existing registry fingerprints and all 18 normalization state fingerprints were verified before source edits. The unchanged Phase 5.2 independent verifier was also run with only its evidence destination redirected: all 118,790 old output hashes and all 18 states passed, with no old report overwritten. Historical Phase 5.1/5.2 reports are preserved.

## Architecture and scientific reconciliation

Execution remains `RUN.py → DALCore → PreprocessingCore → ContrastService`, using the existing `OperationRegistry`, `PipelineRegistry`, `BasePreprocessingOperation`, `PartitionAwareLoader`, `FitScopeGuard` and TestSetLock. The existing pipeline builder and executor now expose contrast-specific execution functions. The contrast package supplies its schema and analysis; it reuses Phase 5.2 source/bundle verification, array payload serialization, canonical hashing, CSV serialization and atomic writers. Completion is marked by checksums after all bundle files are persisted. No competing DAL or preprocessing orchestrator was introduced.

P0 and every N1–N7 pipeline definition remain unchanged. P0 stays raw 0–255 float32. Each C arm starts directly from native uint8 input. `/255` inside C1–C3 specifies their own output representation and is not a chain with N1. Historical P3 remains disabled and unchanged: its CLAHE 4×4 plus normalization sequence is a future combined ablation, not an alias that silently replaces C2A. The research draft's gamma 1.5 is superseded for this authorized diagnostic phase by the user's prespecified 1.3; no research registry experiment or predictive result was executed. OP-10 remains reserved for later Gaussian denoising; local normalization uses OP-09L.

## Mathematical definitions and native image behavior

- **C1 / OP-07:** OpenCV global equalization uses 256 bins, subtracts the first occupied CDF, scales by `255/(960−count_at_first_intensity)`, rounds a float32 LUT to uint8, then returns float32 `LUT[x]/255`. Constant images preserve their DN before `/255`. Quantization can merge originally distinct levels. This convention refines the historical unnormalized CDF sketch and is verified against a separate NumPy CDF implementation. [OpenCV equalization source](https://raw.githubusercontent.com/opencv/opencv/4.13.0/modules/imgproc/src/histogram.cpp).
- **C2 / OP-08:** OpenCV CPU CLAHE uses uint8 histograms, clips histogram bins, redistributes excess counts and bilinearly interpolates tile-centre LUTs; its uint8 result is converted to float32 `/255`. Grid tuples are **tile counts (x,y)**. C2A `(2,2), clip=2` has 12×20 pixel tiles and effective bin cap 1; C2B `(3,5), clip=2` has 8×8 tiles and cap 1; C2C `(2,2), clip=4` has 12×20 tiles and cap 3. The cap is `max(1, floor(clip_limit * tile_area / 256))`. All three native grids divide 24×40 exactly and require zero padding. For nondivisible test grids, OpenCV pads right/bottom with `BORDER_REFLECT_101`; output geometry stays native. An independent NumPy reference reproduces clipping, redistribution, rounding and interpolation. C2A is prespecified, not optimized. [OpenCV CLAHE source](https://raw.githubusercontent.com/opencv/opencv/4.13.0/modules/imgproc/src/clahe.cpp).
- **C3 / OP-09:** `y=(x/255)^gamma`, evaluated in float64 and cast once to float32, with gamma 0.7 or 1.3. Gamma below one brightens interior unit intensities; gamma above one darkens them. There is no reciprocal-gamma convention or uint8 intermediate. Gamma 1.0 matches N1 exactly and is tested only as a control.
- **C4 / OP-09L:** For each 3×3, 5×5 or 7×7 reflected neighborhood, `y=(x−mean)/max(std,0.001)`. Epsilon is in raw digital-number units. `BORDER_REFLECT` repeats the edge (NumPy `symmetric`). Population moments use float64 exact integer neighborhood sums and `variance=(n*sum_sq−sum²)/n²`, avoiding cancellation in uniform regions. Uniform neighborhoods produce zero. Signed values are retained without clipping. Because the centre belongs to its neighborhood, the mathematical magnitude bound is `sqrt(n−1)`. Local moment calculations are internal contrast statistics, not independent denoising outputs.

All operations preserve `(40,24)`, one channel and float32 output. No JPEG re-encoding or resizing is used. Library versions and effective parameters are recorded in each `operation_config.json` and included in compatibility checks.

## Actual dataset execution

| Pipeline | Parameters | Train | Validation | Observed range | Shape RMS change (%) | Numerical status | Runtime (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C1_histogram_equalization | {"cdf_convention": "opencv_cdf_min", "constant_policy": "preserve", "nbins": 256, "output_dtype": "float32"} | 13965 | 3005 | [0.0, 1.0] | 58.747830 | COMPLETED_AND_VERIFIED | 23.147716 |
| C2A_clahe_grid2x2_clip2 | {"clip_limit": 2.0, "output_dtype": "float32", "tile_grid": [2, 2]} | 13965 | 3005 | [0.007843, 1.0] | 8.399090 | COMPLETED_AND_VERIFIED | 23.55068 |
| C2B_clahe_grid3x5_clip2 | {"clip_limit": 2.0, "output_dtype": "float32", "tile_grid": [3, 5]} | 13965 | 3005 | [0.023529, 1.0] | 9.438861 | COMPLETED_AND_VERIFIED | 23.277748 |
| C2C_clahe_grid2x2_clip4 | {"clip_limit": 4.0, "output_dtype": "float32", "tile_grid": [2, 2]} | 13965 | 3005 | [0.007843, 1.0] | 22.440473 | COMPLETED_AND_VERIFIED | 24.176832 |
| C3A_gamma_0_7 | {"gamma": 0.7, "output_dtype": "float32"} | 13965 | 3005 | [0.0, 1.0] | -1.910856 | COMPLETED_AND_VERIFIED | 23.843138 |
| C3B_gamma_1_3 | {"gamma": 1.3, "output_dtype": "float32"} | 13965 | 3005 | [0.0, 1.0] | 1.711862 | COMPLETED_AND_VERIFIED | 23.519179 |
| C4A_local_contrast_3x3 | {"boundary": "reflect", "epsilon": 0.001, "output_dtype": "float32", "window_size": 3} | 13965 | 3005 | [-2.828427, 2.828427] | -23.863752 | COMPLETED_AND_VERIFIED | 25.138976 |
| C4B_local_contrast_5x5 | {"boundary": "reflect", "epsilon": 0.001, "output_dtype": "float32", "window_size": 5} | 13965 | 3005 | [-4.89898, 4.89898] | -15.853375 | COMPLETED_AND_VERIFIED | 24.126983 |
| C4C_local_contrast_7x7 | {"boundary": "reflect", "epsilon": 0.001, "output_dtype": "float32", "window_size": 7} | 13965 | 3005 | [-6.928203, 4.13803] | -11.619252 | COMPLETED_AND_VERIFIED | 25.252079 |

The shape RMS change column compares mean per-image RMS after diagnostic-only min-max mapping to [0,1]. It measures redistribution of spatial intensity values after removing image amplitude/brightness, not a physical-temperature or absolute contrast gain. Actual operation-scale min/max, population moments, quartiles and percentiles are separately reported in `contrast_partition_statistics.csv`.

## Contrast and fault-pattern information

| Pipeline | Shape RMS | 32-bin shape entropy | Mean shape gradient | Bright 5% IoU | Dark 5% IoU | Order reversals | New ties |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P0_raw_baseline | 0.1846458872610339 | 4.147570565514622 | 0.0562556205739495 | 1.0 | 1.0 | 0 | 0 |
| C1_histogram_equalization | 0.2931213394783085 | 4.737880014310112 | 0.09604383963059067 | 0.996827 | 0.996189 | 0 | 13027 |
| C2A_clahe_grid2x2_clip2 | 0.2001544621557096 | 4.274606440297522 | 0.06613763329023828 | 0.522277 | 0.817139 | 14121 | 59212 |
| C2B_clahe_grid3x5_clip2 | 0.2020743557105823 | 4.456725940619022 | 0.08472516669241054 | 0.429696 | 0.609772 | 108147 | 59485 |
| C2C_clahe_grid2x2_clip4 | 0.2260812973554784 | 4.585331945563879 | 0.07481976970992103 | 0.489214 | 0.649839 | 26238 | 28092 |
| C3A_gamma_0_7 | 0.18111756969943793 | 4.096018444104221 | 0.05493469173529873 | 1.0 | 1.0 | 0 | 0 |
| C3B_gamma_1_3 | 0.18780676976813324 | 4.190761182494119 | 0.05744641867433697 | 1.0 | 1.0 | 0 | 0 |
| C4A_local_contrast_3x3 | 0.14058245117173956 | 4.132100858697017 | 0.1829678937674337 | 0.138088 | 0.078438 | 416187 | 10610 |
| C4B_local_contrast_5x5 | 0.1553732826584688 | 4.266827240094237 | 0.15480105814783068 | 0.195875 | 0.159232 | 349773 | 376 |
| C4C_local_contrast_7x7 | 0.16319141595131803 | 4.313320776988296 | 0.13273125833577917 | 0.258401 | 0.209008 | 309455 | 41 |

All exploratory metrics and figures use training data only. Shape entropy uses 32 equal-width bins on the diagnostic [0,1] scale, with the upper endpoint in bin 31 and logarithm base two. Local standard deviation uses 3×3 reflected neighborhoods; gradient magnitude uses forward pixel differences. Michelson `(max−min)/(max+min)` is computed only for nonnegative bounded outputs with nonzero denominator and is omitted for signed local normalization. Output-scale RMS values for C4 are not compared directly with bounded C1–C3 or raw DN.

Dynamic range, between-image mean variability, saturation, mean unique levels, low-contrast behavior and per-class means are recorded. Spatial order, profile correlation and bright/dark 5% overlap use a deterministic canonical-training-order sample capped at 1,500 images, with exact sample/pair counts in the CSVs. Adjacent order reversals and newly created ties are recorded separately. The top-k overlap is tie-sensitive and never represents a verified lesion location. No masks, boxes, labels or model-ready per-image diagnostic matrices are saved.

CLAHE boundary diagnostics compare mean jumps at tile boundaries with nonboundary jumps at identical locations in the raw and processed images. They are descriptive proxies, not proof that a boundary artifact exists. The 12-class gallery includes Cell, Cell-Multi, Cracking, Diode, Diode-Multi, Hot-Spot, Hot-Spot-Multi, Shadowing, Soiling, Vegetation, Offline-Module and No-Anomaly; dedicated Hot-Spot/Diode and low-contrast figures support visual inspection. No family or parameter value is selected as a predictive winner.

Observed training findings (13,965 images for aggregate metrics; 1,397 images and 2,094,592 originally distinct adjacent pairs for spatial metrics):

- Both gamma settings retained every sampled adjacent order and introduced zero ties. Bright/dark 5% overlap was 1.0 for both. Mean unit intensity changed from 0.618871 for P0/255 to 0.709309 for gamma 0.7 and 0.542872 for gamma 1.3. This preserves pixel ranking while changing brightness and the relative size of intensity differences.
- C1 introduced 13,027 adjacent ties without reversing order. Mean distinct levels fell from 87.450 to 71.376 per image despite the rise in 32-bin shape entropy from 4.148 to 4.738 bits. Thus a higher coarse-bin entropy does not establish preservation of original levels. Between-image mean variability on the common unit scale fell from 0.132567 to 0.007079, showing substantial removal of overall brightness differences.
- CLAHE sensitivity was measurable: C2A/C2B/C2C produced 14,121/108,147/26,238 adjacent order reversals. Bright-region overlaps were 0.522277/0.429696/0.489214; dark-region overlaps were 0.817139/0.609772/0.649839. Boundary/nonboundary jump ratios changed from 0.423006 to 0.392478 for C2A, 0.580692 to 0.600735 for C2B, and 0.423006 to 0.451063 for C2C. These pooled ratios do not show a universal boundary discontinuity and do not rule out artifacts in individual images.
- C4 produced 416,187/349,773/309,455 adjacent order reversals for 3/5/7-pixel windows. Mean shape gradient was 0.182968/0.154801/0.132731, versus raw 0.056256, even though shape RMS decreased. The displayed examples emphasize small spatial variation; larger windows retain more broad structure in these examples. Bright/dark overlap remains much lower than gamma or C1, so the effect must be evaluated cautiously in a later controlled study.
- In the 1,397-image low-contrast subset, mean output RMS on the same bounded unit scale rose from 0.028715 (P0/255) to 0.295621 (C1) and 0.054619/0.085665/0.093643 (C2A/B/C). Increased variation can reveal structure or amplify acquisition/JPEG variation; these labels cannot distinguish those explanations. C4 RMS has different standardized units and is not included in that comparison.

## Numerical verification and tests

Full-suite result: **86 discovered, 86 passed, 0 failures, 0 errors, 0 skipped; actual exit 0**. Unittest time: **576.318 s**; subprocess wall time: **580.969 s**. All 65 prior test methods remain. Three previous tests were updated solely to reflect explicit Phase 5.3 authorization and now affirm the four new stateless operations while retaining later-phase prohibitions; no mathematical or integrity assertion was removed to obtain a pass.

New coverage includes all formulas, constants/near-constants, local mean/population variance and reflected boundaries, CLAHE padding/tile geometry, gamma identity/strict ordering, exact independent NumPy parity, invalid inputs/settings, all-image native output and immutability, deterministic repeat execution, native parameter independence, operation registration, circular-import prevention, scope/configuration rejection, atomic-write interruption, checksum corruption, incompatible overwrite rejection, partial compatible repair, DAL/CLI integration, artifact reuse, unchanged P0/normalization definitions and rejection of test/tampered source access before decode.

Explicit numerical tolerances: float32 formula tests absolute **6e-8**, zero relative tolerance; local population variance against direct neighborhood calculations absolute **1e-9**; operation-specific range validation permits **1e-6** roundoff. Reference output SHA-256 comparisons use **exact little-endian C-order float32 bytes**, including all CLAHE rounding. All 152,730 production output records also passed separate repeated transformations; these verification repeats and the independent audit recomputations are distinguished from new production coverage.

| Pipeline | Canonical preprocessing SHA-256 |
| --- | --- |
| C1_histogram_equalization | `76329b180ae3377c970311a8fd33150dc220c39fc1dae00d932db43af78ecb4a` |
| C2A_clahe_grid2x2_clip2 | `0dfdcbafffd728f359c61b9410781f35af3a6b0397bdf8a2b06ae6b55f88a253` |
| C2B_clahe_grid3x5_clip2 | `c1fe04aa82d1991d55c9937c138bdf55b113b0c3a7858fd61a3d1f52bb405fa5` |
| C2C_clahe_grid2x2_clip4 | `f12b89161dee45c1a713fc86d30118f6e43a15c1801c4866902fe8bdd98c8b4a` |
| C3A_gamma_0_7 | `102fdf6f7a7f87b8cf3aa2ca786ce019c2a404a326bdf1c236e5ed9f64f5fc6e` |
| C3B_gamma_1_3 | `ca6fc39ad7ee5c4b75df89f7fbd82e3654bf9dc883b285a8e4c4d0ac86b66e4b` |
| C4A_local_contrast_3x3 | `71cf1718719c3dfb9d7f8164734f2cb12c88ffcbe9b110570a9cb719767b7f42` |
| C4B_local_contrast_5x5 | `27099eb98b2e8f27305eded34695bdc274361344851d04ba49119cf715b48a77` |
| C4C_local_contrast_7x7 | `4bcb2b4f1c9b96b5e887914d3f920c58bfe3f5a7c282924c40ab86e89c5af4bd` |

## Integrity and reuse

| Verification | Expected | Actual | Status |
| --- | --- | --- | --- |
| Algorithm families | 4 | 4 | PASS |
| Independent configurations | 9 | 9 | PASS |
| Train samples per configuration | 13965 | 13965 | PASS |
| Validation samples per configuration | 3005 | 3005 | PASS |
| Unique authorized images | 16970 | 16970 | PASS |
| Transformation coverage | 152730 | 152730 | PASS |
| Independent output hashes | 152730 | 152730 | PASS |
| Stateless fitted artifacts | 0 | 0 | PASS |
| Invalid outputs | 0 | 0 | PASS |
| Experimental test accesses | 0 | 0 | PASS |
| Modified original JPEGs | 0 | 0 | PASS |
| Modified original labels | 0 | 0 | PASS |
| RGB conversions | 0 | 0 | PASS |
| Resizing | 0 | 0 | PASS |
| Augmentation | 0 | 0 | PASS |
| Independent denoising | 0 | 0 | PASS |
| Background correction | 0 | 0 | PASS |
| Generated anomaly masks | 0 | 0 | PASS |
| Model-ready feature extraction | 0 | 0 | PASS |
| Models initialized or trained | 0 | 0 | PASS |
| Previous processed artifacts | Unchanged | 387 unchanged | PASS |
| Normalization fitted states | 18 unchanged | 18 unchanged | PASS |
| Later phases | Locked | 5.4–5.9 and 6–13 locked | PASS |

All 20,000 source JPEG byte hashes were verified administratively, including test files without pixel decoding. Dataset, split, CV, foundation and P0 fingerprints were recomputed using existing canonical DAL algorithms. All seven normalization bundles and 18 states passed compatibility/provenance verification and retained their earlier bytes. The final audit also preserves the old Phase 5.2 recovery evidence.

There are 13 files per contrast bundle: complete/train/validation manifests, operation configuration, numerical validation, diagnostic summary, source fingerprints, test access audit, fit-scope audit, metadata, canonical preprocessing hash, compact comparison payload and completion checksums. Nine bundles contain 117 files and zero fitted-state artifacts. Source identity/labels and little-endian float32 output hashes are recorded per sample. Reuse verifies compatibility, every file checksum, manifest coverage/identity and canonical preprocessing fingerprints. Corrupted or incompatible complete bundles fail closed. Compatible missing files can be recomputed safely.

The repeat full CLI run reused all nine bundles with zero new transformations; the independent C2A CLI reused its single bundle and covered 16,970 images with zero new transformations. All 117 bundle contents and modification timestamps remained unchanged. Single-selection comparison outputs are stored below `contrast_enhancement_comparison/selected/` and preserve the consolidated comparison. Comparison fingerprint: `b5f375a0a5504581c7a485cafced648175c83f46be6bfd5bf22811a369482ac5`.

## Runtime, memory and outputs

| Run | Service/audit seconds | Peak traced MiB |
| --- | --- | --- |
| Initial production | 401.482604 | 312.83202362060547 |
| Full reuse | 195.226677 | 246.77999687194824 |
| Single C2A reuse | 128.85812 | 245.89408588409424 |
| Independent NumPy audit | 331.0193735000212 | 245.91081047058105 |

Memory is Python `tracemalloc` peak, not operating-system RSS. Per-pipeline peaks are process-wide high-water marks so far. Source uint8 arrays are decoded once per invocation; output arrays are released between partitions/pipelines. Only compact copied training plot samples, histogram samples and aggregate diagnostics persist. Timings include integrity/statistics as applicable and depend on filesystem caching; per-pipeline runtimes include repeated numerical verification and diagnostics. No full normalized caches or source JPEG copies were written.

The comparison folder contains the seven requested CSVs, integrity JSON, Markdown comparison report, execution summary and fourteen PNG figures: all variants, all classes, equalization, CLAHE grids, CLAHE limits, gamma values, local windows, low contrast, Hot-Spot/Diode examples, histograms, profiles, quantization/ties, contrast statistics and bright/dark preservation. Image panels use fixed [0,1] or labelled local-z [-3,3] display ranges; display saturation does not clip stored numerical outputs. Native aspect ratio is retained.

Visual review covered the contact sheet of all 14 figures and full-resolution class, histogram and spatial-profile figures. Labels and legends are legible at full size, class/sample identities are present, and comparison scales are explicit. The three C4 histogram and profile panels share the same full theoretical range, while C1–C3 use [0,1]. `Results/phase5_3_implementation/visual_qa.json` records the reviewed file hashes; `figure_contact_sheet.png` provides a compact index, not a substitute for full-resolution figures.

## Created and modified files

Created source, tests and documentation:

- `DAL/Data_Preprocessing/Contrast_Enhancement/clahe.py`
- `DAL/Data_Preprocessing/Contrast_Enhancement/contrast_artifact_repository.py`
- `DAL/Data_Preprocessing/Contrast_Enhancement/contrast_configuration.py`
- `DAL/Data_Preprocessing/Contrast_Enhancement/contrast_information_analysis.py`
- `DAL/Data_Preprocessing/Contrast_Enhancement/contrast_metrics.py`
- `DAL/Data_Preprocessing/Contrast_Enhancement/contrast_reporter.py`
- `DAL/Data_Preprocessing/Contrast_Enhancement/contrast_service.py`
- `DAL/Data_Preprocessing/Contrast_Enhancement/contrast_validator.py`
- `DAL/Data_Preprocessing/Contrast_Enhancement/gamma_correction.py`
- `DAL/Data_Preprocessing/Contrast_Enhancement/histogram_equalization.py`
- `DAL/Data_Preprocessing/Contrast_Enhancement/local_contrast_normalization.py`
- `Documentation/Implementation/Phase_5_3_Contrast_Enhancement_Report.md`
- `Tests/fixtures/phase52_configuration_reference.json`
- `Tests/test_phase5_3_contrast.py`
- `Utilities/contrast_reference.py`
- `Utilities/verify_phase5_3_outputs.py`
- `Visualization/contrast_plots.py`

Modified existing files:

- `Configuration/base_config.yaml`
- `Configuration/preprocessing_pipelines.yaml`
- `Configuration/schema_validator.py`
- `Contracts/feature_contracts.py`
- `DAL/dal_core.py`
- `DAL/Data_Preprocessing/Contrast_Enhancement/__init__.py`
- `DAL/Data_Preprocessing/Pipeline_Management/operation_registry.py`
- `DAL/Data_Preprocessing/Pipeline_Management/pipeline_builder.py`
- `DAL/Data_Preprocessing/Pipeline_Management/pipeline_executor.py`
- `DAL/Data_Preprocessing/preprocessing_core.py`
- `Documentation/Architecture/Directory_Structure.md`
- `Documentation/Architecture/Implementation_Roadmap.md`
- `RUN.py`
- `Tests/test_phase5_1_preprocessing.py`
- `Tests/test_phase5_2_normalization.py`
- `Tests/test_preprocessing_and_features.py`
- `Utilities/phase_guard.py`
- `Visualization/visualization_core.py`

Run evidence and audit utilities are under `Results/phase5_3_implementation/`; production artifacts are restricted to the nine C folders and their comparison folder. Existing normalization operation source files, source data, split/CV assignments and historical reports remain unchanged. No packages were installed.

## Exact commands

```powershell
Set-Location 'A:\first semester 2027\pattern recognition\project'
$ProjectPython = 'C:\Users\seyas\AppData\Local\Programs\Python\Python312\python.exe'
& $ProjectPython -B -m unittest discover -s Tests -v
& $ProjectPython -B RUN.py --mode preprocess-contrast --config Configuration/base_config.yaml
& $ProjectPython -B RUN.py --mode preprocess-contrast --pipeline C2A_clahe_grid2x2_clip2 --config Configuration/base_config.yaml
& $ProjectPython -B -m Utilities.verify_phase5_3_outputs
# Existing commands remain available:
& $ProjectPython -B RUN.py --mode preprocess-normalization --config Configuration/base_config.yaml
& $ProjectPython -B RUN.py --mode preprocess-baseline --config Configuration/base_config.yaml
```

The existing Python 3.12.10 interpreter was checked before use. Both contrast CLI forms were executed on real data with exit 0. The full suite exercises baseline and normalization CLI backward compatibility on isolated fixtures, preserving their real verified bundles.

## Limitations and stopping boundary

These are 960-pixel, quantized, non-radiometric JPEGs; no output has Celsius semantics. Equalization/CLAHE may amplify acquisition noise and JPEG texture; integer LUTs can merge levels. CLAHE is spatially adaptive and can reverse local/global rankings despite monotone tile LUTs. Gamma changes brightness and compresses one end of the intensity scale. Local normalization may amplify small fluctuations and remove module-wide brightness cues; epsilon prevents division failure but does not validate a fault pattern. Unit-scale diagnostics and training examples cannot establish classification benefit or physical-source independence. Image-level labels provide no lesion localization ground truth. Existing grouping controls canonical image-similarity leakage but does not supply missing farm/flight/module provenance.

Remaining Phase 5.3 blockers: **none**. Recommended next scope, only after explicit researcher authorization: Phase 5.4 independent noise-reduction operators with prespecified gentle native-resolution settings, impulse/edge-preservation tests and separate descriptive comparisons under the existing guards. Do not activate combined pipelines, feature extraction, predictive evaluation or models as part of that recommendation. Work stops at Phase 5.3.
