# Phase 5.5 — Independent Background Correction

Status: **COMPLETE_AND_VERIFIED**. Date: 2026-12-07 (Asia/Amman). Six independent configurations in five algorithm families completed 101,820 transformations over 16,970 authorized images. Stage-specific tests: 28/28; regression guard/math tests: 39/39; both actual exit 0. All 115 previous methods remain. The final full repository suite is reserved for Phase 5.9 after the remaining authorized stages.

## Architecture and immutable prerequisites

Execution remains RUN.py → DALCore → PreprocessingCore → BackgroundService. The existing native input/output validators, partition-aware loader, TestSetLock, FitScopeGuard, operation registry and operation-polymorphic partition executor are reused. The checksum-last stateless repository is adapted to add an explicit background diagnostic summary and outer checksum marker, giving 15 files per bundle. Original P0/N/C/D implementations, shared executor/builder and old configuration definitions remain unchanged. Per-image plane estimation is stateless at dataset level. No source JPEGs or full transformed array collections are persisted.

Initial audit preserved 448 source/documentation files, 730 processed artifacts and 122 evidence files. All 256 Phase 5.4 delivery hashes matched before modification. Original archive, annotations, all 20,000 JPEG byte hashes, original manifest, cleaned dataset, split, CV and P0 identities were recomputed; all seven normalization bundles, 18 fitted states, nine contrast bundles and eight denoising bundles were verified. Test image bytes are hashed administratively without experimental decoding.

## Definitions and prespecified parameters

- B1A: 9×9 normalized separable Gaussian, sigma 2 pixels; signed residual x−background.
- B1B: 15×15 normalized separable Gaussian, sigma 3 pixels; signed residual. Finite coefficients exp(−k²/(2σ²))/sum are recorded exactly in each background diagnostic summary.
- B2: reflected 9×9 median, the 41st sorted sample; signed floating subtraction. Integer-valued background is inherent to the order statistic.
- B3: white top-hat x−opening(x), using a full flat centered 7×7 square (49 active positions).
- B4: black top-hat closing(x)−x, using the same footprint. Its positive values represent relative dark evidence. Signed-equivalent diagnostics use −output for this arm, preserving the meaning of bright/dark comparisons.
- B5: independent first-order plane per image, a*x+b*y+c, fitted using numpy.linalg.lstsq on centered [-1,1] coordinates. No dataset or validation population contributes to a fit. Signed residuals retain extrapolated/background differences without clipping.

All neighborhood primitives use edge-inclusive half-sample reflection: OpenCV BORDER_REFLECT, SciPy reflect and NumPy symmetric. Morphology applies this extension at both erosion and dilation. Plane fitting uses the entire finite image and no boundary extrapolation. Float64 calculations precede one float32 output cast. No residual is automatically normalized or clipped; no division by 255 is introduced. Native arrays remain (40,24), one channel, original labels and identity.

The 15×15 Gaussian spans much of the native width and the 7×7 morphology footprint is large relative to tiny patterns. These prescribed settings are retained as experimental alternatives; their loss of broad or opposite-polarity information is measured rather than hidden. Background estimates are intensity surfaces, not physical temperature maps.

References: [OpenCV filtering and morphology](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html), [SciPy grayscale opening](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.grey_opening.html), [NumPy least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html). Installed versions are retained from the initial audit; behavior is checked against explicit independent calculations.

## Real development population

| Pipeline | Train | Validation | Range DN | Residual mean | Residual std | Edge retention | Fine-detail retention | Broad-profile retention | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1A_gaussian_k9_sigma2_v1 | 13965 | 3005 | [-123.033302, 108.989197] | -0.000000 | 5.887106 | 0.642131 | 0.889106 | 0.293427 | 65.832505 |
| B1B_gaussian_k15_sigma3_v1 | 13965 | 3005 | [-152.549667, 129.425262] | 0.000000 | 8.534660 | 0.768284 | 0.957666 | 0.428367 | 76.968506 |
| B2_median_k9_v1 | 13965 | 3005 | [-193.0, 153.0] | -1.300036 | 8.632186 | 0.773318 | 1.052200 | 0.432234 | 113.586391 |
| B3_white_tophat_square7_v1 | 13965 | 3005 | [0.0, 168.0] | 2.807685 | 4.497635 | 0.370157 | 0.553267 | 0.195191 | 86.615027 |
| B4_black_tophat_square7_v1 | 13965 | 3005 | [-0.0, 238.0] | 6.630441 | 11.199668 | 0.699119 | 0.984711 | 0.587529 | 67.492493 |
| B5_plane_first_order_v1 | 13965 | 3005 | [-188.014267, 194.341736] | -0.000000 | 16.552436 | 0.981817 | 1.002689 | 0.859620 | 72.139804 |

Ranges include training and validation; descriptive metrics average per-image training measurements only. Negative values are valid. Background diagnostics reconstruct background from input minus signed float32 output, with output quantization acknowledged. Fine detail uses residual-to-local-mean energy; broad-profile retention compares centered row/column mean energy. Bright/dark contrast is evaluated at original intensity extrema. These are not localization labels, temperature estimates or evidence of classification improvement.

## Synthetic validation and attenuation

Thirteen deterministic native fixtures cover constants, exact planar gradients, low-frequency variation, bright/dark impulses, 2×2 regions, thin lines, broad regions, separated regions and border patterns. Known backgrounds and constructed signals stay isolated from all dataset manifests. Floating fixture construction rounds to the native uint8 representation; no clipping is necessary. Six arms produce 78 separate synthetic outputs.

| Pipeline | Fixture | Background RMSE DN | Residual RMSE DN | Bright retention | Dark retention |
| --- | --- | --- | --- | --- | --- |
| B1A_gaussian_k9_sigma2_v1 | constant | 0.000000 | 0.000000 | undefined | undefined |
| B1A_gaussian_k9_sigma2_v1 | small_bright | 1.107134 | 1.107134 | 0.852285 | undefined |
| B1A_gaussian_k9_sigma2_v1 | small_dark | 1.107134 | 1.107134 | undefined | 0.852285 |
| B1A_gaussian_k9_sigma2_v1 | large_bright | 33.811510 | 33.811510 | 0.147923 | undefined |
| B1A_gaussian_k9_sigma2_v1 | large_dark | 33.811510 | 33.811510 | undefined | 0.147923 |
| B1B_gaussian_k15_sigma3_v1 | constant | 0.000000 | 0.000000 | undefined | undefined |
| B1B_gaussian_k15_sigma3_v1 | small_bright | 0.735523 | 0.735523 | 0.931396 | undefined |
| B1B_gaussian_k15_sigma3_v1 | small_dark | 0.735523 | 0.735523 | undefined | 0.931396 |
| B1B_gaussian_k15_sigma3_v1 | large_bright | 31.586470 | 31.586470 | 0.225470 | undefined |
| B1B_gaussian_k15_sigma3_v1 | large_dark | 31.586470 | 31.586470 | undefined | 0.225470 |
| B2_median_k9_v1 | constant | 0.000000 | 0.000000 | undefined | undefined |
| B2_median_k9_v1 | small_bright | 0.000000 | 0.000000 | 1.000000 | undefined |
| B2_median_k9_v1 | small_dark | 0.000000 | 0.000000 | undefined | 1.000000 |
| B2_median_k9_v1 | large_bright | 36.331804 | 36.331804 | 0.083333 | undefined |
| B2_median_k9_v1 | large_dark | 36.331804 | 36.331804 | undefined | 0.083333 |
| B3_white_tophat_square7_v1 | constant | 0.000000 | 0.000000 | undefined | undefined |
| B3_white_tophat_square7_v1 | small_bright | 0.000000 | 0.000000 | 1.000000 | undefined |
| B3_white_tophat_square7_v1 | small_dark | 3.872983 | 0.000000 | undefined | -0.000000 |
| B3_white_tophat_square7_v1 | large_bright | 37.947332 | 37.947332 | 0.000000 | undefined |
| B3_white_tophat_square7_v1 | large_dark | 37.947332 | 0.000000 | undefined | -0.000000 |
| B4_black_tophat_square7_v1 | constant | 0.000000 | 0.000000 | undefined | undefined |
| B4_black_tophat_square7_v1 | small_bright | 3.872983 | 0.000000 | 0.000000 | undefined |
| B4_black_tophat_square7_v1 | small_dark | 0.000000 | 0.000000 | undefined | 1.000000 |
| B4_black_tophat_square7_v1 | large_bright | 37.947332 | 0.000000 | 0.000000 | undefined |
| B4_black_tophat_square7_v1 | large_dark | 37.947332 | 37.947332 | undefined | -0.000000 |
| B5_plane_first_order_v1 | constant | 0.000000 | 0.000000 | undefined | undefined |
| B5_plane_first_order_v1 | small_bright | 0.250000 | 0.250000 | 0.995833 | undefined |
| B5_plane_first_order_v1 | small_dark | 0.250000 | 0.250000 | undefined | 0.995833 |
| B5_plane_first_order_v1 | large_bright | 24.000000 | 24.000000 | 0.600000 | undefined |
| B5_plane_first_order_v1 | large_dark | 24.000000 | 24.000000 | undefined | 0.600000 |

Synthetic residual error uses the signed constructed signal for subtraction, its positive part for white top-hat and its negative magnitude for black top-hat. Reconstruction uses input=background+sign*output. Maximum independent-background reconstruction discrepancy was 7.62889831663e-06 DN. The controls demonstrate that a broad rectangular bright region can disappear under opening-based top-hat while a small region remains. Polarity-specific top-hats suppress the opposite signal direction. Raw alternatives remain necessary; no predictive winner is selected.

## All twelve classes

| Pipeline | Class | Training images | Background std DN | Residual std DN | Edge retention |
| --- | --- | --- | --- | --- | --- |
| B1A_gaussian_k9_sigma2_v1 | Cell | 1309 | 15.644297 | 6.451313 | 0.658826 |
| B1A_gaussian_k9_sigma2_v1 | Cell-Multi | 898 | 17.597349 | 7.513270 | 0.659223 |
| B1A_gaussian_k9_sigma2_v1 | Cracking | 654 | 22.708976 | 8.615702 | 0.607601 |
| B1A_gaussian_k9_sigma2_v1 | Diode | 1045 | 17.408728 | 6.827674 | 0.619987 |
| B1A_gaussian_k9_sigma2_v1 | Diode-Multi | 123 | 19.041928 | 8.048018 | 0.620865 |
| B1A_gaussian_k9_sigma2_v1 | Hot-Spot | 174 | 14.455770 | 5.049585 | 0.668585 |
| B1A_gaussian_k9_sigma2_v1 | Hot-Spot-Multi | 172 | 21.189556 | 5.980374 | 0.619917 |
| B1A_gaussian_k9_sigma2_v1 | No-Anomaly | 7001 | 13.752940 | 4.921438 | 0.644013 |
| B1A_gaussian_k9_sigma2_v1 | Offline-Module | 573 | 19.498893 | 7.057014 | 0.624935 |
| B1A_gaussian_k9_sigma2_v1 | Shadowing | 729 | 14.484158 | 4.515900 | 0.637076 |
| B1A_gaussian_k9_sigma2_v1 | Soiling | 143 | 18.917831 | 6.645967 | 0.654420 |
| B1A_gaussian_k9_sigma2_v1 | Vegetation | 1144 | 18.032178 | 7.529615 | 0.649956 |
| B1B_gaussian_k15_sigma3_v1 | Cell | 1309 | 13.438807 | 9.228335 | 0.784103 |
| B1B_gaussian_k15_sigma3_v1 | Cell-Multi | 898 | 15.003979 | 10.741620 | 0.786481 |
| B1B_gaussian_k15_sigma3_v1 | Cracking | 654 | 19.335598 | 12.877025 | 0.752542 |
| B1B_gaussian_k15_sigma3_v1 | Diode | 1045 | 15.029796 | 10.056798 | 0.769822 |
| B1B_gaussian_k15_sigma3_v1 | Diode-Multi | 123 | 16.112610 | 11.691023 | 0.767446 |
| B1B_gaussian_k15_sigma3_v1 | Hot-Spot | 174 | 12.859695 | 7.109725 | 0.775326 |
| B1B_gaussian_k15_sigma3_v1 | Hot-Spot-Multi | 172 | 19.159692 | 8.760538 | 0.743631 |
| B1B_gaussian_k15_sigma3_v1 | No-Anomaly | 7001 | 11.997496 | 7.131570 | 0.764606 |
| B1B_gaussian_k15_sigma3_v1 | Offline-Module | 573 | 16.891607 | 10.317787 | 0.751832 |
| B1B_gaussian_k15_sigma3_v1 | Shadowing | 729 | 13.045185 | 6.461273 | 0.756617 |
| B1B_gaussian_k15_sigma3_v1 | Soiling | 143 | 16.578658 | 9.741290 | 0.779543 |
| B1B_gaussian_k15_sigma3_v1 | Vegetation | 1144 | 15.418110 | 10.842960 | 0.782993 |
| B2_median_k9_v1 | Cell | 1309 | 13.358657 | 9.611522 | 0.793637 |
| B2_median_k9_v1 | Cell-Multi | 898 | 15.016423 | 11.278770 | 0.801850 |
| B2_median_k9_v1 | Cracking | 654 | 19.521369 | 13.067995 | 0.756080 |
| B2_median_k9_v1 | Diode | 1045 | 15.889444 | 9.901845 | 0.755234 |
| B2_median_k9_v1 | Diode-Multi | 123 | 17.499828 | 11.843290 | 0.766251 |
| B2_median_k9_v1 | Hot-Spot | 174 | 12.944453 | 7.545958 | 0.799242 |
| B2_median_k9_v1 | Hot-Spot-Multi | 172 | 19.979842 | 8.695233 | 0.749336 |
| B2_median_k9_v1 | No-Anomaly | 7001 | 12.438268 | 7.139555 | 0.769142 |
| B2_median_k9_v1 | Offline-Module | 573 | 17.732951 | 10.271193 | 0.750205 |
| B2_median_k9_v1 | Shadowing | 729 | 13.462772 | 6.585630 | 0.778337 |
| B2_median_k9_v1 | Soiling | 143 | 16.354139 | 10.123308 | 0.792168 |
| B2_median_k9_v1 | Vegetation | 1144 | 15.756077 | 10.980321 | 0.786048 |
| B3_white_tophat_square7_v1 | Cell | 1309 | 17.336628 | 5.639362 | 0.388976 |
| B3_white_tophat_square7_v1 | Cell-Multi | 898 | 18.675952 | 7.278466 | 0.429321 |
| B3_white_tophat_square7_v1 | Cracking | 654 | 22.162302 | 10.586546 | 0.450878 |
| B3_white_tophat_square7_v1 | Diode | 1045 | 18.735956 | 5.397823 | 0.376973 |
| B3_white_tophat_square7_v1 | Diode-Multi | 123 | 21.550134 | 5.306250 | 0.350033 |
| B3_white_tophat_square7_v1 | Hot-Spot | 174 | 16.359319 | 3.297622 | 0.367554 |
| B3_white_tophat_square7_v1 | Hot-Spot-Multi | 172 | 23.246984 | 5.418017 | 0.404415 |
| B3_white_tophat_square7_v1 | No-Anomaly | 7001 | 15.941453 | 2.856953 | 0.344615 |
| B3_white_tophat_square7_v1 | Offline-Module | 573 | 23.078308 | 3.464871 | 0.289336 |
| B3_white_tophat_square7_v1 | Shadowing | 729 | 15.404986 | 4.380075 | 0.448141 |
| B3_white_tophat_square7_v1 | Soiling | 143 | 18.524335 | 8.365402 | 0.463694 |
| B3_white_tophat_square7_v1 | Vegetation | 1144 | 20.488594 | 6.811698 | 0.382623 |
| B4_black_tophat_square7_v1 | Cell | 1309 | 13.031048 | 11.917892 | 0.696654 |
| B4_black_tophat_square7_v1 | Cell-Multi | 898 | 15.675580 | 13.469668 | 0.678812 |
| B4_black_tophat_square7_v1 | Cracking | 654 | 22.240319 | 15.058669 | 0.614995 |
| B4_black_tophat_square7_v1 | Diode | 1045 | 14.576881 | 13.517663 | 0.693054 |
| B4_black_tophat_square7_v1 | Diode-Multi | 123 | 15.211919 | 15.777582 | 0.725980 |
| B4_black_tophat_square7_v1 | Hot-Spot | 174 | 11.841556 | 9.437219 | 0.702485 |
| B4_black_tophat_square7_v1 | Hot-Spot-Multi | 172 | 18.812856 | 10.386749 | 0.621760 |
| B4_black_tophat_square7_v1 | No-Anomaly | 7001 | 10.398732 | 9.661477 | 0.716094 |
| B4_black_tophat_square7_v1 | Offline-Module | 573 | 14.303560 | 14.309880 | 0.728657 |
| B4_black_tophat_square7_v1 | Shadowing | 729 | 13.401319 | 7.796094 | 0.637276 |
| B4_black_tophat_square7_v1 | Soiling | 143 | 18.803174 | 10.957824 | 0.645871 |
| B4_black_tophat_square7_v1 | Vegetation | 1144 | 15.073793 | 14.225204 | 0.707138 |
| B5_plane_first_order_v1 | Cell | 1309 | 8.265588 | 16.966818 | 0.985604 |
| B5_plane_first_order_v1 | Cell-Multi | 898 | 8.696130 | 19.606959 | 0.986733 |
| B5_plane_first_order_v1 | Cracking | 654 | 10.388875 | 25.244519 | 0.989959 |
| B5_plane_first_order_v1 | Diode | 1045 | 10.553673 | 17.928941 | 0.964868 |
| B5_plane_first_order_v1 | Diode-Multi | 123 | 9.915484 | 21.085511 | 0.982397 |
| B5_plane_first_order_v1 | Hot-Spot | 174 | 7.568364 | 14.782336 | 0.982713 |
| B5_plane_first_order_v1 | Hot-Spot-Multi | 172 | 11.303009 | 20.673591 | 0.988916 |
| B5_plane_first_order_v1 | No-Anomaly | 7001 | 7.155422 | 14.359626 | 0.982321 |
| B5_plane_first_order_v1 | Offline-Module | 573 | 9.612235 | 20.756242 | 0.983951 |
| B5_plane_first_order_v1 | Shadowing | 729 | 9.637393 | 12.765731 | 0.961994 |
| B5_plane_first_order_v1 | Soiling | 143 | 10.318656 | 19.551923 | 0.987106 |
| B5_plane_first_order_v1 | Vegetation | 1144 | 9.066244 | 19.968339 | 0.991001 |

Class-wise differences describe processing behavior only. All images remain eligible and all labels stay unchanged; no feature vectors, masks, new ground truth or classifiers are generated by this phase.

## Independent verification and reuse

Earlier failed test attempts are retained in the evidence directory. One analytical impulse assertion needed an explicit float32 cast, repair verification incorrectly required runtime-bearing checksum bytes to remain identical, and two historical tests still expected newly authorized phases to be locked. The final assertions check the declared dtype, identical repaired output manifests and canonical identity, valid current checksums, rejection of unsupported legacy operations, and explicit Phase 6+ locks. Background algorithms were not changed to accommodate these test corrections.

| Pipeline | Independent exact hashes | Tolerance-only outputs | Max error DN |
| --- | --- | --- | --- |
| B1A_gaussian_k9_sigma2_v1 | 16941 | 29 | 2.384185791015625e-07 |
| B1B_gaussian_k15_sigma3_v1 | 16912 | 58 | 1.9073486328125e-06 |
| B2_median_k9_v1 | 16970 | 0 | 0.0 |
| B3_white_tophat_square7_v1 | 16970 | 0 | 0.0 |
| B4_black_tophat_square7_v1 | 16970 | 0 | 0.0 |
| B5_plane_first_order_v1 | 16957 | 13 | 2.384185791015625e-07 |

All 101,820 persisted hashes were reproduced independently of bundle loading. Separate mathematical references use explicit reflected 2D Gaussian windows, sorted 81-sample medians, explicit min/max opening and closing, and an analytic centered-grid plane projection instead of the production least-squares solver. Exact reference hashes and tolerance-only agreements are reported separately. Maximum output discrepancy: 1.90734863281e-06 DN; absolute tolerance 3.1e-5 DN, relative tolerance zero. Every production output passed exact repetition and input immutability checks.

Full verified reuse performed zero new real or synthetic transformations and zero native pixel decodes, using stored diagnostic payloads. All 90 bundle file hashes and timestamps remained unchanged. Corruption/incompatible identities are rejected before decoding; compatible missing completion markers are repairable. Standalone CLI reuse was also verified on the isolated dataset fixture.

## Runtime and memory

Initial service: 811.647 s; peak 312.934 MiB. Independent audit: 577.874 s; peak 245.937 MiB. Full reuse: 262.337 s. Measurements use Python tracemalloc, not process RSS. Production includes prerequisite verification, exact repeats, diagnostics and figures. Native batches are released between arms; no resized arrays or full image caches are created.

## Artifacts and acceptance

Six immutable bundles, four comparison CSVs, synthetic and integrity JSONs, five reviewed scientific figures, captured commands, independent audit, reuse evidence and final acceptance are stored under dataset/processed/preprocessing/clean_19972/ and Results/phase5_5_implementation/. The source modification inventory and complete final delivery inventory are maintained under Results/phase5_complete/ as the authorized sequence progresses. Historical reports are preserved.

Actual production, reference verification and reuse commands all exited 0. Zero invalid outputs, source/label modifications, experimental test decodes, dataset fits, augmentation, RGB conversion, resizing, feature extraction or initialized/trained models occurred. All earlier 25 pipelines and 18 fitted states remain unchanged. Full numerical acceptance passed before Phase 5.6 begins.

```powershell
$ProjectPython = 'C:\Users\seyas\AppData\Local\Programs\Python\Python312\python.exe'
& $ProjectPython -B RUN.py --mode preprocess-background --config Configuration/base_config.yaml
& $ProjectPython -B -m Utilities.verify_phase5_5_outputs
& $ProjectPython -B RUN.py --mode preprocess-background --config Configuration/base_config.yaml
```

## Limitations and handoff

Real grayscale JPEGs have no paired clean backgrounds; DN values are not temperatures. Broad illumination and module-wide fault information cannot be reliably distinguished. Removing slowly varying intensity may remove discriminative structure. Native images contain only 960 pixels; synthetic signals do not establish acquisition realism or predictive benefit. Similarity-aware grouping does not certify farm/flight independence, and acquisition includes UAV and manned aircraft. No classification model has been initialized or trained.

Remaining Phase 5.5 blockers: none. Phase 5.6 may now implement unverified candidate-region representations under the user's authorization. Phase 6 and all later stages remain locked.
