# Phase 5.6 — Relative Candidate-Region Extraction

Status: **COMPLETE_AND_VERIFIED**. Date: 2026-12-08 (Asia/Amman). Seven independent mask configurations implement six requested method groups. Actual coverage is **118,790 native boolean masks**, with **237,580 separately checked component-label representations** (4- and 8-connectivity). Every arm processed 13,965 training and 3,005 validation images. All 27 phase tests passed with exit 0. Production, reuse and persisted-output audit also exited 0.

## Representation and scientific scope

These are relative-intensity candidates, not segmentation ground truth, lesions, verified faults, pseudo-labels or classifications. Normal images remain normal according to their unchanged original labels. The full original native image stays available; no crop, image rejection, top-K selection, minimum-area filter, augmentation, learned segmentation or model-generated annotation is introduced. Every output is a separate boolean (40,24) mask with explicit candidate semantics, never a physical intensity image. All original images remain eligible even when a mask is empty.

RUN.py → DALCore → the existing PreprocessingCore → CandidateService preserves the authoritative architecture. Existing source guards and partition loader verify all original data and 31 earlier bundles before decoding. The new representation-aware repository adapts the existing atomic JSON/text writers, CSV writer, checksum-last persistence and ndarray payload serialization. A separate schema is necessary because the frozen contrast repository requires native float32 intensity outputs. No old repository or algorithm was changed.

## Prespecified independent definitions

- R1: pixels strictly greater than per-image P95, using the linear percentile convention.
- R2: pixels strictly less than per-image P5. Equality is excluded in both arms; ties can produce fewer than 5% candidates or an empty mask. All constant images produce empty masks.
- R3: positive deviation from the verified reflected 9×9 median background, strictly greater than max(3 DN, 0.10×absolute background).
- R4: negative deviation magnitude from that same background with the same criterion. Neither local arm uses population-fitted parameters.
- R5: exploratory high-intensity Otsu partition x>t. Integer histogram sums and exact rational cross-products maximize between-class variance; the smallest maximizing threshold wins. Constant images return an empty mask. A high-intensity partition is not assumed to be a fault.
- R6B: verified 7×7 full-square white top-hat residual >3 DN.
- R6D: verified 7×7 full-square black top-hat residual >3 DN. Bright and dark mask outputs are counted separately.

Parameters were recorded before production in prespecified_design.json. They are controlled alternatives, not tuned optima. Relative thresholds refer to non-radiometric JPEG DN values, not temperature. Median-background and morphology boundary behavior is inherited from accepted Phase 5.5.

The percentile definition follows [NumPy's linear-percentile convention](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html). The exploratory partition follows the [Otsu thresholding objective](https://docs.opencv.org/4.13.0/d7/d4d/tutorial_py_thresholding.html), with the exact tie and constant policies explicitly implemented here.

## Connected components and retained references

Four-connectivity connects orthogonal neighbors; eight-connectivity also connects diagonals. Production uses [SciPy labeling with explicit centrosymmetric structures](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html). IDs start at 1 and follow the first raster-order member. Background is 0. uint16 label arrays are adequate for at most 960 native pixels. All components, including single pixels, remain available. Administrative component records expose ID, pixel count, exclusive bounding extent and component mask only; no later region-feature pipeline is called.

Each full mask has a lossless 120-byte row-major little-bit-order hex reference in its manifest. Connectivity, canonical ID rules and label hashes reproduce every component mask without persisting duplicate arrays. The 4- and 8-connected label hashes and counts are recorded separately. All identities, original labels, pixel/file hashes and representation conventions remain bound to the pipeline fingerprint.

An independent [OpenCV SAUF labeling implementation](https://docs.opencv.org/4.13.0/d3/dc0/group__imgproc__shape.html) checks every production component array. A separate queue-based flood fill verifies both implementations on known fixtures and random sparse/dense masks. The checkerboard control retains 480 one-pixel components under four-connectivity and one connected component under eight-connectivity.

## Real training diagnostics

| Pipeline | Polarity | Train mean coverage | Empty fraction | Mean components 4 / 8 | Retained 1–4 px components | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| R1_bright_p95_v1 | bright | 0.041732 | 0.001719 | 2.7177 / 2.5754 | 13279 | 76.749 |
| R2_dark_p5_v1 | dark | 0.047277 | 0.000072 | 3.6027 / 3.5874 | 19919 | 75.618 |
| R3_positive_local_median9_v1 | bright | 0.015920 | 0.313355 | 1.9724 / 1.8993 | 13786 | 139.481 |
| R4_negative_local_median9_v1 | dark | 0.064192 | 0.054493 | 4.8500 / 4.8255 | 32586 | 137.124 |
| R5_otsu_high_partition_v1 | high_intensity_partition | 0.680663 | 0.000000 | 1.3415 / 1.3172 | 2396 | 143.440 |
| R6B_white_tophat_candidates_v1 | bright | 0.231269 | 0.004296 | 11.6539 / 10.8102 | 80734 | 99.411 |
| R6D_black_tophat_candidates_v1 | dark | 0.349215 | 0.000000 | 6.1015 / 5.6215 | 40710 | 100.221 |

Coverage, empty frequency and component counts describe algorithm behavior only. The full training administrative record table and all-class aggregates are saved separately. No real-image IoU, Dice, detection precision or localization accuracy is calculated. Large tied bright/dark regions may disappear under strict percentile selection, and local/morphological methods can suppress broad structures; empty masks therefore do not establish absence of faults.

## Synthetic controls

Nineteen isolated fixtures cover three constant values, bright and dark single pixels, adjacent pairs, diagonal pairs, separated pairs, 2×2 regions, border patterns, thin lines and broad tied regions. They generate 133 mask outputs and 266 component-label outputs. Every mask matches its independent reference exactly. Synthetic overlap is calculated only against each fixture's constructed region, and is descriptive even for opposite-polarity methods or the Otsu high-intensity partition.

| Pipeline | Fixture | Candidate pixels | 4 / 8 components | Synthetic constructed-region IoU |
| --- | --- | --- | --- | --- |
| R1_bright_p95_v1 | constant_120 | 0 | 0 / 0 | 1.0 |
| R1_bright_p95_v1 | bright_single | 1 | 1 / 1 | 1.0 |
| R1_bright_p95_v1 | bright_broad_tied | 0 | 0 / 0 | 0.0 |
| R1_bright_p95_v1 | dark_single | 0 | 0 / 0 | 0.0 |
| R1_bright_p95_v1 | dark_broad_tied | 0 | 0 / 0 | 0.0 |
| R2_dark_p5_v1 | constant_120 | 0 | 0 / 0 | 1.0 |
| R2_dark_p5_v1 | bright_single | 0 | 0 / 0 | 0.0 |
| R2_dark_p5_v1 | bright_broad_tied | 0 | 0 / 0 | 0.0 |
| R2_dark_p5_v1 | dark_single | 1 | 1 / 1 | 1.0 |
| R2_dark_p5_v1 | dark_broad_tied | 0 | 0 / 0 | 0.0 |
| R3_positive_local_median9_v1 | constant_120 | 0 | 0 / 0 | 1.0 |
| R3_positive_local_median9_v1 | bright_single | 1 | 1 / 1 | 1.0 |
| R3_positive_local_median9_v1 | bright_broad_tied | 32 | 4 / 4 | 0.08333333333333333 |
| R3_positive_local_median9_v1 | dark_single | 0 | 0 / 0 | 0.0 |
| R3_positive_local_median9_v1 | dark_broad_tied | 0 | 0 / 0 | 0.0 |
| R4_negative_local_median9_v1 | constant_120 | 0 | 0 / 0 | 1.0 |
| R4_negative_local_median9_v1 | bright_single | 0 | 0 / 0 | 0.0 |
| R4_negative_local_median9_v1 | bright_broad_tied | 0 | 0 / 0 | 0.0 |
| R4_negative_local_median9_v1 | dark_single | 1 | 1 / 1 | 1.0 |
| R4_negative_local_median9_v1 | dark_broad_tied | 32 | 4 / 4 | 0.08333333333333333 |
| R5_otsu_high_partition_v1 | constant_120 | 0 | 0 / 0 | 1.0 |
| R5_otsu_high_partition_v1 | bright_single | 1 | 1 / 1 | 1.0 |
| R5_otsu_high_partition_v1 | bright_broad_tied | 384 | 1 / 1 | 1.0 |
| R5_otsu_high_partition_v1 | dark_single | 959 | 1 / 1 | 0.0 |
| R5_otsu_high_partition_v1 | dark_broad_tied | 576 | 1 / 1 | 0.0 |
| R6B_white_tophat_candidates_v1 | constant_120 | 0 | 0 / 0 | 1.0 |
| R6B_white_tophat_candidates_v1 | bright_single | 1 | 1 / 1 | 1.0 |
| R6B_white_tophat_candidates_v1 | bright_broad_tied | 0 | 0 / 0 | 0.0 |
| R6B_white_tophat_candidates_v1 | dark_single | 0 | 0 / 0 | 0.0 |
| R6B_white_tophat_candidates_v1 | dark_broad_tied | 0 | 0 / 0 | 0.0 |
| R6D_black_tophat_candidates_v1 | constant_120 | 0 | 0 / 0 | 1.0 |
| R6D_black_tophat_candidates_v1 | bright_single | 0 | 0 / 0 | 0.0 |
| R6D_black_tophat_candidates_v1 | bright_broad_tied | 0 | 0 / 0 | 0.0 |
| R6D_black_tophat_candidates_v1 | dark_single | 1 | 1 / 1 | 1.0 |
| R6D_black_tophat_candidates_v1 | dark_broad_tied | 0 | 0 / 0 | 0.0 |

No synthetic sample is included in any training, validation or test manifest. All tiny-structure and threshold-equality controls passed.

## All twelve training classes

| Pipeline | Class | Training images | Mean coverage | Empty fraction | Mean 8-connected count |
| --- | --- | --- | --- | --- | --- |
| R1_bright_p95_v1 | Cell | 1309 | 0.044218 | 0.000000 | 2.472116 |
| R1_bright_p95_v1 | Cell-Multi | 898 | 0.046297 | 0.001114 | 2.324053 |
| R1_bright_p95_v1 | Cracking | 654 | 0.047359 | 0.001529 | 2.258410 |
| R1_bright_p95_v1 | Diode | 1045 | 0.043938 | 0.000957 | 2.495694 |
| R1_bright_p95_v1 | Diode-Multi | 123 | 0.041861 | 0.016260 | 3.065041 |
| R1_bright_p95_v1 | Hot-Spot | 174 | 0.041254 | 0.005747 | 2.471264 |
| R1_bright_p95_v1 | Hot-Spot-Multi | 172 | 0.041655 | 0.011628 | 2.482558 |
| R1_bright_p95_v1 | No-Anomaly | 7001 | 0.039454 | 0.001714 | 2.664334 |
| R1_bright_p95_v1 | Offline-Module | 573 | 0.040231 | 0.003490 | 3.024433 |
| R1_bright_p95_v1 | Shadowing | 729 | 0.041850 | 0.001372 | 2.528121 |
| R1_bright_p95_v1 | Soiling | 143 | 0.046314 | 0.000000 | 2.041958 |
| R1_bright_p95_v1 | Vegetation | 1144 | 0.044193 | 0.000874 | 2.449301 |
| R2_dark_p5_v1 | Cell | 1309 | 0.047469 | 0.000000 | 3.669213 |
| R2_dark_p5_v1 | Cell-Multi | 898 | 0.047497 | 0.000000 | 3.804009 |
| R2_dark_p5_v1 | Cracking | 654 | 0.047781 | 0.000000 | 4.047401 |
| R2_dark_p5_v1 | Diode | 1045 | 0.047713 | 0.000000 | 3.661244 |
| R2_dark_p5_v1 | Diode-Multi | 123 | 0.047874 | 0.000000 | 4.032520 |
| R2_dark_p5_v1 | Hot-Spot | 174 | 0.047623 | 0.000000 | 3.477011 |
| R2_dark_p5_v1 | Hot-Spot-Multi | 172 | 0.047771 | 0.000000 | 3.668605 |
| R2_dark_p5_v1 | No-Anomaly | 7001 | 0.047043 | 0.000000 | 3.526782 |
| R2_dark_p5_v1 | Offline-Module | 573 | 0.047946 | 0.000000 | 3.996510 |
| R2_dark_p5_v1 | Shadowing | 729 | 0.045402 | 0.001372 | 3.244170 |
| R2_dark_p5_v1 | Soiling | 143 | 0.047611 | 0.000000 | 3.699301 |
| R2_dark_p5_v1 | Vegetation | 1144 | 0.048255 | 0.000000 | 3.320804 |
| R3_positive_local_median9_v1 | Cell | 1309 | 0.021537 | 0.070283 | 2.268908 |
| R3_positive_local_median9_v1 | Cell-Multi | 898 | 0.032337 | 0.045657 | 2.835189 |
| R3_positive_local_median9_v1 | Cracking | 654 | 0.060673 | 0.035168 | 3.998471 |
| R3_positive_local_median9_v1 | Diode | 1045 | 0.014392 | 0.220096 | 2.126316 |
| R3_positive_local_median9_v1 | Diode-Multi | 123 | 0.024864 | 0.138211 | 3.024390 |
| R3_positive_local_median9_v1 | Hot-Spot | 174 | 0.004364 | 0.494253 | 0.885057 |
| R3_positive_local_median9_v1 | Hot-Spot-Multi | 172 | 0.016206 | 0.313953 | 1.656977 |
| R3_positive_local_median9_v1 | No-Anomaly | 7001 | 0.007528 | 0.463505 | 1.460648 |
| R3_positive_local_median9_v1 | Offline-Module | 573 | 0.011716 | 0.303665 | 1.821990 |
| R3_positive_local_median9_v1 | Shadowing | 729 | 0.017765 | 0.401920 | 1.809328 |
| R3_positive_local_median9_v1 | Soiling | 143 | 0.031068 | 0.097902 | 2.020979 |
| R3_positive_local_median9_v1 | Vegetation | 1144 | 0.023568 | 0.093531 | 2.169580 |
| R4_negative_local_median9_v1 | Cell | 1309 | 0.069280 | 0.039725 | 4.973262 |
| R4_negative_local_median9_v1 | Cell-Multi | 898 | 0.072998 | 0.040089 | 5.097996 |
| R4_negative_local_median9_v1 | Cracking | 654 | 0.082543 | 0.004587 | 6.418960 |
| R4_negative_local_median9_v1 | Diode | 1045 | 0.078795 | 0.020096 | 5.056459 |
| R4_negative_local_median9_v1 | Diode-Multi | 123 | 0.096909 | 0.000000 | 5.195122 |
| R4_negative_local_median9_v1 | Hot-Spot | 174 | 0.052568 | 0.074713 | 3.965517 |
| R4_negative_local_median9_v1 | Hot-Spot-Multi | 172 | 0.050890 | 0.029070 | 4.482558 |
| R4_negative_local_median9_v1 | No-Anomaly | 7001 | 0.058332 | 0.069133 | 4.643480 |
| R4_negative_local_median9_v1 | Offline-Module | 573 | 0.085797 | 0.006981 | 5.246073 |
| R4_negative_local_median9_v1 | Shadowing | 729 | 0.037794 | 0.181070 | 3.489712 |
| R4_negative_local_median9_v1 | Soiling | 143 | 0.052761 | 0.006993 | 5.174825 |
| R4_negative_local_median9_v1 | Vegetation | 1144 | 0.071163 | 0.008741 | 5.173951 |
| R5_otsu_high_partition_v1 | Cell | 1309 | 0.677632 | 0.000000 | 1.262032 |
| R5_otsu_high_partition_v1 | Cell-Multi | 898 | 0.597619 | 0.000000 | 1.277283 |
| R5_otsu_high_partition_v1 | Cracking | 654 | 0.483456 | 0.000000 | 1.512232 |
| R5_otsu_high_partition_v1 | Diode | 1045 | 0.655436 | 0.000000 | 1.194258 |
| R5_otsu_high_partition_v1 | Diode-Multi | 123 | 0.694436 | 0.000000 | 1.048780 |
| R5_otsu_high_partition_v1 | Hot-Spot | 174 | 0.711159 | 0.000000 | 1.321839 |
| R5_otsu_high_partition_v1 | Hot-Spot-Multi | 172 | 0.708557 | 0.000000 | 1.191860 |
| R5_otsu_high_partition_v1 | No-Anomaly | 7001 | 0.714572 | 0.000000 | 1.321954 |
| R5_otsu_high_partition_v1 | Offline-Module | 573 | 0.725056 | 0.000000 | 1.207679 |
| R5_otsu_high_partition_v1 | Shadowing | 729 | 0.591297 | 0.000000 | 1.754458 |
| R5_otsu_high_partition_v1 | Soiling | 143 | 0.484186 | 0.000000 | 1.258741 |
| R5_otsu_high_partition_v1 | Vegetation | 1144 | 0.726545 | 0.000000 | 1.214161 |
| R6B_white_tophat_candidates_v1 | Cell | 1309 | 0.237842 | 0.000000 | 11.454545 |
| R6B_white_tophat_candidates_v1 | Cell-Multi | 898 | 0.300278 | 0.000000 | 11.084633 |
| R6B_white_tophat_candidates_v1 | Cracking | 654 | 0.342702 | 0.000000 | 10.255352 |
| R6B_white_tophat_candidates_v1 | Diode | 1045 | 0.332998 | 0.000000 | 7.919617 |
| R6B_white_tophat_candidates_v1 | Diode-Multi | 123 | 0.365803 | 0.000000 | 8.682927 |
| R6B_white_tophat_candidates_v1 | Hot-Spot | 174 | 0.199294 | 0.000000 | 12.074713 |
| R6B_white_tophat_candidates_v1 | Hot-Spot-Multi | 172 | 0.279385 | 0.000000 | 10.610465 |
| R6B_white_tophat_candidates_v1 | No-Anomaly | 7001 | 0.188605 | 0.008570 | 11.121268 |
| R6B_white_tophat_candidates_v1 | Offline-Module | 573 | 0.228461 | 0.000000 | 12.682373 |
| R6B_white_tophat_candidates_v1 | Shadowing | 729 | 0.219932 | 0.000000 | 9.216735 |
| R6B_white_tophat_candidates_v1 | Soiling | 143 | 0.265742 | 0.000000 | 13.391608 |
| R6B_white_tophat_candidates_v1 | Vegetation | 1144 | 0.261524 | 0.000000 | 10.732517 |
| R6D_black_tophat_candidates_v1 | Cell | 1309 | 0.347904 | 0.000000 | 6.038197 |
| R6D_black_tophat_candidates_v1 | Cell-Multi | 898 | 0.387559 | 0.000000 | 6.158129 |
| R6D_black_tophat_candidates_v1 | Cracking | 654 | 0.410366 | 0.000000 | 5.813456 |
| R6D_black_tophat_candidates_v1 | Diode | 1045 | 0.363026 | 0.000000 | 5.110048 |
| R6D_black_tophat_candidates_v1 | Diode-Multi | 123 | 0.442344 | 0.000000 | 4.276423 |
| R6D_black_tophat_candidates_v1 | Hot-Spot | 174 | 0.320821 | 0.000000 | 6.011494 |
| R6D_black_tophat_candidates_v1 | Hot-Spot-Multi | 172 | 0.375751 | 0.000000 | 5.395349 |
| R6D_black_tophat_candidates_v1 | No-Anomaly | 7001 | 0.334693 | 0.000000 | 5.503500 |
| R6D_black_tophat_candidates_v1 | Offline-Module | 573 | 0.371197 | 0.000000 | 5.762653 |
| R6D_black_tophat_candidates_v1 | Shadowing | 729 | 0.305094 | 0.000000 | 5.945130 |
| R6D_black_tophat_candidates_v1 | Soiling | 143 | 0.367519 | 0.000000 | 7.349650 |
| R6D_black_tophat_candidates_v1 | Vegetation | 1144 | 0.367050 | 0.000000 | 5.429196 |

## Numerical verification, persistence and reuse

Production independently recalculated every mask using sorted percentile interpolation, explicit median/morphology neighborhoods, or a separate exact within-class Otsu objective. All 118,790 boolean outputs matched exactly; no tolerance was necessary. Every mask was repeated exactly and checked for input immutability. Both component conventions matched independently for every image. Reference hashes are recorded per sample in numerical_validation.csv.

A separate persisted-artifact audit verified all 118,790 lossless mask references and their exact mathematical-reference hashes, rechecked original identities and labels, and independently recomputed 237,580 component-label hashes from the stored masks. It does not claim a second native-image mathematical evaluation; the first all-image independent calculation is already bound to these unchanged bytes. This audit decoded zero original images.

Full reuse produced zero new masks and zero new synthetic outputs, with all seven bundles reused. All 84 bundle file hashes and timestamps were unchanged. Integration tests confirm zero native decoding on reuse, corruption rejection before decoding, compatible incomplete-marker repair, and standalone CLI reuse. All 1009 previously protected files, including Phase 5.5 evidence, reports and prior bundles, retained both hashes and timestamps.

An earlier integration attempt is retained in stage_tests_transient_source_change.log/.json. A reporting-source edit made while that fixture was active correctly triggered the implementation-fingerprint guard, and a following test encountered the missing repair marker. The source was restored, the test cleanup was made exception-safe, and the complete suite was rerun with the implementation held fixed. No production candidate bundle existed during that attempt; no integrity assertion was weakened.

## Runtime, memory and artifacts

Production service: 1023.875 s; peak Python-traced memory: 245.969 MiB. This includes source verification, two production evaluations per mask, independent mask and component calculations, diagnostics and figures. Reuse: 253.422 s. Separate persisted audit: 92.508 s. Tracemalloc measures Python allocations, not total process RSS.

Artifacts include seven 12-file bundles, four comparison/diagnostic CSVs, independent/synthetic/source verification JSON, four visually reviewed training/synthetic figures, actual command logs, reuse proof and final_acceptance.json. Full transformed intensity-image collections are not cached; original grayscale images remain the primary representation, accompanied by compact lossless candidate masks.

```powershell
$ProjectPython = 'C:\Users\seyas\AppData\Local\Programs\Python\Python312\python.exe'
& $ProjectPython -B RUN.py --mode preprocess-anomaly-regions --config Configuration/base_config.yaml
& $ProjectPython -B -m Results.phase5_6_implementation.execute_real_runs audit
& $ProjectPython -B -m unittest Tests.test_phase5_6_candidates -v
```

## Acceptance and handoff

Zero test pixels were experimentally decoded. All 20,000 original images, all original labels, canonical manifests, split/CV assignments, 31 prior pipelines and 18 normalization states remain unchanged. Zero dataset fitting, invalid masks, model-generated annotations, discarded images, model-ready features or classification models occurred. Native geometry and one-channel grayscale source semantics remain intact.

Candidate masks are unverified relative structures. JPEG intensities are not temperatures; physical acquisition noise and localization truth remain unknown. Similarity-aware splitting cannot certify farm/flight independence; provenance includes both UAV and manned aircraft. No predictive classification improvement has been measured.

Phase 5.6 blockers: none. Phase 5.7 may now implement controlled resolution alternatives. Phase 6 and later remain locked. The complete repository suite is scheduled for final Phase 5.9 after all remaining preprocessing stages; all original 115 test methods remain retained.
