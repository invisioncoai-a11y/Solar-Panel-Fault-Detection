# Phase 5.7 — Resolution Transformation and Interpolation

Status: **COMPLETE_AND_VERIFIED**. Date: 2026-12-08 (Asia/Amman). Five new independent resolution alternatives produced **84,850** authorized outputs (13,965 training and 3,005 validation images per arm). S0 is an alias of the accepted P0 native baseline, with no duplicate artifact bundle or transformation count. All **26 phase tests** passed. Production, reuse and a separate all-output numerical audit exited 0.

## Exact prespecified configurations

| Alternative | Geometry H×W | Method | Native aspect treatment | Float32 bytes / output |
|---|---|---|---|---|
| S0 = P0 | 40×24 | Existing identity | Native benchmark | 3,840 |
| S1_nearest_80x48_v1 | 80×48 | Nearest neighbor | Exact 2× replication | 15,360 |
| S2_bilinear_80x48_v1 | 80×48 | Bilinear | Preserved | 15,360 |
| S3_bicubic_80x48_v1 | 80×48 | Keys cubic, a = −0.75 | Preserved | 15,360 |
| S4_bilinear_224square_v1 | 224×224 | Bilinear square warp | Horizontal scale / vertical scale = 5/3 | 200,704 |
| S5_bilinear_224pad_v1 | 224×224 canvas; 224×134 content | Bilinear, centered zero pad | Closest integer content dimensions | 200,704 |

All outputs have one grayscale channel and float32 dtype. Native uint8 values are explicitly cast to float32 before interpolation, preventing hidden uint8 rounding. There is no intensity normalization, clipping, cropping, RGB replication, learned super-resolution, augmentation, pretrained weight download or model initialization. The original images and labels are unchanged.

Nearest mapping is floor(destination_index × source_length / destination_length). Linear and cubic methods map destination pixel centers to source coordinates as (d + 0.5) × source_length / destination_length − 0.5. Out-of-bounds contributors replicate the nearest edge sample. Bilinear interpolation uses separable triangular weights. Bicubic interpolation uses the separable Keys kernel: (a+2)|t|³−(a+3)|t|²+1 for |t|≤1, a|t|³−5a|t|²+8a|t|−4a for 1<|t|<2, and zero otherwise, with a=−0.75. Negative lobes can overshoot the source range. Numerical outputs retain that overshoot; display-only grayscale limits in the figures do not modify arrays.

Production calls the installed OpenCV 4.13.0 float32 resize implementation. The independent reference uses direct NumPy float64 coordinates, separable index/weight summation and final float32 conversion; it calls no OpenCV resize or production interpolation code. Conventions are documented against the [OpenCV resize API](https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html) and [primary resize source](https://github.com/opencv/opencv/blob/4.13.0/modules/imgproc/src/resize.cpp). The prespecified absolute tolerance is **0.0005 DN**, with relative tolerance zero; exact output hashes are reported separately.

## Aspect ratio and padding validity

For S5, scale = 224/40 = 5.6, ideal width = 24×5.6 = 134.4, and nearest-integer half-up rounding produces 134 columns. The content rectangle is [y0=0, x0=45, y1=224, x1=179], using exclusive end coordinates. Left and right padding are exactly 45 columns; top and bottom padding are zero. Padding value is the predefined constant 0 DN, never estimated from any partition.

There are 30,016 content pixels and 20,160 padding pixels. A boolean validity mask is reconstructed from the recorded rectangle and independently hashed in every manifest row. Padding occupies 40.178571% of the canvas. Content width/height is 134/224 = 0.598214286 versus native 0.6, a −0.297619% relative aspect error. The old 136/224 proposal has +1.190476% relative error. The historical Phase 3 P5/RES-5 specification remains unchanged: its RGB, bicubic and 224×136 proposal is a research record. This explicitly versioned preprocessing implementation instead follows the current request for one-channel bilinear geometry and closest integer dimensions. Future model adapters remain unimplemented.

S4 stretches width by 224/24 = 9.333333 and height by 224/40 = 5.6. Relative horizontal stretching is therefore 1.666667. S1–S3 preserve aspect exactly. None recovers missing spatial acquisition information.

## Real training diagnostics and computational cost

| Pipeline | Train min / max DN | Train mean content intensity | Images outside 0-255 | KiB per output | Seconds |
| --- | --- | --- | --- | --- | --- |
| S1_nearest_80x48_v1 | 0.000000 / 255.000000 | 157.812035 | 0 | 15.0 | 32.439 |
| S2_bilinear_80x48_v1 | 0.000000 / 255.000000 | 157.812035 | 0 | 15.0 | 37.215 |
| S3_bicubic_80x48_v1 | -9.366470 / 267.361023 | 157.829946 | 1103 | 15.0 | 32.222 |
| S4_bilinear_224square_v1 | 0.000000 / 255.000000 | 157.812207 | 0 | 196.0 | 79.582 |
| S5_bilinear_224pad_v1 | 0.000000 / 255.000000 | 157.812612 | 0 | 196.0 | 92.938 |

Diagnostics use training samples only, with one deterministic representative from each of the 12 original classes. The minimum and maximum include padding for S5; means and standard deviations use valid content only. Out-of-range counts describe interpolation overshoot, not physical temperatures or new anomalies. No class-performance metric or winning method is selected.

Native raw uint8 occupies 960 bytes per array; P0 float32 occupies 3,840 bytes. A 224-square float32 image uses 196 KiB, 52.266667 times P0 memory. Holding all 16,970 such outputs would require 3,405,946,880 bytes per arm, before container overhead. This implementation keeps only native source batches (16,291,200 bytes total), one transient transformed output and its bounded numerical work arrays at a time, plus manifest records and 12 training/15 synthetic representatives per arm. It persists no full resized image collection. Manifests, output hashes, operation configuration and validity metadata support later lazy transformation. The comparison payloads contain only these bounded diagnostic arrays.

Production service time: **612.567 s**. Measured CLI wall time: **617.640 s**. Peak Python-traced memory: **297.943 MiB**. This is tracemalloc high-water allocation, not process RSS or a GPU measurement; it includes prerequisite checks and metadata. Individual arm times are above. Separate audit time: **590.619 s**, traced peak **246.022 MiB**. Reuse CLI time: **424.627 s**; reuse still verifies original and prior artifacts.

## Independent numerical verification

| Pipeline | Verified outputs | Exact hashes | Tolerance-only outputs | Max absolute DN error |
| --- | --- | --- | --- | --- |
| S1_nearest_80x48_v1 | 16970 | 16970 | 0 | 0.0 |
| S2_bilinear_80x48_v1 | 16970 | 16970 | 0 | 0.0 |
| S3_bicubic_80x48_v1 | 16970 | 16970 | 0 | 0.0 |
| S4_bilinear_224square_v1 | 16970 | 0 | 16970 | 1.52587890625e-05 |
| S5_bilinear_224pad_v1 | 16970 | 0 | 16970 | 1.52587890625e-05 |

Every production output was independently checked and byte-repeated before persistence. The separate audit re-decoded all 16,970 authorized native samples, recomputed all 84,850 production output hashes and independent reference hashes, and checked every persisted sample/partition/label identity, tolerance result and validity-mask hash. Its maximum observed absolute error was **1.52587890625e-05 DN**. No experimental test image was decoded.

Fifteen isolated controls cover constants 0/120/255, a two-axis gradient, a checkerboard, and bright/dark single pixels, 2×2 squares, vertical lines, horizontal lines and border patterns. They yield 75 synthetic outputs, all within the prespecified tolerance. Tests independently assert exact 2× nearest replication, analytic half-pixel bilinear weights, replicated borders, the cubic kernel values and retained overshoot, constant valid content, deterministic output bytes and exact padding placement. Synthetic controls never enter dataset manifests or fitting populations.

## Architecture, contracts and integrity

RUN.py → DALCore → the existing PreprocessingCore → ResolutionService → registered resolution operations preserves the authoritative layered architecture. ConfigurationValidator returns the typed RepresentationConfig. The accepted representation-aware repository persists the same checksum-last 12-file bundles used for candidate representations, now with explicitly declared non-native geometry and float32 intensity semantics. No old algorithm or repository was rewritten. Frozen candidate, background, denoising, contrast, normalization and raw fingerprints remain compatible.

All 38 prior independent pipeline bundles and 18 normalization states are verified before processing. All 20,000 original image files, original archive/annotations, clean dataset, canonical split and CV artifacts are checked through existing source guards. Test iteration is rejected before decoding; labels are preserved in all manifests. New operations are stateless and perform no population fitting. Invalid combinations, dtype/channel/geometry mismatches, unapproved parameters and incompatible artifacts are rejected. Missing compatible completion markers can be repaired deterministically; corrupt files are rejected before raw image decoding.

Reuse created **0** real and **0** synthetic transformations and reused all five arms. All 60 bundle files retained identical SHA-256 hashes and modification timestamps. All **1136** protected previous artifact/report/research files also retained their hashes and timestamps. The three figures were visually reviewed at full resolution and their hashes recorded.

## Deliverables and commands

Five pipeline directories are under dataset/processed/preprocessing/clean_19972/, with preprocessing/partition manifests, operation configuration, numerical checks, source fingerprints, test-access and fit-scope validation, bounded comparison payloads and checksum completion markers. resolution_comparison/ contains algorithm/class/training/synthetic CSVs, independent verification JSON, source integrity and three diagnostic PNGs. Results/phase5_7_implementation/ retains commands, exit codes, timings, preproduction design, independent audit, protected snapshots, reuse checks, visual QA and final acceptance.

New code: Resolution_Transformation/resolution_operations.py, resolution_configuration.py, resolution_service.py, resolution_reporter.py, synthetic_validation.py; Utilities/resolution_reference.py; Visualization/resolution_plots.py; Tests/test_phase5_7_resolution.py. Central changes extend existing registry, schema, DAL/Core, VisualizationCore and CLI entry points and append new configurations. S0 does not create a new registry bundle. All earlier definitions remain unchanged.

```powershell
python -B -m unittest Tests.test_phase5_7_resolution -v
python -B RUN.py --mode preprocess-resolution --config Configuration/base_config.yaml
python -B RUN.py --mode preprocess-resolution --pipeline S5_bilinear_224pad_v1
python -B -m Results.phase5_7_implementation.execute_real_runs audit
```

The 26 tests passed without failures, errors or skips. Later phases, model code and generic project execution remain locked. Phase 5.8 can now proceed under the existing authorization; Phase 6 cannot.

## Scientific limitations

These non-radiometric JPEGs contain only 960 acquired grayscale pixels. DN values are not temperatures. Interpolation can blur tiny structures, repeat blocks, ring near edges or distort shape; padding changes the spatial support and must remain distinguishable from observed zero-valued content. Physical noise and real clean references remain unknown. Acquisition provenance includes UAV and manned aircraft, while similarity grouping does not establish farm/flight independence. Upsampling has no demonstrated predictive benefit in this project. No features, models, training, inference or predictive evaluation have been executed.

## All-class training diagnostics

| Pipeline | Original class | Training images | Content mean | Content std | Outside-range images |
| --- | --- | --- | --- | --- | --- |
| S1_nearest_80x48_v1 | Cell | 1309 | 156.663441 | 19.260632 | 0 |
| S1_nearest_80x48_v1 | Cell-Multi | 898 | 167.722226 | 21.890287 | 0 |
| S1_nearest_80x48_v1 | Cracking | 654 | 166.644706 | 27.766280 | 0 |
| S1_nearest_80x48_v1 | Diode | 1045 | 168.726374 | 21.267785 | 0 |
| S1_nearest_80x48_v1 | Diode-Multi | 123 | 177.893538 | 23.824030 | 0 |
| S1_nearest_80x48_v1 | Hot-Spot | 174 | 164.928358 | 17.011384 | 0 |
| S1_nearest_80x48_v1 | Hot-Spot-Multi | 172 | 183.833872 | 24.144420 | 0 |
| S1_nearest_80x48_v1 | No-Anomaly | 7001 | 150.969142 | 16.430185 | 0 |
| S1_nearest_80x48_v1 | Offline-Module | 573 | 171.847000 | 23.452734 | 0 |
| S1_nearest_80x48_v1 | Shadowing | 729 | 148.655540 | 16.790619 | 0 |
| S1_nearest_80x48_v1 | Soiling | 143 | 168.902877 | 22.557551 | 0 |
| S1_nearest_80x48_v1 | Vegetation | 1144 | 168.469580 | 22.375473 | 0 |
| S2_bilinear_80x48_v1 | Cell | 1309 | 156.663441 | 18.878190 | 0 |
| S2_bilinear_80x48_v1 | Cell-Multi | 898 | 167.722226 | 21.433116 | 0 |
| S2_bilinear_80x48_v1 | Cracking | 654 | 166.644706 | 27.282948 | 0 |
| S2_bilinear_80x48_v1 | Diode | 1045 | 168.726374 | 20.880647 | 0 |
| S2_bilinear_80x48_v1 | Diode-Multi | 123 | 177.893538 | 23.341264 | 0 |
| S2_bilinear_80x48_v1 | Hot-Spot | 174 | 164.928358 | 16.727589 | 0 |
| S2_bilinear_80x48_v1 | Hot-Spot-Multi | 172 | 183.833872 | 23.845498 | 0 |
| S2_bilinear_80x48_v1 | No-Anomaly | 7001 | 150.969142 | 16.151130 | 0 |
| S2_bilinear_80x48_v1 | Offline-Module | 573 | 171.847000 | 23.055904 | 0 |
| S2_bilinear_80x48_v1 | Shadowing | 729 | 148.655540 | 16.541819 | 0 |
| S2_bilinear_80x48_v1 | Soiling | 143 | 168.902877 | 22.189381 | 0 |
| S2_bilinear_80x48_v1 | Vegetation | 1144 | 168.469580 | 21.922111 | 0 |
| S3_bicubic_80x48_v1 | Cell | 1309 | 156.683543 | 19.286564 | 108 |
| S3_bicubic_80x48_v1 | Cell-Multi | 898 | 167.746848 | 21.921410 | 186 |
| S3_bicubic_80x48_v1 | Cracking | 654 | 166.668327 | 27.836165 | 311 |
| S3_bicubic_80x48_v1 | Diode | 1045 | 168.749649 | 21.300078 | 14 |
| S3_bicubic_80x48_v1 | Diode-Multi | 123 | 177.925304 | 23.857406 | 3 |
| S3_bicubic_80x48_v1 | Hot-Spot | 174 | 164.945472 | 17.019611 | 2 |
| S3_bicubic_80x48_v1 | Hot-Spot-Multi | 172 | 183.847219 | 24.179891 | 24 |
| S3_bicubic_80x48_v1 | No-Anomaly | 7001 | 150.983959 | 16.445465 | 78 |
| S3_bicubic_80x48_v1 | Offline-Module | 573 | 171.870985 | 23.481858 | 16 |
| S3_bicubic_80x48_v1 | Shadowing | 729 | 148.666042 | 16.809451 | 35 |
| S3_bicubic_80x48_v1 | Soiling | 143 | 168.920246 | 22.601556 | 66 |
| S3_bicubic_80x48_v1 | Vegetation | 1144 | 168.491556 | 22.413882 | 260 |
| S4_bilinear_224square_v1 | Cell | 1309 | 156.663743 | 18.920055 | 0 |
| S4_bilinear_224square_v1 | Cell-Multi | 898 | 167.722492 | 21.483440 | 0 |
| S4_bilinear_224square_v1 | Cracking | 654 | 166.645013 | 27.336136 | 0 |
| S4_bilinear_224square_v1 | Diode | 1045 | 168.726663 | 20.923147 | 0 |
| S4_bilinear_224square_v1 | Diode-Multi | 123 | 177.893774 | 23.394540 | 0 |
| S4_bilinear_224square_v1 | Hot-Spot | 174 | 164.928242 | 16.759022 | 0 |
| S4_bilinear_224square_v1 | Hot-Spot-Multi | 172 | 183.833570 | 23.879122 | 0 |
| S4_bilinear_224square_v1 | No-Anomaly | 7001 | 150.969258 | 16.181720 | 0 |
| S4_bilinear_224square_v1 | Offline-Module | 573 | 171.847241 | 23.099456 | 0 |
| S4_bilinear_224square_v1 | Shadowing | 729 | 148.655592 | 16.569286 | 0 |
| S4_bilinear_224square_v1 | Soiling | 143 | 168.903058 | 22.229905 | 0 |
| S4_bilinear_224square_v1 | Vegetation | 1144 | 168.469840 | 21.972053 | 0 |
| S5_bilinear_224pad_v1 | Cell | 1309 | 156.664120 | 18.919763 | 0 |
| S5_bilinear_224pad_v1 | Cell-Multi | 898 | 167.723053 | 21.482980 | 0 |
| S5_bilinear_224pad_v1 | Cracking | 654 | 166.645413 | 27.335942 | 0 |
| S5_bilinear_224pad_v1 | Diode | 1045 | 168.727106 | 20.922775 | 0 |
| S5_bilinear_224pad_v1 | Diode-Multi | 123 | 177.894662 | 23.393768 | 0 |
| S5_bilinear_224pad_v1 | Hot-Spot | 174 | 164.928779 | 16.758338 | 0 |
| S5_bilinear_224pad_v1 | Hot-Spot-Multi | 172 | 183.833964 | 23.878563 | 0 |
| S5_bilinear_224pad_v1 | No-Anomaly | 7001 | 150.969628 | 16.181415 | 0 |
| S5_bilinear_224pad_v1 | Offline-Module | 573 | 171.847822 | 23.098961 | 0 |
| S5_bilinear_224pad_v1 | Shadowing | 729 | 148.655841 | 16.569002 | 0 |
| S5_bilinear_224pad_v1 | Soiling | 143 | 168.903449 | 22.229626 | 0 |
| S5_bilinear_224pad_v1 | Vegetation | 1144 | 168.470284 | 21.971714 | 0 |
