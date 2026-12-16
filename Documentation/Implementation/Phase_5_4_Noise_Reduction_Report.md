# Phase 5.4 — Independent Noise Reduction and Fault-Pattern Preservation

Status: **COMPLETE_AND_VERIFIED**. Report date: **2026-12-06 (Asia/Amman)**. Work stops at Phase 5.4; Phase 5 as a whole, Phases 5.5–5.9, and Phases 6–13 remain locked.

## Executive summary and initial audit

Six stateless families and eight independent configurations processed 13,965 training and 3,005 validation images each, preserving native 40×24 arrays, one grayscale channel, original identities/labels and float32 0–255 output. Production coverage is 135,760 transformations over 16,970 unique authorized images. Additional exact repeatability checks and audit recomputations are verification work, not new production coverage. No test pixels, dataset-level fitting, augmentation, feature engineering, models or predictive evaluation were used.

The workspace remains outside Git; no repository was initialized and no packages were installed. The verified interpreter is Python 3.12.10 at the path below, with NumPy 2.1.3, SciPy 1.13.1, OpenCV 4.13.0 and Matplotlib 3.9.4. Initial free space was 107,855,302,656 bytes. Before implementation, 426 source/documentation files were preserved in `source_before.zip`; 552 processed artifacts and 82 prior evidence files were inventoried with SHA-256 and nanosecond timestamps. Actual files were compared with the previous delivery inventory. The unchanged Phase 5.3 verifier independently matched all 152,730 previous contrast hashes, recomputed source/DAL/P0 integrity and verified all seven normalization bundles and 18 fitted states. Its report was redirected only to this phase's evidence folder. No previous evidence was overwritten.

## Architecture and configuration compatibility

Execution remains `RUN.py → DALCore → PreprocessingCore → NoiseReductionService`. The shared operation/pipeline registries, native input/output validators, `BasePreprocessingOperation`, partition-aware loader, TestSetLock, FitScopeGuard and atomic writers are reused. The existing stateless partition executor verifies source pixel identity, each output, input immutability and exact repeated bytes. Its historical name is `execute_contrast_partition`, but its operation interface is generic. A separate builder extension validates D identities, exactly one operation, native DN representation and stateless scope. The original builder/executor and every contrast source file remain byte-identical because their hashes are part of immutable Phase 5.3 identities.

The denoising repository adapts the existing 13-file stateless bundle format, adds `noise_reduction_diagnostic_summary.json`, and writes an outer `noise_bundle_checksums.json` last. Fifteen files per bundle include all manifests, output hashes, source fingerprints, numerical records, configuration, fit/test audits and reusable diagnostic payloads. The retained shared `contrast_diagnostic_summary.json` name is a compatibility detail of the reused repository; the explicitly named noise summary records native-DN semantics, backend and Gaussian coefficients. Outer checksums cover all fourteen payload files. Corruption and incompatible identities fail before decoding; incomplete compatible bundles can be repaired reproducibly.

P0, N1–N7 and all nine C definitions/configurations/fingerprints are preserved. Combined research P2 remains unchanged, disabled and unauthorized. It is not equivalent to standalone D4A. Mean and Wiener receive new collision-free IDs OP-10M and OP-12W; existing Gaussian/median/bilateral/NLM IDs OP-10/11/12/13 retain their meanings. User-prespecified settings supersede historical candidate sigma/strength sketches for these independent arms only. All eight arms start from original uint8 images; there is no normalization/contrast chaining.

## Algorithms, boundaries and numerical representation

- **D1 / OP-10M:** 3×3 arithmetic mean. Float64 box sums divided by nine, then a single float32 cast; no uint8 rounding.
- **D2A/D2B / OP-10:** 3×3 separable Gaussian with sigma 0.5/0.8. One-dimensional coefficients are `exp(-k²/(2 sigma²))`, k∈{−1,0,1}, normalized to sum one; the 2D kernel is their outer product. Exact coefficients are saved per bundle. Convolution uses float64 and casts once to float32. [OpenCV filtering documentation](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html).
- **D3 / OP-11:** 3×3 median, selecting the fifth sorted sample. SciPy's reflected neighborhood repeats edge pixels. Integer-valued output is inherent to selecting an existing uint8 intensity, not a rounded mean. It is then represented as float32. The installed implementation's boundary behavior was checked locally and against explicit neighborhoods. [SciPy median filter conventions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.median_filter.html).
- **D4A/D4B / OP-12:** diameter-three disk: centre plus four axial neighbors. Weight `exp(-spatial_distance²/(2 sigma_space²)) × exp(-(neighbor−centre)²/(2 sigma_color²))`, normalized per pixel; sigma_color 10/20 DN, sigma_space 1.0 pixels. Direct float64 exponentials avoid LUT approximation and intermediate integer rounding. The self term keeps the denominator positive.
- **D5 / OP-12W:** reflected 3×3 population moments reuse the verified exact-integer-sum float64 helper. Noise variance is the mean local variance of the **same image**. Gain is `max(0,1−noise_variance/local_variance)` where local variance is positive, otherwise zero; output is `local_mean + gain × (input−local_mean)`. Zero-variance neighborhoods are stable. Per-image estimation is not dataset fitting.
- **D6 / OP-13:** floating pixelwise Non-Local Means with uniform 3×3 patches, 7×7 search and h=3 DN. Weight is `exp(-mean_patch_squared_difference/h²)`; self weight is one. Both candidate centres and patch support use reflected image extension. There is no noise-bias subtraction or extra spatial weight. Exact squared integer difference sums are accelerated with float64 box filtering; weighted output remains floating-point. The installed OpenCV fast backend requires 8-bit input and returns the same type. This implementation deliberately avoids that integer output quantization; it does not claim byte equivalence to fast OpenCV NLM. **All requested patch/search/strength values are unchanged.** [OpenCV NLM parameter definitions](https://docs.opencv.org/4.13.0/d1/d79/group__photo__denoise.html), [Buades–Coll–Morel NLM description](https://www.ipol.im/pub/art/2011/bcm_nlm/).

All operations use half-sample reflection **including** the edge pixel: OpenCV `BORDER_REFLECT`, SciPy `reflect`, NumPy `symmetric`. NumPy `reflect`/OpenCV `BORDER_REFLECT_101` exclude the edge and are not used here. Independent references test boundary pixels explicitly. The output is a convex local/search combination or an order statistic and stays inside the input intensity range. No denoised output is silently clipped or divided by 255. Exponential underflow produces negligible zero weights; the self term prevents an empty denominator. No transformed JPEGs or full array caches are saved.

## Real dataset results

| Pipeline | Algorithm | Parameters | Train | Validation | Observed range DN | Edge retention | Peak retention | Status | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D1_mean_3x3 | Mean | {"boundary": "reflect", "kernel_size": 3, "output_dtype": "float32", "precision": "float64"} | 13965 | 3005 | [0.0, 255.0] | 0.802610 | 0.874869 | COMPLETED_AND_VERIFIED | 52.51527 |
| D2A_gaussian_3x3_sigma0_5 | Gaussian | {"boundary": "reflect", "kernel_size": 3, "output_dtype": "float32", "precision": "float64", "sigma": 0.5} | 13965 | 3005 | [0.0, 255.0] | 0.919699 | 0.957425 | COMPLETED_AND_VERIFIED | 51.682889 |
| D2B_gaussian_3x3_sigma0_8 | Gaussian | {"boundary": "reflect", "kernel_size": 3, "output_dtype": "float32", "precision": "float64", "sigma": 0.8} | 13965 | 3005 | [0.0, 255.0] | 0.842848 | 0.907841 | COMPLETED_AND_VERIFIED | 49.195211 |
| D3_median_3x3 | Median | {"boundary": "reflect", "kernel_size": 3, "output_dtype": "float32", "precision": "float64"} | 13965 | 3005 | [0.0, 255.0] | 0.873627 | 0.878674 | COMPLETED_AND_VERIFIED | 61.594855 |
| D4A_bilateral_d3_color10_space1 | Bilateral | {"boundary": "reflect", "diameter": 3, "output_dtype": "float32", "precision": "float64", "sigma_color": 10.0, "sigma_space": 1.0} | 13965 | 3005 | [0.0, 255.0] | 0.906901 | 0.937479 | COMPLETED_AND_VERIFIED | 75.303221 |
| D4B_bilateral_d3_color20_space1 | Bilateral | {"boundary": "reflect", "diameter": 3, "output_dtype": "float32", "precision": "float64", "sigma_color": 20.0, "sigma_space": 1.0} | 13965 | 3005 | [0.0, 255.0] | 0.889278 | 0.931971 | COMPLETED_AND_VERIFIED | 75.783409 |
| D5_wiener_3x3 | Wiener | {"boundary": "reflect", "noise_variance": "per_image_mean_local_variance", "output_dtype": "float32", "precision": "float64", "window_size": 3} | 13965 | 3005 | [0.0, 255.0] | 0.842311 | 0.890896 | COMPLETED_AND_VERIFIED | 56.691561 |
| D6_nlm_patch3_search7_h3 | Non-Local Means | {"boundary": "reflect", "h": 3.0, "output_dtype": "float32", "patch_size": 3, "precision": "float64", "search_size": 7} | 13965 | 3005 | [0.0, 255.0] | 0.889194 | 0.898260 | COMPLETED_AND_VERIFIED | 248.420366 |

Ranges are observed across training and validation, shown to the partition statistics' six-decimal precision. Edge and peak statistics are training-only means. Edge retention is gradient strength at originally nonzero forward-gradient locations divided by original strength. Peak retention is contrast above the output median at the original brightest pixel divided by the corresponding input contrast. Flat undefined denominators are excluded and their defined-image counts are recorded. These relative metrics are not fault-location or classification ground truth.

## Synthetic restoration and pattern controls

Eleven deterministic clean 40×24 uint8 fixtures cover constants, smooth gradients, step edges, bright/dark one-pixel lines, bright/dark impulses, bright/dark 2×2 regions, multiple nearby bright regions and a PV-like cell grid. Each has a noiseless control and two seeded noisy conditions, giving 33 cases per configuration and 264 denoised synthetic outputs. Seeds are `54 + 10*fixture_index + noise_condition_index`. Gaussian noise has sigma 3 DN; salt/pepper uses probability 0.01 split equally between endpoints. Gaussian construction clips to [0,255] and rounds to uint8, explicitly modeling the authorized input representation. Actual changed fractions, input hashes, seeds and observed noise variance are recorded. These fixtures never enter source, train, validation, test or CV manifests.

| Pipeline | Noise | Parameters | Input RMSE | Output RMSE | PSNR dB | SSIM | Edge retention |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D1_mean_3x3 | gaussian | sigma=3 DN | 3.046948 | 6.366242 | 34.961262 | 0.883509 | 0.217005 |
| D1_mean_3x3 | salt_pepper | p=0.01; equal salt/pepper | 13.535754 | 8.564605 | 30.203864 | 0.759097 | 0.245755 |
| D2A_gaussian_3x3_sigma0_5 | gaussian | sigma=3 DN | 3.046948 | 3.069203 | 38.854663 | 0.944047 | 0.711773 |
| D2A_gaussian_3x3_sigma0_5 | salt_pepper | p=0.01; equal salt/pepper | 13.535754 | 9.370889 | 28.782582 | 0.745642 | 0.791133 |
| D2B_gaussian_3x3_sigma0_8 | gaussian | sigma=3 DN | 3.046948 | 4.855332 | 36.519199 | 0.926515 | 0.392274 |
| D2B_gaussian_3x3_sigma0_8 | salt_pepper | p=0.01; equal salt/pepper | 13.535754 | 7.829497 | 30.552054 | 0.781543 | 0.425909 |
| D3_median_3x3 | gaussian | sigma=3 DN | 3.046948 | 6.878334 | 34.461896 | 0.862138 | 0.252380 |
| D3_median_3x3 | salt_pepper | p=0.01; equal salt/pepper | 13.535754 | 6.630368 | 33.709075 | 0.875003 | 0.236543 |
| D4A_bilateral_d3_color10_space1 | gaussian | sigma=3 DN | 3.046948 | 1.606686 | 44.042195 | 0.972847 | 1.004372 |
| D4A_bilateral_d3_color10_space1 | salt_pepper | p=0.01; equal salt/pepper | 13.535754 | 13.536140 | 25.636829 | 0.700867 | 1.162599 |
| D4B_bilateral_d3_color20_space1 | gaussian | sigma=3 DN | 3.046948 | 1.605008 | 44.226802 | 0.974903 | 0.986346 |
| D4B_bilateral_d3_color20_space1 | salt_pepper | p=0.01; equal salt/pepper | 13.535754 | 13.551047 | 25.626284 | 0.699428 | 1.146561 |
| D5_wiener_3x3 | gaussian | sigma=3 DN | 3.046948 | 2.066069 | 44.047733 | 0.966848 | 0.898547 |
| D5_wiener_3x3 | salt_pepper | p=0.01; equal salt/pepper | 13.535754 | 12.569970 | 26.282889 | 0.685109 | 0.936673 |
| D6_nlm_patch3_search7_h3 | gaussian | sigma=3 DN | 3.046948 | 1.347948 | 45.947518 | 0.985875 | 1.014575 |
| D6_nlm_patch3_search7_h3 | salt_pepper | p=0.01; equal salt/pepper | 13.535754 | 13.535799 | 25.637012 | 0.700935 | 1.164456 |

Values are arithmetic means of per-fixture metrics across 11 fixtures, not pooled RMSE or PSNR; undefined flat-image edge ratios are excluded. Full fixture-level MAE, MSE, RMSE, noise/residual variance and variance-reduction values are retained in CSV. PSNR uses data range 255 and explicitly marks infinite PSNR for zero error. SSIM is single-scale with a uniform 7×7 reflected window, population variance/covariance, K1=0.01 and K2=0.03; it averages all native locations and performs no downsampling. This exact window convention is documented and independently tested; it is not presented as the original paper's default Gaussian window. [SSIM authors' reference](https://www.cns.nyu.edu/~lcv/ssim/).

| Pipeline | Noiseless bright impulse contrast retention | Thin bright line contrast retention | 2x2 bright-region retention |
| --- | --- | --- | --- |
| D1_mean_3x3 | 0.111111 | 0.333333 | 0.444444 |
| D2A_gaussian_3x3_sigma0_5 | 0.619347 | 0.786986 | 0.798330 |
| D2B_gaussian_3x3_sigma0_8 | 0.272496 | 0.522011 | 0.579130 |
| D3_median_3x3 | 0.000000 | 0.000000 | 0.000000 |
| D4A_bilateral_d3_color10_space1 | 1.000000 | 1.000000 | 1.000000 |
| D4B_bilateral_d3_color20_space1 | 1.000000 | 0.999816 | 0.999816 |
| D5_wiener_3x3 | 0.991667 | 0.916667 | 0.993518 |
| D6_nlm_patch3_search7_h3 | 1.000000 | 1.000000 | 1.000000 |

The noiseless controls directly expose pattern attenuation independently of noise suppression. Median can remove isolated bright impulses and entire one-pixel lines; those patterns can represent genuine information. Mean/Gaussian spread peaks spatially, with sigma sensitivity quantified above. Bilateral and NLM retain some high-contrast patterns but may also retain impulse noise. Wiener adapts to each image's variance mixture; its estimated variance is not an independently known physical noise variance. Synthetic restoration errors assess only the declared fixtures/noise models, without selecting a predictive winner.

## Real-image, class and over-smoothing diagnostics

All 13,965 training images contribute native-DN mean/std/range, fixed 32-bin [0,256] entropy, saturation, local variation, gradient/detail and relative peak summaries. Real-image `change_rmse_dn` measures alteration relative to the original unknown/noisy image; no real-image restoration PSNR is claimed. Relative bright/dark 5% overlap, adjacent-order reversals/ties and horizontal/vertical profile correlations use 1397 deterministically selected training images and 2094592 originally distinct adjacent pairs. They reuse the established rank/profile diagnostic, with ties acknowledged. The 2×2 bright-neighborhood measure is anchored at the input's brightest pixel and clamped to image bounds; it is a descriptive relative-intensity location, not an annotation.

The following intensity, entropy and detail columns are means of per-image measurements. In particular, the standard deviation column averages within-image standard deviations; pooled partition pixel statistics are recorded separately in `noise_reduction_partition_statistics.csv`. Rank reversals and new ties are counts across the declared spatial diagnostic population.

| Pipeline | Mean DN | Std DN | 32-bin entropy | Bright 5% IoU | Dark 5% IoU | Order reversals | New ties | Fine-detail retention |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P0_raw_baseline | 157.812035 | 18.963593 | 2.839867 | 1.000000 | 1.000000 | 0 | 0 | 1.000000 |
| D1_mean_3x3 | 157.812035 | 17.922433 | 2.793028 | 0.739357 | 0.809507 | 156526 | 33915 | 0.553465 |
| D2A_gaussian_3x3_sigma0_5 | 157.812035 | 18.596917 | 2.821041 | 0.862574 | 0.928752 | 11733 | 0 | 0.818628 |
| D2B_gaussian_3x3_sigma0_8 | 157.812035 | 18.185230 | 2.804913 | 0.791406 | 0.860153 | 90579 | 0 | 0.636520 |
| D3_median_3x3 | 157.846756 | 18.453621 | 2.793529 | 0.754468 | 0.867434 | 73887 | 379437 | 0.863709 |
| D4A_bilateral_d3_color10_space1 | 157.818232 | 18.742944 | 2.813804 | 0.837481 | 0.933511 | 57928 | 2 | 0.895505 |
| D4B_bilateral_d3_color20_space1 | 157.815362 | 18.583706 | 2.812369 | 0.827687 | 0.917700 | 63998 | 0 | 0.815803 |
| D5_wiener_3x3 | 157.799321 | 18.352628 | 2.798800 | 0.758406 | 0.883048 | 140377 | 29494 | 0.769826 |
| D6_nlm_patch3_search7_h3 | 157.833937 | 18.848333 | 2.795681 | 0.767683 | 0.924358 | 149909 | 7 | 0.896848 |

| Class | Training images | D1 edge | D3 edge | D4A edge | D6 edge | D3 peak |
| --- | --- | --- | --- | --- | --- | --- |
| Cell | 1309 | 0.799767 | 0.872063 | 0.912567 | 0.900430 | 0.841277 |
| Cell-Multi | 898 | 0.801172 | 0.871799 | 0.918084 | 0.916532 | 0.882853 |
| Cracking | 654 | 0.838812 | 0.895653 | 0.939130 | 0.947005 | 0.930240 |
| Diode | 1045 | 0.827209 | 0.897997 | 0.929269 | 0.929220 | 0.919980 |
| Diode-Multi | 123 | 0.831100 | 0.906104 | 0.939252 | 0.943433 | 0.884552 |
| Hot-Spot | 174 | 0.785101 | 0.859642 | 0.893712 | 0.870162 | 0.871202 |
| Hot-Spot-Multi | 172 | 0.817012 | 0.874980 | 0.914961 | 0.919327 | 0.896016 |
| No-Anomaly | 7001 | 0.794483 | 0.867994 | 0.895341 | 0.868089 | 0.876050 |
| Offline-Module | 573 | 0.823609 | 0.890060 | 0.926651 | 0.920097 | 0.871704 |
| Shadowing | 729 | 0.793144 | 0.860738 | 0.890608 | 0.850499 | 0.883963 |
| Soiling | 143 | 0.799427 | 0.862198 | 0.905495 | 0.893011 | 0.914592 |
| Vegetation | 1144 | 0.806912 | 0.876312 | 0.921512 | 0.915659 | 0.860558 |

The smallest training class is **Diode-Multi**, with **123** samples. Its median-filter edge retention is **0.906104**. Across classes, median edge retention ranges from **0.859642 (Hot-Spot)** to **0.906104 (Diode-Multi)**. All classes and labels are retained. Differences in these descriptive class means identify behavior worth investigating; they do not establish disproportionate classification harm or a causal noise distribution.

`oversmoothing_diagnostics.csv` records gradient, peak, local high-pass detail, adjacent-difference and intensity-variability retention. A ratio of one denotes unchanged measured strength, not a scientific acceptability threshold. Reduced ratios confirm numerical attenuation; whether lost structure is noise or useful fault information is unknown. Bright/dark rank membership changes and class-specific examples are interpreted with that limitation. No universal over-smoothing threshold, masks, boxes or new ground truth are generated.

## Independent verification, tolerances and tests

| Pipeline | Stored hashes reproduced | Independent exact hashes | Tolerance-only outputs | Max absolute error DN |
| --- | --- | --- | --- | --- |
| D1_mean_3x3 | 16970 | 16970 | 0 | 0.0 |
| D2A_gaussian_3x3_sigma0_5 | 16970 | 16970 | 0 | 0.0 |
| D2B_gaussian_3x3_sigma0_8 | 16970 | 16970 | 0 | 0.0 |
| D3_median_3x3 | 16970 | 16970 | 0 | 0.0 |
| D4A_bilateral_d3_color10_space1 | 16970 | 16970 | 0 | 0.0 |
| D4B_bilateral_d3_color20_space1 | 16970 | 16970 | 0 | 0.0 |
| D5_wiener_3x3 | 16970 | 16970 | 0 | 0.0 |
| D6_nlm_patch3_search7_h3 | 16970 | 16970 | 0 | 0.0 |

Every stored production hash was reproduced using its operation; this is distinguished from mathematical independence. Separate NumPy references use explicit reflected sliding neighborhoods, independently normalized kernels, sorted medians, direct bilateral weights, explicit population Wiener moments, and direct nine-pixel NLM patch SSD with reverse accumulation. They do not call production transforms or OpenCV/SciPy filters. Exact independent SHA-256 matches: **135,760**. Tolerance-only agreements: **0**. Maximum observed absolute difference: **0 DN**. Prespecified comparison tolerance is **3.1e-5 DN absolute, zero relative**; tolerance agreement is never labelled exact hash agreement. Recomputed hashes use little-endian C-order float32 bytes. All production images also passed exact repeated output-byte checks and input immutability checks.

Shared global range validation allows 1e-6 roundoff; the per-image convex-range guard allows 3.1e-5 DN. Explicit neighborhood test comparisons use the same float32-scale tolerance. Kernel normalization is checked to 15 decimal places, analytical impulse coefficients to 6 places, and independently calculated SSIM to 12 places. Synthetic verification records exact matches and maximum errors separately in `synthetic_validation.json`.

Full suite: **115 discovered, 115 passed, 0 failures, 0 errors, 0 skipped; actual exit 0**. All 86 previous methods remain, alongside 29 new methods. Four existing test files were updated only for newly authorized Phase 5.4 behavior, preserving explicit restrictions for later stages. Coverage includes formulas, boundaries, constants, synthetic noise and patterns, SSIM, every fixture output, immutable native arrays, registration, configuration isolation, no chaining, hash-bound previous sources, corrupt/incompatible artifacts, atomic writes, partial completion repair, reference auditing, source/label protection, test guards, reuse, imports, Core integration and both CLI forms.

| Pipeline | Canonical preprocessing SHA-256 |
| --- | --- |
| D1_mean_3x3 | `b77c6a0b22fe23402077bfe005fdb94acac6e9c7fd8f9386af6b52316c6057aa` |
| D2A_gaussian_3x3_sigma0_5 | `58ba0b9a2229b8d4512f1ce254be748a778e8640330bc0c60e89933f5af92e39` |
| D2B_gaussian_3x3_sigma0_8 | `f023b3778ae184aa2bd9415e98544e4ae8ca8ea8f2ac845cf516f984bfcf38bd` |
| D3_median_3x3 | `3fccf39812862f67c4bdfb52062f5c5dfd1e9749ef9a07b3fa61f23cfe4a5a1f` |
| D4A_bilateral_d3_color10_space1 | `25ecece3a895904458798a8596395e05ac63d895fbb2f279fe65d7df328246c3` |
| D4B_bilateral_d3_color20_space1 | `ef0cb3e1b8b25fbb1884ac78581b1e1edcbcb641e8fc45c21d44dfc74a4abac1` |
| D5_wiener_3x3 | `845f1eefd1c890690a7f4cc37b65af97addfeb635eea4b09ee2e9517b3cc3574` |
| D6_nlm_patch3_search7_h3 | `7f6d9205b491c73d0e7458f2475db06ff2d0f8ca08a4334e65f73663f977cc8d` |

## Final integrity and reproducibility

| Verification | Expected | Actual | Status |
| --- | --- | --- | --- |
| Algorithm families | 6 | 6 | PASS |
| Independent configurations | 8 | 8 | PASS |
| Training per configuration | 13965 | 13965 | PASS |
| Validation per configuration | 3005 | 3005 | PASS |
| Unique authorized images | 16970 | 16970 | PASS |
| Transformation coverage | 135760 | 135760 | PASS |
| Independent numerical comparisons | 135760 | 135760 | PASS |
| Invalid numerical outputs | 0 | 0 | PASS |
| Experimental test decodes | 0 | 0 | PASS |
| Modified original images | 0 | 0 | PASS |
| Modified labels | 0 | 0 | PASS |
| RGB conversions | 0 | 0 | PASS |
| Resizing | 0 | 0 | PASS |
| Dataset fits | 0 | 0 | PASS |
| Synthetic images added to dataset | 0 | 0 | PASS |
| Augmentation | 0 | 0 | PASS |
| Background correction | 0 | 0 | PASS |
| Anomaly-region extraction | 0 | 0 | PASS |
| Model-ready features | 0 | 0 | PASS |
| Models initialized/trained | 0 | 0 | PASS |
| Predictive evaluation | 0 | 0 | PASS |
| Previous processed artifacts | Unchanged | 552 unchanged | PASS |
| Previous evidence | Unchanged | 82 unchanged | PASS |
| P0 / normalization / contrast fingerprints | Unchanged | All unchanged | PASS |
| Normalization fitted states | 18 unchanged | 18 unchanged | PASS |
| Automated tests | All passing | 115/115 | PASS |
| Phase 5.5+ | Locked | Locked | PASS |

Archive and original annotation bytes, the original manifest, cleaned dataset, canonical split, CV assignments, DAL foundation and P0 were recomputed with existing canonical algorithms. All 20,000 original JPEG byte hashes were checked administratively, including test files without decoding. All prior processed artifacts and evidence retained both bytes and timestamps. Previous normalization/contrast implementation files and historical reports were preserved. Contrast configuration, normalization configuration and old research pipeline definitions are frozen by compatibility tests.

The full repeat command reused eight bundles and the standalone D4A command reused one, with zero new real transformations and zero new denoised synthetic outputs. All **120** bundle file contents/timestamps remained unchanged. Raw training diagnostics and comparison rendering may be regenerated; the eight transformations and their synthetic outputs are reused from verified payloads. Single-selection comparisons are isolated under `noise_reduction_comparison/selected/D4A_bilateral_d3_color10_space1/`. Initial comparison fingerprint: `52b07df67c0a8fd2be3351f937e85336be97d0b5ceaee198a38105bfd8b49831`.

## Runtime, memory and generated artifacts

| Run | Service/audit seconds | Peak traced MiB |
| --- | --- | --- |
| Initial production | 891.046739 | 314.662700 |
| Independent audit | 743.183078 | 245.916168 |
| Full reuse | 293.512482 | 245.922629 |
| Standalone D4A | 226.580925 | 245.917652 |

The full test runner took 1090.720 seconds (1094.006 subprocess wall time). Production timings include integrity checks, numerical repeats, diagnostics and figures as applicable; per-pipeline timings also include synthetic validation. Peak memory uses Python `tracemalloc`, not process RSS. Per-pipeline peaks are cumulative process high-water marks. Native uint8 inputs are loaded once per invocation, and full output batches are released between partitions/arms. Compact training/synthetic visualization payloads and aggregate diagnostics are retained.

The nine required CSVs, integrity JSON, comparison report, synthetic validation and execution summary are under `dataset/processed/preprocessing/clean_19972/noise_reduction_comparison/`. Eight D bundles each contain fifteen files. Sixteen deterministic figures cover all variants, all twelve classes, Gaussian/bilateral sensitivity, median/Wiener/NLM examples, synthetic Gaussian and salt/pepper restoration, step edges, thin lines, small bright regions, real profiles/differences, smoothing indicators and synthetic metrics. Images share fixed [0,255] DN windows and native aspect ratio. Difference maps share [-32,32] display windows, with display saturation explicitly labelled; numerical outputs are not clipped. Synthetic panels are labelled separately. Visual QA hashes and a contact sheet are saved in the Phase 5.4 evidence directory.

## Created and modified files

Created source/test/documentation files:

- `DAL/Data_Preprocessing/Noise_Reduction/bilateral_filter.py`
- `DAL/Data_Preprocessing/Noise_Reduction/edge_preservation_analyzer.py`
- `DAL/Data_Preprocessing/Noise_Reduction/gaussian_filter.py`
- `DAL/Data_Preprocessing/Noise_Reduction/impulse_preservation_analyzer.py`
- `DAL/Data_Preprocessing/Noise_Reduction/mean_filter.py`
- `DAL/Data_Preprocessing/Noise_Reduction/median_filter.py`
- `DAL/Data_Preprocessing/Noise_Reduction/noise_reduction_artifact_repository.py`
- `DAL/Data_Preprocessing/Noise_Reduction/noise_reduction_configuration.py`
- `DAL/Data_Preprocessing/Noise_Reduction/noise_reduction_metrics.py`
- `DAL/Data_Preprocessing/Noise_Reduction/noise_reduction_reporter.py`
- `DAL/Data_Preprocessing/Noise_Reduction/noise_reduction_service.py`
- `DAL/Data_Preprocessing/Noise_Reduction/noise_reduction_validator.py`
- `DAL/Data_Preprocessing/Noise_Reduction/non_local_means.py`
- `DAL/Data_Preprocessing/Noise_Reduction/synthetic_validation.py`
- `DAL/Data_Preprocessing/Noise_Reduction/wiener_filter.py`
- `DAL/Data_Preprocessing/Pipeline_Management/noise_pipeline_builder.py`
- `Documentation/Implementation/Phase_5_4_Noise_Reduction_Report.md`
- `Tests/fixtures/phase53_configuration_reference.json`
- `Tests/test_phase5_4_noise_reduction.py`
- `Utilities/noise_reference.py`
- `Utilities/verify_phase5_4_outputs.py`
- `Visualization/noise_reduction_plots.py`

Modified existing source/documentation files:

- `Configuration/base_config.yaml`
- `Configuration/preprocessing_pipelines.yaml`
- `Configuration/schema_validator.py`
- `Contracts/feature_contracts.py`
- `DAL/dal_core.py`
- `DAL/Data_Preprocessing/Noise_Reduction/__init__.py`
- `DAL/Data_Preprocessing/Pipeline_Management/operation_registry.py`
- `DAL/Data_Preprocessing/preprocessing_core.py`
- `Documentation/Architecture/Directory_Structure.md`
- `Documentation/Architecture/Implementation_Roadmap.md`
- `RUN.py`
- `Tests/test_phase5_1_preprocessing.py`
- `Tests/test_phase5_2_normalization.py`
- `Tests/test_phase5_3_contrast.py`
- `Tests/test_preprocessing_and_features.py`
- `Utilities/phase_guard.py`
- `Visualization/visualization_core.py`

Evidence scripts, initial snapshots, captured command logs/results and the delivery inventory are confined to `Results/phase5_4_implementation/`. No original JPEG, annotation, old bundle or previous evidence file was replaced. No environment installation was needed.

## Exact working commands

```powershell
Set-Location 'A:\first semester 2027\pattern recognition\project'
$ProjectPython = 'C:\Users\seyas\AppData\Local\Programs\Python\Python312\python.exe'
& $ProjectPython -B -m unittest discover -s Tests -v
& $ProjectPython -B RUN.py --mode preprocess-denoising --config Configuration/base_config.yaml
& $ProjectPython -B -m Utilities.verify_phase5_4_outputs
# Verified reuse: repeat the full command, then select a single pipeline.
& $ProjectPython -B RUN.py --mode preprocess-denoising --config Configuration/base_config.yaml
& $ProjectPython -B RUN.py --mode preprocess-denoising --pipeline D4A_bilateral_d3_color10_space1 --config Configuration/base_config.yaml
& $ProjectPython -B -m Results.phase5_4_implementation.final_acceptance
```

The initial full command, independent audit, full reuse, standalone reuse and acceptance audit all completed with exit 0. Existing baseline, normalization and contrast commands remain available and are exercised by the complete regression suite on isolated fixtures.

## Scientific limitations and stopping boundary

Real images have no paired noise-free ground truth. JPEG artifacts may be present and the physical noise distribution is unknown. Gaussian and salt/pepper fixtures are mathematical controls and may not represent acquisition noise. Native images contain only 960 pixels; smoothing can remove discriminative small structures. Non-radiometric DN values are not temperatures. Relative bright/dark locations are not verified lesions. Synthetic restoration metrics, visual appearance and descriptive retention ratios cannot establish real-world classification performance. Canonical grouping reduces specific image-similarity leakage risks but cannot certify physical-source independence; source provenance includes both UAV and manned-aircraft imagery. No classifier was initialized or trained.

Outstanding Phase 5.4 blockers: **none**. Recommended Phase 5.5 scope, only after explicit researcher authorization: independent background-correction operators with conservative native-resolution scales, tests of broad-field subtraction and preservation of signed/small-pattern information, and separate descriptive comparisons using the existing guards. Combined pipelines, anomaly-region extraction, resizing, features and predictive experiments remain outside that scope. Work stops after Phase 5.4.
