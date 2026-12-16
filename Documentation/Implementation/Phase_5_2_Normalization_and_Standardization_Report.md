# Phase 5.2 — Normalization and Standardization

Status: **COMPLETE_AND_VERIFIED**. Scope ends at Phase 5.2; Phase 5.3–5.9 and 6–13 remain locked.

## Recovery and architecture

| Component | Gemini status | Codex action | Final status |
| --- | --- | --- | --- |
| Source data / split / CV / P0 | COMPLETE_AND_VERIFIED | Recomputed fingerprints; retained artifacts | COMPLETE_AND_VERIFIED |
| Seven algorithms | IMPLEMENTED_BUT_UNVERIFIED | Validated equations; tightened invalid input guards | COMPLETE_AND_VERIFIED |
| Imports / CLI / plots | FAILED | Removed circular import; fixed missing Tuple annotation; checked commands | COMPLETE_AND_VERIFIED |
| Configuration | PARTIALLY_IMPLEMENTED | Consolidated three YAML sections and six methods; applied per-pipeline parameters | COMPLETE_AND_VERIFIED |
| Comparison CSV | FAILED (audit finding) | Handled heterogeneous parameter columns | COMPLETE_AND_VERIFIED |
| Real outputs / 18 fitted states | MISSING | Executed authorized train/validation populations and all fold fits | COMPLETE_AND_VERIFIED |
| Reuse / output-byte provenance | MISSING | Added checksum completion marker, output hashes and fail-closed reuse | COMPLETE_AND_VERIFIED |
| Phase 5.2 reports | MISSING | Created technical and handover reports | COMPLETE_AND_VERIFIED |
| Phase 5.3+ | LOCKED | Verified guard and disabled pipelines | LOCKED |

The filesystem audit preceded code edits. Git status/diff/log commands could not run because no `.git` repository exists. A pre-edit archive preserves 273 source/documentation files; `Results/phase5_2_recovery/pre_codex_inventory.json` records their sizes, modification times and SHA-256 values. All 234 previously persisted upstream artifacts were hashed before work. No logs or normalization outputs existed, and no Phase 5.2 technical report was present. The most likely interruption point was after code/test authoring and before successful end-to-end real-data execution; passing tests reported in the prior handover were not reproducible initially.

The existing `DALCore → PreprocessingCore → NormalizationService`, `OperationRegistry`, `PipelineRegistry`, `BasePreprocessingOperation`, `PartitionAwareLoader`, `FitScopeGuard`, `TestSetLock`, typed contracts and visualization core remain in use. New helpers validate source provenance and reuse completed artifact bundles. The independent verification utility is an audit, not an alternative production orchestrator. P0 code and pipeline definition were not changed.

## Methodology reconciliation

Historical Phase 3 documents proposed P0 `/255`, per-image robust scaling (OP-05), 1st/99th percentile clipping (OP-06), and a different phase schedule. The explicit Phase 5.2 handover and verified Phase 5.1 baseline govern this execution: P0 is OP-01A + OP-01, raw 0–255 float32 with scale 1.0; `/255` is N1/OP-01B; N2 is OP-02B; N3 OP-02; N4 OP-04; N5 **training-global** robust scaling is OP-05G; N6 OP-06G and N7 OP-06I use **2nd/98th** percentiles. N4 is the affine-equivalent research P1 arm; the P1 integration alias remains disabled until Phase 5.8. All seven start independently from original native uint8 arrays. No experimental registry entry was executed or promoted to a predictive result. Original labels and canonical assignments were retained; the actual eligible binary counts remain 10,000 Normal and 9,972 Anomaly.

Per-pipeline `steps` parameters in `Configuration/preprocessing_pipelines.yaml` are authoritative; the normalization block supplies defaults when a relevant step parameter is absent. Execution validates the registered operation ID/version and requires exactly one normalization operation per arm. No sequential chain is allowed. Population standard deviation (`ddof=0`), fixed divisor 255, finite epsilon in (0,1), native geometry and zero fallback policy are enforced. Default epsilon is 1e-8. Linear percentiles use rank `(n−1)q`, matching NumPy `method="linear"`; exact 256-bin training histograms avoid quantization error. The supported nearest convention was corrected to NumPy's ties-to-even rule.

## Real dataset results

| Pipeline | Algorithm | Train | Validation | Observed combined range | Train mean | Train std | Validation mean | Validation std | Clipped pixels | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N1_fixed_scale | Fixed /255 | 13965 | 3005 | [0.000000, 1.000000] | 0.618871 | 0.155255 | 0.619453 | 0.154593 | 0 | PASS |
| N2_image_minmax | Per-image min–max | 13965 | 3005 | [0.000000, 1.000000] | 0.642655 | 0.227385 | 0.642846 | 0.227274 | 0 | PASS |
| N3_image_zscore | Per-image Z-score | 13965 | 3005 | [-7.831224, 12.760201] | 0.000000 | 1.000000 | 0.000000 | 1.000000 | 0 | PASS |
| N4_global_zscore | Train-global Z-score | 13965 | 3005 | [-3.986147, 2.454854] | 0.000000 | 1.000000 | 0.003749 | 0.995732 | 0 | PASS |
| N5_global_robust | Train-global median/IQR | 13965 | 3005 | [-3.215686, 1.784314] | -0.121333 | 0.776277 | -0.118423 | 0.772964 | 0 | PASS |
| N6_global_percentile | Train-global P2/P98 | 13965 | 3005 | [0.000000, 1.000000] | 0.575887 | 0.235476 | 0.576617 | 0.234737 | 618794 | PASS |
| N7_image_percentile | Per-image P2/P98 | 13965 | 3005 | [0.000000, 1.000000] | 0.631986 | 0.265662 | 0.632542 | 0.265926 | 576655 | PASS |

All outputs have shape `(40,24)`, one grayscale channel and float32 dtype. There were 0 invalid outputs and 0 fallback events across the actual dataset run. Zero denominator handling is independently exercised by synthetic unit fixtures. Seven pipelines cover 16,970 unique authorized samples each (118,790 new production transformations). The subsequent full reuse run performed **0** new transformations and reused all seven completed bundles. The audit independently recomputed 118,790 formula outputs and matched every little-endian float32 output SHA-256 exactly; these audit recomputations are not counted as new production work.

## Information preservation and parameter stability

Spatial checks use 1,397 deterministic training images and 2,094,592 originally distinct adjacent pixel pairs per pipeline. N1–N5 preserve their order with no new ties; the sampled bright/dark region overlaps and spatial profile correlations are 1.000000. N6 creates 72,640 ties (3.4680% of evaluated distinct pairs), and N7 creates 54,511 (2.6025%); neither reverses local order. These are descriptive preservation measures, not predictive scores.

| Pipeline | Local rank inversions | New adjacent ties | Bright 5% IoU | Dark 5% IoU | Horizontal Pearson | Vertical Pearson |
| --- | --- | --- | --- | --- | --- | --- |
| P0_raw_baseline | 0 | 0 | 1.0 | 1.0 | 1.0 | 1.0 |
| N1_fixed_scale | 0 | 0 | 1.0 | 1.0 | 1.0 | 1.0 |
| N2_image_minmax | 0 | 0 | 1.0 | 1.0 | 1.0 | 1.0 |
| N3_image_zscore | 0 | 0 | 1.0 | 1.0 | 1.0 | 1.0 |
| N4_global_zscore | 0 | 0 | 1.0 | 1.0 | 1.0 | 1.0 |
| N5_global_robust | 0 | 0 | 1.0 | 1.0 | 1.0 | 1.0 |
| N6_global_percentile | 0 | 72640 | 0.932733 | 0.95555 | 0.990968 | 0.990623 |
| N7_image_percentile | 0 | 54511 | 0.996972 | 0.999942 | 0.999162 | 0.998192 |

N3 reduces the standard deviation of between-image means from raw 33.804474 DN to 0.000000 at the reporting precision and makes every nonconstant image's population standard deviation 1. N4 retains between-image differences through a common affine map (between-image mean standard deviation 0.853861 in standardized units). Unit-dependent standard deviations across algorithms must not be compared as if they share a physical scale. The low-contrast training subset and full per-image contrast summaries are recorded in `normalization_information_preservation.csv`.

CV fold means for N4 range from 157.469948 to 158.004953 DN; fitted standard deviations range from 39.427095 to 39.798359 DN. N5 medians are all 164 DN and IQRs range from 51 to 52 DN. N6 lower bounds range from 63 to 65 DN and upper bounds from 226 to 227 DN. These variations were measured without any outer-validation or test contribution.


## Fitted states and leakage verification

| Algorithm | Population | Samples | Direct NumPy reference parameters | Leakage | State SHA-256 |
| --- | --- | --- | --- | --- | --- |
| N4_global_zscore | outer | 13965 | mean=157.812034551; std=39.590116807 | PASS | `2419b286f7492ca5d1f77ae111d5a24da6c6107738cbd9e97e1e9fc65b8f1170` |
| N4_global_zscore | fold_01 | 11172 | mean=157.469948029; std=39.798358759 | PASS | `26c3278e34a3642d7f71a8aa38499cf8185c1eca0d3a0a1506cc75dd82acec62` |
| N4_global_zscore | fold_02 | 11172 | mean=157.627355125; std=39.493917499 | PASS | `644326ffdaa8cf7a2b6970c9ca1addbffc38e24b26657f9a5e0a3c019308352a` |
| N4_global_zscore | fold_03 | 11173 | mean=157.976353244; std=39.554192593 | PASS | `7f95384d70c5ca418a125e2eab90f822cdc6e09b6bf4bed671a22ee71a4d342d` |
| N4_global_zscore | fold_04 | 11171 | mean=158.004953115; std=39.427094870 | PASS | `50cd344d34f825106e834b7baa73d146a801712b9be27b70919c8c4e97d67e2a` |
| N4_global_zscore | fold_05 | 11172 | mean=157.981565801; std=39.672823401 | PASS | `7df35a11f0fff314441dafc4dccf8f31540fa64bfeb68cb73539a03e23b17974` |
| N5_global_robust | outer | 13965 | q25=134.000000000; median=164.000000000; q75=185.000000000; iqr=51.000000000 | PASS | `fca7b98928b6b2963eb28e7e330deeef31a49b4360a46363c7eac4bb94ae5dd2` |
| N5_global_robust | fold_01 | 11172 | q25=133.000000000; median=164.000000000; q75=185.000000000; iqr=52.000000000 | PASS | `4f41c7b08776efa1cfaad80952700477fd924d7c1ca6c33d21c4bde8806b5da2` |
| N5_global_robust | fold_02 | 11172 | q25=133.000000000; median=164.000000000; q75=185.000000000; iqr=52.000000000 | PASS | `0e3028e0067cc08b4e4eac2a441ac0fadc6e51ec75eeb06cf62d001b988011a3` |
| N5_global_robust | fold_03 | 11173 | q25=134.000000000; median=164.000000000; q75=185.000000000; iqr=51.000000000 | PASS | `f4696b4951df1aeac3196fa33f896501eace3d969041157db79a4cf8d0f95234` |
| N5_global_robust | fold_04 | 11171 | q25=134.000000000; median=164.000000000; q75=185.000000000; iqr=51.000000000 | PASS | `5742a2a1c1fedd504c665476db38354552e6ddd86583572fc02dd900fcb179f2` |
| N5_global_robust | fold_05 | 11172 | q25=134.000000000; median=164.000000000; q75=186.000000000; iqr=52.000000000 | PASS | `df32410a30069d52e6f0acbfdc026405a28d89c986ee195aa6c61d7107d385c5` |
| N6_global_percentile | outer | 13965 | p_low_value=64.000000000; p_high_value=227.000000000; p_span=163.000000000 | PASS | `90eda3b2f274b04bf6feda61a045447b0cf544c9877c9027c68bbb2ca0934195` |
| N6_global_percentile | fold_01 | 11172 | p_low_value=63.000000000; p_high_value=226.000000000; p_span=163.000000000 | PASS | `e4f574d8c9b660e672b301cf7d91239e13701deb69c1c9dbb70276fe150c78be` |
| N6_global_percentile | fold_02 | 11172 | p_low_value=65.000000000; p_high_value=227.000000000; p_span=162.000000000 | PASS | `3b9a0df675b75e2c9d5195aed0fe95cbfe69a43b9287d2414d44a8bf3889decb` |
| N6_global_percentile | fold_03 | 11173 | p_low_value=65.000000000; p_high_value=227.000000000; p_span=162.000000000 | PASS | `b12deffc2d06b50f879d881a2809a62491ab659acbee99f3e8567d41075c2eca` |
| N6_global_percentile | fold_04 | 11171 | p_low_value=65.000000000; p_high_value=227.000000000; p_span=162.000000000 | PASS | `75ea6b2c1bc4b50c0a2338447153e54deed813bc81de119e838f4469dbc1f9a1` |
| N6_global_percentile | fold_05 | 11172 | p_low_value=64.000000000; p_high_value=227.000000000; p_span=163.000000000 | PASS | `3eaa981afd7812d0e5f5725702c0449290c99d1afc81cec60c4a40fda3f28fff` |

Fitted parameter reference comparisons use absolute tolerance 1e-10. Every state contains operation/version, dataset/split/CV fingerprints, authorized population fingerprint, sample/pixel counts, parameters, numerical conventions, configuration fingerprint and canonical state fingerprint. Outer validation and test contribute zero fitting pixels; each CV state uses only its own fold-training IDs. No outer-training state is reused in CV. Compatible complete states are read and verified without rewriting; corrupted states fail closed.

## Automated tests and numerical checks

Original source inventory: 52 prior-phase tests plus 4 Gemini Phase 5.2 tests. Initial direct Phase 5.2 run: one loader error, no actual algorithm tests executed, exit 1. Initial full run: 52 reported test entries, 50 passed and 2 errors, 0 skipped, exit 1, 307.126 seconds; an import-error entry replaced the five acquisition tests. After fixing import order, 4 Phase 5.2 tests ran with 3 passes and one visualization error (38.627 seconds). The missing `Tuple` annotation and comparison writer defect were repaired.

Final command: `C:\Users\seyas\AppData\Local\Programs\Python\Python312\python.exe -B -m unittest discover -s Tests -v`.
Discovered: **65**; passed: **65**; failed: **0**; errors: **0**; skipped: **0**; exit: **0**; unittest execution time: **1401.492 s**; measured subprocess wall time: **1404.822 s**. All original 56 test methods remain, including all 52 pre-Phase-5.2 methods. Nine new regression methods add direct formula checks, invalid-fit rejection, zero and near-zero variance, nonfinite configuration checks, quantile tie handling, fresh-process import checks, every-fold leakage rejection, manifest tampering rejection before decode, test-loader rejection, and independent pipeline configuration/chain rejection. The original integration test now also verifies checksum corruption rejection, compatible partial-bundle repair, full reuse accounting and P0 CLI compatibility. No test was weakened; its expected artifact count increased from 11 to 13 to include reuse evidence.

Numerical tolerances: synthetic float32 formula checks `rtol=0, atol=1e-6`; float64 histogram/parameter checks absolute 1e-10; affine reconstruction maximum error threshold 1e-3 raw DN. Production output hash verification is exact. Shape/channel/dtype, source immutability, finite values, negative standardized outputs, clipping counts and division guards are checked. NaN/Inf and invalid geometry/dtypes are rejected. Existing dependency deprecation warnings are recorded in logs; they did not affect test results.

After the full suite, visual inspection identified overlapping title/column labels in the 12-class grid. Only that figure's title spacing was adjusted; the seven-pipeline end-to-end integration test was rerun and passed: **1 test, 0 failures/errors/skips, exit 0, 156.344 s** (159.732 s subprocess wall time). The main figure was regenerated from the existing normalized training samples and 12 hash-verified raw training representatives, then visually inspected. All 12 main PNGs were reviewed and pass image-file validation. Prior-phase plotting source remains unchanged.

## Integrity

| Verification | Expected | Actual | Status |
| --- | --- | --- | --- |
| Normalization algorithms | 7 | 7 | PASS |
| Training per pipeline | 13965 | 13965 | PASS |
| Validation per pipeline | 3005 | 3005 | PASS |
| Unique authorized images | 16970 | 16970 | PASS |
| Production transformation coverage | 118790 | 118790 | PASS |
| Independent output hash checks | 118790 | 118790 | PASS |
| Stateful fitted artifacts | 18 | 18 | PASS |
| Experimental test accesses | 0 | 0 | PASS |
| Modified original labels | 0 | 0 | PASS |
| Modified source images | 0 | 0 | PASS |
| RGB conversions | 0 | 0 | PASS |
| Production augmentation | 0 | 0 | PASS |
| Trained models | 0 | 0 | PASS |
| P0 fingerprint | Unchanged | Unchanged | PASS |
| Existing upstream artifacts | Unchanged | 234 unchanged hashes | PASS |

| Artifact | Verified SHA-256 |
| --- | --- |
| dataset_version_fingerprint | `47c5db520d1d7281e9bb67ef2a669a7a1ce6d2ca474d6ac539164c6f2e16c2e4` |
| split_fingerprint | `12a79961ab5d040ef357eade7e6256b9659be2faa4c9cbae7b61dd461c8e809a` |
| cv_fingerprint | `b6fb217cfdc28e90ec24f4a7f0094f7660ecb68b57d71590d25548fe89b1abb6` |
| foundation_fingerprint | `36ac8cce851573bfe38e369199438d1b4f5accca3c9f7ca2c7979a1651e8126b` |
| original_archive_sha256 | `b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e` |
| original_annotation_sha256 | `937345ea4b8bd37f0ca9f52cbb3f3e996b667943080bf3ed8b776b186ae2cec3` |
| p0_pipeline_fingerprint | `ac276bc4392958e9c5e05ed18e5a23078ca681495e0729e111a8101b5814749c` |
| p0_preprocessing_fingerprint | `4d22bfe14e9df37545d099899f301d31885d539bf8f64f58e803aa4392fe14ba` |

The archive and all 20,000 JPEG byte hashes are verified administratively, including locked test files; no test pixels are decoded for preprocessing or fitting. The annotation bytes match the immutable archive member. Dataset/split/CV/foundation/P0 fingerprints are recomputed from persisted content and canonical DAL definitions, not merely copied from `.sha256` tokens. Existing P0 artifacts and all prior processed artifacts remain byte-for-byte unchanged.

## Artifacts and reproducibility

Each of seven pipeline folders contains the requested 11 manifests/audits, plus `comparison_payload.json` and `artifact_checksums.json`; N4–N6 each add six fitted-state JSON files. The numerical manifests include sample output hashes. No full normalized image caches or JPEG copies are written. Plot payloads contain only training display samples and deterministic histogram samples. Completion checksums are written last. Missing compatible outputs can be repaired; mismatched configurations, implementation hashes or corrupted completed artifacts are rejected. `.sha256` preprocessing values are canonical semantic fingerprints; the separate checksum inventory hashes actual file bytes.

The main `normalization_comparison/` contains eight comparison tables/report files, an execution summary, source integrity audit and 12 training-only PNG figures. A single-pipeline CLI request writes its comparison to `normalization_comparison/selected/<pipeline>/` so it cannot replace the consolidated comparison. Original P0, version, split, CV, cleaning, inspection and foundation artifacts were reused. No Gemini normalization artifacts existed to reuse on arrival. New normalization outputs were subsequently reused successfully.

All **109** pipeline/state files retained identical SHA-256 values and modification timestamps across the full reuse and single-N4 runs. A one-off audit initially used Windows' case-insensitive `N*` glob, which also included 22 intentionally regenerated comparison files and produced a scope-error failure. The corrected audit selects the seven explicit pipeline IDs and passes; the snapshot and superseded scope-error details are retained. This was an audit-scope correction, not artifact repair. The single-N4 command has exit 0, covers 16,970 samples, reuses its six fitted states, and performs zero new transformations.

The final acceptance sweep confirms 234 upstream artifacts and 71 protected source files unchanged, all later phases blocked, exactly 18 states and 109 pipeline/state files, and no test preprocessing manifests or full normalized image/model caches in the normalization bundles. Full evidence is in `Results/phase5_2_recovery/final_acceptance.json`.

Comparison fingerprint: `bbd2543c8bab55898af94a089009296e797d46ce29f0cb3e0929941a67e5ae81` (identical initial/reuse runs).
Full run runtime: **277.5519 s**; peak traced memory: **1050.6694 MiB**.
Reuse runtime: **143.0077 s**; peak traced memory: **414.6101 MiB**.
Independent output audit: **170.2178 s**, **267.9895 MiB** peak traced memory.

| Pipeline | Analysis runtime (s) | Process traced peak so far (MiB) | Fallback events | Invalid outputs |
| --- | --- | --- | --- | --- |
| N1_fixed_scale | 16.4893 | 431.8862 | 0 | 0 |
| N2_image_minmax | 17.8071 | 535.0284 | 0 | 0 |
| N3_image_zscore | 18.7177 | 638.1338 | 0 | 0 |
| N4_global_zscore | 18.7582 | 751.6889 | 0 | 0 |
| N5_global_robust | 17.8922 | 854.8184 | 0 | 0 |
| N6_global_percentile | 18.3947 | 957.9562 | 0 | 0 |
| N7_image_percentile | 24.1158 | 1050.6694 | 0 | 0 |

## Files changed

Created source/documentation files:

- `DAL/Data_Preprocessing/Normalization/normalization_artifact_reuse.py`
- `DAL/Data_Preprocessing/Normalization/normalization_integrity.py`
- `Documentation/Implementation/Phase_5_2_Codex_Handover_Report.md`
- `Documentation/Implementation/Phase_5_2_Normalization_and_Standardization_Report.md`
- `Tests/test_phase5_2_recovery.py`
- `Utilities/verify_phase5_2_outputs.py`

Modified existing source/documentation files:

- `RUN.py`
- `Configuration/base_config.yaml`
- `Configuration/schema_validator.py`
- `Contracts/feature_contracts.py`
- `Tests/test_phase5_2_normalization.py`
- `Visualization/data_and_feature_plots.py`
- `DAL/Data_Preprocessing/Normalization/fixed_range_scaling.py`
- `DAL/Data_Preprocessing/Normalization/global_percentile_normalization.py`
- `DAL/Data_Preprocessing/Normalization/global_robust_scaling.py`
- `DAL/Data_Preprocessing/Normalization/global_zscore.py`
- `DAL/Data_Preprocessing/Normalization/normalization_reporter.py`
- `DAL/Data_Preprocessing/Normalization/normalization_service.py`
- `DAL/Data_Preprocessing/Normalization/normalization_state_repository.py`
- `DAL/Data_Preprocessing/Normalization/normalization_statistics.py`
- `DAL/Data_Preprocessing/Normalization/per_image_minmax.py`
- `DAL/Data_Preprocessing/Normalization/per_image_percentile_normalization.py`
- `DAL/Data_Preprocessing/Normalization/per_image_zscore.py`
- `DAL/Data_Preprocessing/Pipeline_Management/__init__.py`
- `Documentation/Architecture/Implementation_Roadmap.md`

Generated data/audit files are under the seven normalization folders, `normalization_comparison/`, and `Results/phase5_2_recovery/`. The latter holds the preserved source archive, inventories, test logs/results, first-run/reuse summaries, CLI logs, output verification and artifact reuse comparison. No commits, pushes, branch switches, package installations or source data changes occurred.

## Exact PowerShell commands

```powershell
Set-Location 'A:\first semester 2027\pattern recognition\project'
$Phase52Python = 'C:\Users\seyas\AppData\Local\Programs\Python\Python312\python.exe'
& $Phase52Python -B -m unittest discover -s Tests -v
& $Phase52Python -B RUN.py --mode preprocess-normalization --config Configuration/base_config.yaml
& $Phase52Python -B RUN.py --mode preprocess-normalization --pipeline N4_global_zscore --config Configuration/base_config.yaml
& $Phase52Python -B -m Utilities.verify_phase5_2_outputs
# Existing P0 command, verified in the isolated integration fixture:
& $Phase52Python -B RUN.py --mode preprocess-baseline --config Configuration/base_config.yaml
```

`python` was absent from this shell's PATH, and the discovered `py` launcher could not execute. The existing Python 3.12.10 installation was used directly. No installation was needed. The baseline CLI was tested on the isolated fixture so the already verified real P0 artifact bundle could remain untouched.

## Scientific limitations and stopping boundary

- Non-radiometric, quantized, lossy-source 8-bit infrared JPEGs: values are digital numbers, not Celsius or absolute temperatures.
- Similarity groups control image identity and accepted near-duplicate leakage; absent farm/flight/module metadata prevents certifying physical-source independence. Broader non-canonical similarity remains documented by Phase 4.8.
- Per-image centering/scaling removes between-image brightness or contrast cues. Percentile clipping creates ties and discards extrema; local bright/dark top-k overlap is tie-sensitive. No normalization winner or classification improvement is claimed.
- Population moments and tabulated quantiles are exact over the authorized pixels, accumulated in float64 then reported to six decimals. Histogram plots use deterministic pixel subsamples; spatial preservation metrics use at most 1,500 deterministic training images, with counts recorded. Pearson intensity correlation is not rank correlation; separate local order reversal/tie counts are provided.
- Z-score and robust image panels use the explicitly labelled fixed display window [-3,3]; this saturates the display only. Stored output hashes describe unbounded numeric values. All exploratory figures use training data only; validation statistics appear in audit tables.
- Peak memory uses Python tracemalloc, not total OS RSS. Pipeline peaks are process-wide high-water marks up to that point, not independent per-pipeline allocations. Runtime varies with filesystem caching and instrumentation.
- The workspace has no Git history. Exact Gemini authorship and its claimed 28-file diff cannot be established; timestamp/content attribution is evidence-based inference. Its mathematical code and core architecture were retained.


Remaining blockers: **none within Phase 5.2**. Recommended next scope, only after explicit researcher authorization: Phase 5.3 contrast-enhancement operators under the existing registry/guards, with separate native-input arms, source-preservation audits, training-only exploratory comparisons and synthetic numerical tests. Do not select a classifier winner or change normalization based on these descriptive results. No Phase 5.3 operation was implemented or executed in this recovery.
