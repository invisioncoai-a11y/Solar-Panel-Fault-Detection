# Phase 4.6 Near-Duplicate Detection, Multi-Signal Verification & Leakage-Aware Group Construction Report

**Workspace:** `A:\first semester 2027\pattern recognition\project`  
**Authorized Scope:** Phases `1`, `2`, `3`, `4.1`, `4.2`, `4.3`, `4.4`, `4.5`, `4.6` ONLY (`4.7+` and `5–13` remain strictly locked)

---

## 1. Executive Summary
Phase 4.6 implements an exhaustive, label-independent, multi-signal near-duplicate audit and conservative connected-component grouping system inside [Near_Duplicate_Detection](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/__init__.py). Evaluating **all `199,990,000` unordered pairs** of Population A (`original_20000`) and **`199,430,406` unordered pairs** of Population B (`eligible_19972`) via exact blocked `float64` matrix multiplication + overflow-safe `int64` verification in **`8.7646s`**, Phase 4.6 discovered **`7,364` non-exact pairs** at `RMSE <= 5.0` in Original `20000` (and **`7,359`** in Eligible `19972`, after skipping `22` already-resolved exact duplicates and isolating `5` pairs involving Phase 4.5-excluded `Shadowing` copies).

Applying multi-signal gating (**Pixel RMSE/MAE/MaxAbsDiff, Wang et al. SSIM (`win_size=7`, `data_range=255`), NCC, and 64-bit `aHash`/`dHash`/`pHash`**) stratifies Eligible candidates into **`13` Tier 1 High-Confidence Near-Identity**, **`148` Tier 2 Probable Similarity**, and **`7,198` Tier 3 Ambiguous Low-Contrast Similarity** pairs. Using the recommended primary policy `conservative_multisignal_v1`, the `19,972` eligible samples partition into **`19,959` candidate groups** (`19,947` singletons, **`12` non-singleton groups**, largest size **`3`**, `4` mixed-label cross-binary groups, `0` excluded-sample bridge edges, **`100%` group consistency validation passed**). Zero samples were deleted, excluded, relabeled, materialized, or split.

---

## 2. Architecture Reuse & Implemented Modules (`DAL/Data_Cleaning/Near_Duplicate_Detection/`)
- Reused centralized contracts ([Contracts/dataset_contracts.py](file:///a:/first%20semester%202027/pattern%20recognition/project/Contracts/dataset_contracts.py)), Phase 4.2 loader/validator ([image_loader.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Dataset_Loading/image_loader.py), [manifest_validator.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Dataset_Inspection_and_Validation/manifest_validator.py)), config/phase guards ([schema_validator.py](file:///a:/first%20semester%202027/pattern%20recognition/project/Configuration/schema_validator.py), [phase_guard.py](file:///a:/first%20semester%202027/pattern%20recognition/project/Utilities/phase_guard.py)), and strictly decoupled [VisualizationCore](file:///a:/first%20semester%202027/pattern%20recognition/project/Visualization/visualization_core.py).
- Note on dependencies: `scikit-image` and `torch` are not installed in the active environment; therefore Wang et al. (2004) SSIM (`win_size=7`, `mode='reflect'`, `data_range=255`, `pad=3` interior crop) was implemented purely in `numpy` + `scipy.ndimage.uniform_filter` with `0` extra runtime dependencies.

| Module | Responsibility | Key Symbols |
| --- | --- | --- |
| [resolution_manifest_validator.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/resolution_manifest_validator.py) | Verifies Phase 4.1–4.5 manifests & independently recomputes `policy_fingerprint` | `LoadedResolutionBundle`, `validate_and_load_resolution_state` |
| [similarity_config_validator.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/similarity_config_validator.py) | Runtime validation of geometry, SSIM `win_size=7`, `data_range=255`, and policy keys | `validate_similarity_runtime_config` |
| [native_image_cache.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/native_image_cache.py) | Single-pass `(20000, 40, 24) uint8` cache (`19.2 MB` / `63.09s`) | `NativeImageCache`, `build_native_image_cache` |
| [pixel_distance_metrics.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/pixel_distance_metrics.py) | Signed `int64` RMSE, MAE, MaxAbsDiff, equality & `<=1/2/5` intensity ratios | `compute_pixel_distance_metrics`, `compute_batch_pixel_distances` |
| [structural_similarity_metrics.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/structural_similarity_metrics.py) | Exact SSIM (`win_size=7`, `data_range=255`) & constant-safe NCC | `compute_structural_metrics`, `compute_batch_structural_metrics` |
| [perceptual_hash_metrics.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/perceptual_hash_metrics.py) | 64-bit `aHash`, `dHash`, `pHash` via transient LANCZOS thumbnails + batch Hamming | `precompute_perceptual_hash_table`, `compute_batch_hash_metrics` |
| [candidate_pair_discovery.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/candidate_pair_discovery.py) | Exhaustive `float64` blocked GEMM + exact `int64` filter (`block_size=512`, `0` FN) | `CandidateDiscoveryOutput`, `discover_candidate_pairs` |
| [transformation_similarity_analyzer.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/transformation_similarity_analyzer.py) | Isolated `hflip`, `vflip`, `rot180`, global intensity offset, and `1px` translation audit | `run_transformation_similarity_audit` |
| [similarity_pair_verifier.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/similarity_pair_verifier.py) | Multi-signal scoring & Tier 1..4 classification | `verify_candidate_pairs`, `classify_similarity_tier` |
| [similarity_conflict_analyzer.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/similarity_conflict_analyzer.py) | Cross-class & cross-binary audit (`517` cross-class, `509` cross-binary in Eligible) | `analyze_similarity_conflicts`, `build_similarity_conflict_markdown` |
| [threshold_sensitivity_analyzer.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/threshold_sensitivity_analyzer.py) | Sweeps RMSE `[0.5..5.0]`, SSIM `[0.95..0.999]`, hashes `[0..6]`, and 3 policy families | `run_threshold_sensitivity_and_policy_comparison` |
| [similarity_graph_builder.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/similarity_graph_builder.py) | Undirected deduplicated graph edge builder (`NDE_<sha256[:12]>`) | `build_similarity_graph_edges`, `policy_accepts_verification` |
| [connected_component_grouper.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/connected_component_grouper.py) | Union-Find groups (`NDG_<sha256[:12]>`), BFS diameter, Tarjan bridges, excluded-bridge & minority impact | `build_connected_component_groups`, `detect_excluded_sample_bridges` |
| [group_consistency_validator.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/group_consistency_validator.py) | Verifies all 13 invariant checks (`passed=True`, `0` violations) | `validate_group_consistency` |
| [near_duplicate_reporter.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/near_duplicate_reporter.py) | Compatibility guard + atomic write of 28 artifacts & `alternative_policies/` | `persist_near_duplicate_artifacts` |
| [near_duplicate_service.py](file:///a:/first%20semester%202027/pattern%20recognition/project/DAL/Data_Cleaning/Near_Duplicate_Detection/near_duplicate_service.py) | 23-step Phase 4.6 orchestrator + canonical fingerprints + CLI formatting | `NearDuplicateAuditService`, `format_near_duplicate_summary_console` |

---

## 3. Mathematical Reconciliation With Phase 1
- **Original Population (`20,000`):** Phase 4.6's exhaustive `float64` + exact `int64` search matched Phase 1's counts across `RMSE <= 1.0` (**`4` pairs**), `RMSE <= 2.0` (**`69` pairs**), and `RMSE <= 5.0` (**`7,364` non-exact pairs**, after skipping `22` exact duplicate pairs).
- **Precision Clarification on `504` vs `505` (`RMSE <= 3.0`) & `5687/15571`:** Phase 1 used `float32` GEMM subtraction, introducing $\pm 1\text{–}3\text{ SSE}$ floating cancellation:
  - Pair `5687/15571`: Exact `int64` SSE is `203` ($\sqrt{203/960} = 0.459846$, vs Phase 1 `0.4587`).
  - Pair `11642/11644`: Exact `int64` SSE is `8643` ($\sqrt{8643/960} = 3.000521 > 3.0$), explaining Phase 1's `505` vs exact `504` at `RMSE <= 3.0`.
- **Original vs Eligible (`19,972`):** Removing the `28` Phase 4.5-excluded images excludes only `5` Tier-3 pairs (`2973/15563`, `3449/3556`, `2973/3312`, `2956/3539`, `3087/12521` at `RMSE = 3.97–4.91`), yielding `7,359` eligible pairs and **`0` excluded-sample bridge edges** under `conservative_multisignal_v1`.

---

## 4. Real Dataset Execution Summary (`original_20000` & `19,972` Eligible)
- **Command:** `python RUN.py --mode detect-near-duplicates --config Configuration/base_config.yaml` (`EXIT=0`)
- **Output Directory:** [near](file:///a:/first%20semester%202027/pattern%20recognition/project/dataset/processed/duplicate_audit/original_20000/near) (`28` top-level files, `3` alternative policy dirs, `18` PNGs)
- **Audit Fingerprint / Grouping Fingerprint:** `d33793a058ac56c7d641d7cc9a7e2384c28bf5476f50f4be5ce54ca4c6092fa6` / `559e78ca3faa86dd7f50772a3f4541e93a0aa5f701c1997e1af6afa882bf3836`
- **Runtime / Peak Traced Memory:** `186.0306s` total (`63.0864s` cache + `8.7646s` exhaustive GEMM) / `714.0084 MB` (`tracemalloc.get_traced_memory`, CPU)
- **Normal-vs-Anomaly Tier 1 Conflicts (`4` pairs, preserved intact & kept together per component):** `5687/15571` (`Cell` vs `No-Anomaly`, `RMSE=0.4598`, `SSIM=0.9973`), `1448/16999` (`Diode` vs `No-Anomaly`, `0.4666`, `0.9980`), `1594/13046` (`Diode` vs `No-Anomaly`, `0.5664`, `0.9977`), `4616/10147` (`Cell-Multi` vs `No-Anomaly`, `1.0973`, `0.9945`).
- **Minority Classes (`Diode-Multi` `175`, `Soiling` `204`, `Hot-Spot-Multi` `246`, `Hot-Spot` `248`):** `0` samples grouped (`0.0%` independent-group reduction) under `conservative_multisignal_v1`, preserving full feasibility for Phase 4.8 `StratifiedGroupKFold`.
- **Policy Comparison (`Eligible_19972`):**
  - `rmse_le_5_0_only`: `7,359` edges -> `largest=1,839`, `1,685,151` transitive excess pairs (unusable collapse).
  - `rmse_le_2_0_only`: `69` edges -> `34` groups, `largest=7`, `33` excess pairs (admits smooth `No-Anomaly` panels).
  - `balanced_ssim_rmse_v1`: `41` edges -> `24` groups, `largest=7`, `20` excess pairs.
  - **`conservative_multisignal_v1` (Recommended Candidate):** **`13` edges -> `19,959` groups (`12` non-singletons, `largest=3`, `4` mixed-label, `1` transitive excess pair `NDG_5b1e4b30e91d` `[11019, 11021, 11025]`)**.
  - `strict_multisignal_v1`: `4` edges -> `4` non-singletons (`largest=2`), misses valid `1.5–2.0` pairs.

---

## 5. Verification, Tests & Recommended Next Step
- **Automated Tests:** `python -m unittest discover -s Tests -v` passed **`34` tests in `131.739s`** (`OK`, zero failures/skips).
- **Recommended Next Step:** Researcher approval of candidate grouping policy `conservative_multisignal_v1`, then proceed to **Phase 4.7 — Dataset Versioning & Materialization (`clean_19972`)**.
