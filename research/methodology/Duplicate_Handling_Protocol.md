# Duplicate and Near-Duplicate Handling Protocol

## 1. Multi-Signal Similarity Framework
Because `24 × 40` images contain only `960` pixels and smooth `No-Anomaly` panels can exhibit low Euclidean RMSE purely by being uniform gray rectangles (Phase 1 observed `7,364` pairs at `RMSE ≤ 5.0`, some with `dHash` Hamming distance `12–20`), no single loose metric may define duplicates. The protocol combines six deterministic, non-ML signals:

1. **Binary `file_sha256`:** Cryptographic identity of JPEG byte stream.
2. **Decoded `pixel_sha256`:** Bit-exact identity of `uint8` `[40, 24]` decoded pixel array.
3. **Perceptual `aHash` (64-bit) & `dHash` (64-bit):** Structural gradient/intensity fingerprint insensitive to minor JPEG recompression.
4. **Pixel `RMSE` & `MaxAbsDiff`:** Magnitude of pixel-level discrepancy (`uint8` `[0, 255]`).
5. **Structural Similarity (`SSIM`, `win_size=7` on `24×40`):** Local luminance, contrast, and structural correlation.
6. **Conservative Geometric Transform Check:** Exact/sub-1.0-RMSE checks under `hflip`, `vflip`, `rot180` (Phase 1 already verified `0` pairs at `RMSE ≤ 1.0`).

## 2. Four-Tier Similarity Taxonomy

| Tier | Deterministic Criteria | Anticipated Phase 1 Scope | Action in `V2_DUP_AWARE_GROUPED` |
|---|---|---|---|
| **Tier 1: Confirmed Exact Duplicates** | `pixel_sha256` identical (or `file_sha256` identical) | `22` pairs (`16` within-class, `6` cross-class) | Within-class: keep lowest ID, exclude excess; Cross-class: exclude both to Ambiguity Manifest |
| **Tier 2: High-Confidence Near-Duplicates** | Non-identical `pixel_sha256` AND (`RMSE ≤ 2.0` AND `dHash_dist ≤ 2` AND `SSIM ≥ 0.98`) | Includes the `4` sub-1.1-RMSE Normal/Anomaly conflicts (`5687/15571`, `1448/16999`, `1594/13046`, `4616/10147`) + true recompressions | Assign connected components to a shared `duplicate_group_id` so they **never cross splits**; cross-class Tier-2 conflicts additionally flagged for `V3` sensitivity exclusion |
| **Tier 3: Ambiguous Similarity Candidates** | `2.0 < RMSE ≤ 3.5` with `dHash_dist ≤ 4` (or `RMSE ≤ 2.0` with high `dHash_dist > 2` on flat uniform panels) | Subset of the `505` pairs (`RMSE ≤ 3.0`) | Retained as distinct samples; optionally tested in sensitivity grouping |
| **Tier 4: Distinct Visually Similar Modules** | `RMSE > 3.5` (or `RMSE ∈ (2.0, 5.0]` with `dHash_dist > 4` & `SSIM < 0.95`) | Majority of the `7,364` `RMSE ≤ 5.0` pairs | Do **NOT** exclude or merge (`7,364`-pair exclusion would falsely purge ~17% of legitimate uniform modules) |

## 3. Connected-Component Grouping Rule
High-confidence Tier 2 pairs form an undirected graph $G = (V, E)$ over `V1_EXACT_CLEANED`; connected components define atomic `DuplicateGroup` units assigned to a single split partition. Singletons receive unique single-member group IDs.
