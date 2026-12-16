# Dataset Cleaning Protocol — InfraredSolarModules

**Core Principle:** The original archive (`2020-02-14_InfraredSolarModules.zip`), extracted images (`20,000` `.jpg` files), and `module_metadata.json` remain **permanently immutable**. All cleaning operates strictly via deterministic manifest files referencing `image_id`s—never deleting or editing original files.

---

## 1. Exact Same-Class Duplicate Policy
- **Phase 1 Evidence:** `16` exact binary/pixel duplicate groups (`32` images total: `11` `Shadowing`, `2` `Offline-Module`, `2` `Diode`, `1` `Vegetation`), all byte-for-byte identical (`file_sha256` == `pixel_sha256`).
- **Deterministic Policy:**
  - Group by `pixel_sha256` (verified identical to `file_sha256` for all 22 groups).
  - For groups where all members share the exact same `anomaly_class`, **retain the deterministic representative with the lowest numeric `image_id`** and mark the remaining **`16` excess copies** as `EXCLUDED_EXACT_WITHIN_CLASS_DUP`.
  - Log every excluded copy, its retained representative ID, and its `pixel_sha256` in an exclusion manifest.

## 2. Exact Conflicting-Label Duplicate Policy
- **Phase 1 Evidence:** `6` exact byte-identical pairs (`12` images) carry contradictory labels:
  1. `161` (`Offline-Module`) == `4518` (`Cell-Multi`)
  2. `450` (`Offline-Module`) == `7484` (`Cracking`)
  3. `483` (`Offline-Module`) == `6888` (`Hot-Spot`)
  4. `543` (`Offline-Module`) == `5171` (`Cell`)
  5. `1124` (`Diode`) == `7387` (`Cracking`)
  6. `3915` (`Cell-Multi`) == `7027` (`Cracking`)
- **Deterministic Policy:**
  - **Exclude both conflicting samples** (`12` images) from the primary cleaned benchmark (`EXCLUDED_EXACT_CROSS_CLASS_CONFLICT`).
  - **Do not** manually relabel them or use any model to guess a label.
  - Preserve all `12` images in a dedicated **Ambiguity-Analysis Manifest** for post-hoc inspection and sensitivity reporting.

## 3. Mathematical Verification of Anticipated Cleaned Count (`19,972`)
Verified directly against Phase 1 [Exact_Duplicates.csv](file:///a:/first%20semester%202027/pattern%20recognition/project/dataset/inspection_reports/InfraredSolarModules/Exact_Duplicates.csv):
- Original images: `20,000`
- Excluded excess copies from `16` within-class duplicate pairs (`32 - 16`): `-16`
- Excluded all samples from `6` cross-class conflicting duplicate pairs (`6 × 2`): `-12`
- **Total excluded:** `16 + 12 = 28`
- **Anticipated Primary Cleaned Count:** `20,000 - 28 = 19,972` images (**Verified Exact Match**).

*(Anticipated per-class drops under exact cleaning: `Shadowing` `1056 -> 1045` [-11], `Offline-Module` `827 -> 821` [-2 within, -4 cross], `Diode` `1499 -> 1496` [-2 within, -1 cross], `Vegetation` `1639 -> 1638` [-1], `Cell` `1877 -> 1876` [-1 cross], `Cell-Multi` `1288 -> 1286` [-2 cross], `Cracking` `940 -> 937` [-3 cross], `Hot-Spot` `249 -> 248` [-1 cross]; `Diode-Multi` `175`, `Hot-Spot-Multi` `246`, `Soiling` `204`, `No-Anomaly` `10,000` unchanged.)*

## 4. Immutable Dataset Versions (Design Specification Only — Not Materialized in Phase 3)

| Version ID | Description | Anticipated Size | Usage Role |
|---|---|---:|---|
| `V0_ORIGINAL` | Unmodified 20,000-image archive | `20,000` | Reference baseline for `E0-A` comparison |
| `V1_EXACT_CLEANED` | Exact within-class deduped + exact cross-class conflicts excluded | `19,972` | Intermediate exact-clean version (`E0-B`) |
| `V2_DUP_AWARE_GROUPED` | `V1_EXACT_CLEANED` + high-confidence near-duplicate `group_id` assignments (all retained, constrained to same split) | `19,972` | **Primary Benchmark Dataset (`E0-C`, `E1–E8`)** |
| `V3_CONSERVATIVE_SENSITIVITY` | `V2` with high-confidence cross-class near-duplicate conflicts (e.g., `4` pairs at `RMSE ≤ 1.1`, `dHash ≤ 1`) quarantined | `19,964` (if 4 pairs dropped) | Sensitivity analysis (`E0-D`) |

Every version manifest (`DatasetVersion` contract) must record: `dataset_version_id`, `source_manifest_hash`, `included_image_ids`, `excluded_image_ids`, `original_labels`, `exclusion_reasons`, `duplicate_group_ids`, `file_sha256_map`, `class_counts`, `config_hash`, and `creation_timestamp`.
