# DAL Foundation Verification Report (Phases 4.1-4.9)

## 1. End-to-End Verification Status

- **Overall Status:** `COMPLETED_AND_VERIFIED`
- **Clean Dataset Version:** `clean_19972` (`19,972` eligible, `28` excluded from `20,000`)
- **Split Version:** `clean_19972_group_stratified_70_15_15_seed42_v1` (`train=13,965`, `validation=3,005`, `test=3,002`)
- **CV Folds Verified:** `5` (strictly outer-train only)

## 2. Gate Matrix

| Gate | Passed |
| :--- | :--- |
| `source_integrity_passed` | `True` |
| `cleaning_integrity_passed` | `True` |
| `grouping_integrity_passed` | `True` |
| `splitting_integrity_passed` | `True` |
| `cv_integrity_passed` | `True` |
| `test_lock_active` | `True` |
| `reproducibility_verified` | `True` |
| `all_checks_passed` | `True` |

## 3. Similarity Group & Stratification Summary

- **Total Similarity Groups:** `19,959` (`12` multi-member, `4` mixed-label, `13` accepted edges)
- **Max Class Proportion Deviation:** `0.002436` (tolerance: `0.015`)

## 4. Cryptographic Fingerprints

- **`original_archive_sha256`:** `b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e`
- **`original_manifest_fingerprint`:** `ade056fd8f8474462761b9f606287bebbcad1f3f5d9cf540611cdc3d27300263`
- **`exact_audit_fingerprint`:** `74997a60375b108a440dc015c55336a43d39b67496c3a5da082cbef70e7cb7c7`
- **`cleaning_policy_fingerprint`:** `b0ad4780f6ec07e23838f0e67c53edf7fbcf9f271a239440da687b21cbe38578`
- **`near_audit_fingerprint`:** `d33793a058ac56c7d641d7cc9a7e2384c28bf5476f50f4be5ce54ca4c6092fa6`
- **`candidate_grouping_fingerprint`:** `559e78ca3faa86dd7f50772a3f4541e93a0aa5f701c1997e1af6afa882bf3836`
- **`dataset_version_fingerprint`:** `47c5db520d1d7281e9bb67ef2a669a7a1ce6d2ca474d6ac539164c6f2e16c2e4`
- **`split_fingerprint`:** `12a79961ab5d040ef357eade7e6256b9659be2faa4c9cbae7b61dd461c8e809a`
- **`cv_fingerprint`:** `b6fb217cfdc28e90ec24f4a7f0094f7660ecb68b57d71590d25548fe89b1abb6`
- **`foundation_fingerprint`:** `36ac8cce851573bfe38e369199438d1b4f5accca3c9f7ca2c7979a1651e8126b`

## 5. Runtime Environment

- **Python:** `3.12.10` (`CPython`)
- **OS:** `Windows 11` (`AMD64`)
- **Device:** `cuda` (CPUs: `24`)
