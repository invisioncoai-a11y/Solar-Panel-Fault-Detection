# Exact Duplicate Resolution and Label Conflict Quarantine Summary

## 1. Policy Overview and Provenance

- **Dataset Version:** `original_20000`
- **Cleaning Policy Version:** `ism_exact_cleaning_shared_v1`
- **Shared Benchmark Policy (Multiclass + Binary):** `True`
- **Same-Class Representative Strategy:** `lowest_original_numeric_image_id`
- **Cross-Class Conflict Policy:** `exclude_all_to_ambiguity_manifest`
- **Cross-Binary Conflict Policy:** `exclude_all_to_ambiguity_manifest`
- **Phase 4.2 Manifest Fingerprint:** `ade056fd8f8474462761b9f606287bebbcad1f3f5d9cf540611cdc3d27300263`
- **Phase 4.4 Audit Fingerprint:** `74997a60375b108a440dc015c55336a43d39b67496c3a5da082cbef70e7cb7c7`
- **Phase 4.5 Policy Fingerprint:** `b0ad4780f6ec07e23838f0e67c53edf7fbcf9f271a239440da687b21cbe38578`

## 2. Dataset Count Reconciliation

| Metric | Count | Percentage of Original |
| --- | ---: | ---: |
| Original Immutable Samples | 20000 | 100.00% |
| Unaffected Samples Retained (`RETAIN_UNAFFECTED`) | 19956 | 99.78% |
| Same-Class Representatives Retained (`RETAIN_EXACT_REPRESENTATIVE`) | 16 | 0.08% |
| Redundant Exact Copies Excluded (`EXCLUDE_REDUNDANT_EXACT_COPY`) | 16 | 0.08% |
| Multiclass Conflict Samples Quarantined (`EXCLUDE_MULTICLASS_LABEL_CONFLICT`) | 12 | 0.06% |
| Binary Conflict Samples Quarantined (`EXCLUDE_BINARY_LABEL_CONFLICT`) | 0 | 0.00% |
| **Total Eligible Samples Retained** | **19972** | **99.86%** |
| **Total Samples Logically Excluded** | **28** | **0.14%** |

## 3. Category A — Same-Class Exact Duplicate Representative Selections

Processed `16` Category A groups using deterministic lowest numeric `original_image_id` retention.

| Group ID | Class | Binary ID | Members | Retained ID | Excluded ID(s) |
| --- | --- | ---: | ---: | --- | --- |
| `EDG_1285cc9fdc3a` | Shadowing | 1 | 2 | `2908` | `3539` |
| `EDG_15a251d4e1f0` | Shadowing | 1 | 2 | `2860` | `3479` |
| `EDG_2e95dc718497` | Diode | 1 | 2 | `1566` | `2448` |
| `EDG_46d713909784` | Offline-Module | 1 | 2 | `505` | `640` |
| `EDG_546c6e831033` | Offline-Module | 1 | 2 | `188` | `556` |
| `EDG_5f801a9c06bd` | Shadowing | 1 | 2 | `3179` | `3376` |
| `EDG_736d5927c58b` | Diode | 1 | 2 | `1144` | `1585` |
| `EDG_96d294aa0160` | Vegetation | 1 | 2 | `9227` | `9571` |
| `EDG_b0abea033144` | Shadowing | 1 | 2 | `2746` | `2825` |
| `EDG_bbb794bfe272` | Shadowing | 1 | 2 | `2755` | `3146` |
| `EDG_c776c55cc902` | Shadowing | 1 | 2 | `3330` | `3449` |
| `EDG_d40be7f3e78c` | Shadowing | 1 | 2 | `2584` | `3087` |
| `EDG_e158faf75172` | Shadowing | 1 | 2 | `2700` | `2889` |
| `EDG_ed9a45dc0dcb` | Shadowing | 1 | 2 | `3071` | `3431` |
| `EDG_f674777478c6` | Shadowing | 1 | 2 | `2858` | `2973` |
| `EDG_f76464aa1072` | Shadowing | 1 | 2 | `2790` | `3063` |

## 4. Category B & C — Conflicting-Label Quarantine Registry

Quarantined `12` ambiguous samples across `6` Category B groups and `0` Category C groups (status: `UNRESOLVED_ORIGINAL_LABEL_CONFLICT`; zero automatic relabeling).

| Group ID | Image ID | Original Class | Peer Image ID(s) | Peer Class(es) | Conflict Type | Reason Code |
| --- | --- | --- | --- | --- | --- | --- |
| `EDG_00d7bd0036da` | `3915` | Cell-Multi | `7027` | Cracking | `multiclass_label_conflict` | `EXCLUDE_MULTICLASS_LABEL_CONFLICT` |
| `EDG_00d7bd0036da` | `7027` | Cracking | `3915` | Cell-Multi | `multiclass_label_conflict` | `EXCLUDE_MULTICLASS_LABEL_CONFLICT` |
| `EDG_443c7f79935f` | `543` | Offline-Module | `5171` | Cell | `multiclass_label_conflict` | `EXCLUDE_MULTICLASS_LABEL_CONFLICT` |
| `EDG_443c7f79935f` | `5171` | Cell | `543` | Offline-Module | `multiclass_label_conflict` | `EXCLUDE_MULTICLASS_LABEL_CONFLICT` |
| `EDG_53b0e896d597` | `1124` | Diode | `7387` | Cracking | `multiclass_label_conflict` | `EXCLUDE_MULTICLASS_LABEL_CONFLICT` |
| `EDG_53b0e896d597` | `7387` | Cracking | `1124` | Diode | `multiclass_label_conflict` | `EXCLUDE_MULTICLASS_LABEL_CONFLICT` |
| `EDG_7fc6117ccf77` | `450` | Offline-Module | `7484` | Cracking | `multiclass_label_conflict` | `EXCLUDE_MULTICLASS_LABEL_CONFLICT` |
| `EDG_7fc6117ccf77` | `7484` | Cracking | `450` | Offline-Module | `multiclass_label_conflict` | `EXCLUDE_MULTICLASS_LABEL_CONFLICT` |
| `EDG_8012f29435f5` | `483` | Offline-Module | `6888` | Hot-Spot | `multiclass_label_conflict` | `EXCLUDE_MULTICLASS_LABEL_CONFLICT` |
| `EDG_8012f29435f5` | `6888` | Hot-Spot | `483` | Offline-Module | `multiclass_label_conflict` | `EXCLUDE_MULTICLASS_LABEL_CONFLICT` |
| `EDG_881967f740c8` | `161` | Offline-Module | `4518` | Cell-Multi | `multiclass_label_conflict` | `EXCLUDE_MULTICLASS_LABEL_CONFLICT` |
| `EDG_881967f740c8` | `4518` | Cell-Multi | `161` | Offline-Module | `multiclass_label_conflict` | `EXCLUDE_MULTICLASS_LABEL_CONFLICT` |

## 5. Class-Level Distribution Reconciliation

| ID | Class Name | Original | Same-Class Excluded | Conflict Excluded | Total Excluded | Eligible Retained | Retention % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Cell | 1877 | 0 | 1 | 1 | 1876 | 99.95% |
| 1 | Cell-Multi | 1288 | 0 | 2 | 2 | 1286 | 99.84% |
| 2 | Cracking | 940 | 0 | 3 | 3 | 937 | 99.68% |
| 3 | Hot-Spot | 249 | 0 | 1 | 1 | 248 | 99.60% |
| 4 | Hot-Spot-Multi | 246 | 0 | 0 | 0 | 246 | 100.00% |
| 5 | Shadowing | 1056 | 11 | 0 | 11 | 1045 | 98.96% |
| 6 | Diode | 1499 | 2 | 1 | 3 | 1496 | 99.80% |
| 7 | Diode-Multi | 175 | 0 | 0 | 0 | 175 | 100.00% |
| 8 | Vegetation | 1639 | 1 | 0 | 1 | 1638 | 99.94% |
| 9 | Soiling | 204 | 0 | 0 | 0 | 204 | 100.00% |
| 10 | Offline-Module | 827 | 2 | 4 | 6 | 821 | 99.27% |
| 11 | No-Anomaly | 10000 | 0 | 0 | 0 | 10000 | 100.00% |

## 6. Immutability and Scope Guarantee

- Original archive, extracted images, `module_metadata.json`, `original_20000` manifest, and Phase 4.4 audit outputs remain completely unchanged.
- All exclusions are strictly logical (`eligibility_decision=EXCLUDE`); zero files were deleted, moved, or relabeled.
- Cleaned dataset version materialization (`clean_19972`) is deferred to Phase 4.7; near-duplicate analysis to Phase 4.6; dataset splitting to Phase 4.8.
