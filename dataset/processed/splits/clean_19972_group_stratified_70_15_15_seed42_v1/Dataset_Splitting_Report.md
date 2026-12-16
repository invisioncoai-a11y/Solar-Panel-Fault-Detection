# Leakage-Aware Dataset Splitting Report — `clean_19972_group_stratified_70_15_15_seed42_v1`

## 1. Partitioning & Fingerprint Summary

- **Source Version:** `clean_19972` (`47c5db520d1d7281e9bb67ef2a669a7a1ce6d2ca474d6ac539164c6f2e16c2e4`)
- **Approved Similarity Policy:** `conservative_multisignal_v1`
- **Random Seed:** `42`
- **Split Proportions:** Train=`13965` (`69.92%`), Validation=`3005` (`15.05%`), Test=`3002` (`15.03%`), Total=`19972`
- **Max Class Proportion Deviation:** `0.002436`
- **Split Fingerprint (SHA-256):** `12a79961ab5d040ef357eade7e6256b9659be2faa4c9cbae7b61dd461c8e809a`
- **Training CV Fingerprint (SHA-256):** `b6fb217cfdc28e90ec24f4a7f0094f7660ecb68b57d71590d25548fe89b1abb6`

## 2. Per-Class Allocation

| ID | Class Name | Total | Train (Target) | Val (Target) | Test (Target) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Cell | 1876 | 1309 (1313) | 284 (282) | 283 (281) |
| 1 | Cell-Multi | 1286 | 898 (900) | 194 (193) | 194 (193) |
| 2 | Cracking | 937 | 654 (656) | 142 (141) | 141 (140) |
| 3 | Hot-Spot | 248 | 174 (174) | 37 (37) | 37 (37) |
| 4 | Hot-Spot-Multi | 246 | 172 (172) | 37 (37) | 37 (37) |
| 5 | Shadowing | 1045 | 729 (731) | 158 (157) | 158 (157) |
| 6 | Diode | 1496 | 1045 (1047) | 226 (225) | 225 (224) |
| 7 | Diode-Multi | 175 | 123 (123) | 26 (26) | 26 (26) |
| 8 | Vegetation | 1638 | 1144 (1146) | 247 (246) | 247 (246) |
| 9 | Soiling | 204 | 143 (143) | 31 (31) | 30 (30) |
| 10 | Offline-Module | 821 | 573 (575) | 124 (123) | 124 (123) |
| 11 | No-Anomaly | 10000 | 7001 (7000) | 1499 (1500) | 1500 (1500) |

## 3. Training-Only 5-Fold Cross-Validation Counts

| Fold | Fold Train | Fold Val |
| ---: | ---: | ---: |
| 01 | 11172 | 2793 |
| 02 | 11172 | 2793 |
| 03 | 11173 | 2792 |
| 04 | 11171 | 2794 |
| 05 | 11172 | 2793 |

## 4. Residual Similarity Diagnostics Across Partitions

| Diagnostic Policy | Candidates | Same Partition | Cross Partition | Note |
| --- | ---: | ---: | ---: | --- |
| `approved_canonical_policy` | 13 | 13 | 0 | Zero canonical policy violation required & achieved. |
| `tier_2_probable_similarity` | 148 | 83 | 65 | Broad diagnostic threshold (not canonical); smooth low-contrast PV panels may cross splits safely. |
| `balanced_ssim_rmse_v1` | 41 | 27 | 14 | Broad diagnostic threshold (not canonical); smooth low-contrast PV panels may cross splits safely. |
| `rmse_le_2_0_only` | 69 | 46 | 23 | Broad diagnostic threshold (not canonical); smooth low-contrast PV panels may cross splits safely. |
| `rmse_le_3_0_only` | 504 | 285 | 219 | Broad diagnostic threshold (not canonical); smooth low-contrast PV panels may cross splits safely. |
| `tier_3_ambiguous_within_rmse5` | 7198 | 3835 | 3363 | Broad diagnostic threshold (not canonical); smooth low-contrast PV panels may cross splits safely. |
