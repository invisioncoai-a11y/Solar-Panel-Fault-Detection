# Immutable Dataset Version Report — `clean_19972`

## 1. Version & Lineage Summary

- **Target Dataset Version:** `clean_19972`
- **Source Dataset Version:** `original_20000`
- **Materialization Mode:** Logical manifest only (zero physical JPEG copies; relative pointers to original images)
- **Approved Similarity Policy:** `conservative_multisignal_v1` (`ism_near_grouping_candidate_v1`)
- **Dataset Version Fingerprint (SHA-256):** `47c5db520d1d7281e9bb67ef2a669a7a1ce6d2ca474d6ac539164c6f2e16c2e4`
- **Source Manifest Fingerprint:** `ade056fd8f8474462761b9f606287bebbcad1f3f5d9cf540611cdc3d27300263`
- **Source Exact Audit Fingerprint:** `74997a60375b108a440dc015c55336a43d39b67496c3a5da082cbef70e7cb7c7`
- **Source Cleaning Policy Fingerprint:** `b0ad4780f6ec07e23838f0e67c53edf7fbcf9f271a239440da687b21cbe38578`
- **Source Near Audit Fingerprint:** `d33793a058ac56c7d641d7cc9a7e2384c28bf5476f50f4be5ce54ca4c6092fa6`
- **Source Candidate Grouping Fingerprint:** `559e78ca3faa86dd7f50772a3f4541e93a0aa5f701c1997e1af6afa882bf3836`

## 2. Similarity Group Integration

- **Total Groups:** `19959`
- **Singleton Groups:** `19947`
- **Multi-Member Groups:** `12` (`4` mixed-label)
- **Accepted Similarity Edges:** `13`

## 3. Binary & Multiclass Distribution

- **Normal (0):** `10000` | **Anomaly (1):** `9972`

| ID | Class Name | Original | Excluded | Clean Retained | Retention % | Clean Share % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Cell | 1877 | 1 | 1876 | 99.9467% | 9.3932% |
| 1 | Cell-Multi | 1288 | 2 | 1286 | 99.8447% | 6.4390% |
| 2 | Cracking | 940 | 3 | 937 | 99.6809% | 4.6916% |
| 3 | Hot-Spot | 249 | 1 | 248 | 99.5984% | 1.2417% |
| 4 | Hot-Spot-Multi | 246 | 0 | 246 | 100.0000% | 1.2317% |
| 5 | Shadowing | 1056 | 11 | 1045 | 98.9583% | 5.2323% |
| 6 | Diode | 1499 | 3 | 1496 | 99.7999% | 7.4905% |
| 7 | Diode-Multi | 175 | 0 | 175 | 100.0000% | 0.8762% |
| 8 | Vegetation | 1639 | 1 | 1638 | 99.9390% | 8.2015% |
| 9 | Soiling | 204 | 0 | 204 | 100.0000% | 1.0214% |
| 10 | Offline-Module | 827 | 6 | 821 | 99.2745% | 4.1108% |
| 11 | No-Anomaly | 10000 | 0 | 10000 | 100.0000% | 50.0701% |
