# Duplicate Handling Literature Review — InfraredSolarModules

## 1. Phase 1 Ground Truth Context
Phase 1 verified inside `2020-02-14_InfraredSolarModules.zip`:
- **22 exact byte-identical duplicate pairs** (`44` images; `file_sha256` and `pixel_sha256` both identical), comprising **16 within-class** pairs and **6 cross-class** pairs.
- **69 candidate near-duplicate pairs** at `RMSE ≤ 2.0` (`4` cross-class Normal-vs-Anomaly conflicts at `RMSE = 0.459–1.097`) and **7,364 pairs** at `RMSE ≤ 5.0`.
- **12 strictly contiguous integer ID blocks** (`0–19999`) with statistically elevated adjacent-ID similarity (`544` adjacent pairs with `RMSE ≤ 5.0` vs. `0 / 20,000` random same-class pairs).

## 2. Systematic Findings in Verified Literature

| Practice Investigated | Verified Count (out of 28 ML Studies) | Details & Exact Citations |
|---|---|---|
| Discovered / reported exact duplicate images | **1 / 28** (`Khaleeq & Sarfraz 2026`) | Sec. 2.1.4 (p. 7) states *"The duplicated samples between the training and testing datasets were removed."* Exact count removed, hash method, and cross-class conflicts are **Not Reported**. |
| Applied SHA-256 or pixel-hash exact deduplication | **0 / 28** | No peer-reviewed paper in our full-text corpus reported cryptographic or pixel-array hashing. |
| Applied perceptual hashing (`aHash`/`dHash`/`pHash`) or near-duplicate clustering | **0 / 28** | None in peer-reviewed full-text papers. *(Open-source note: GitHub repo `Uditp11/solar-inspect` includes `scripts/leakage_check_d1.py` computing raw-pixel cosine similarity `>= 0.98`, noting cosine similarity on 24×40 crops is a weak identity test.)* |
| Reported contiguous numeric ID ranges per class | **1 / 28** (`Khaleeq & Sarfraz 2026`) | Table 1 (p. 6) prints the exact `"Range of Images"` (`0–827`, `827–1001`, ..., `10000–19999`), though it does not analyze adjacent-ID similarity. |
| Implemented duplicate-aware or group-aware splitting | **0 / 28** (peer-reviewed) | `Ayunts et al. (2026)` (Sec. 3.1, p. 8) explicitly noted site/flight/date metadata is absent, precluding site-aware splits, but did not cluster pixel duplicates. |
| Released cleaned annotation files or leakage-controlled benchmark split indices | **0 / 28** | Only `Azimidokht et al. (2026)` provides a public code repository (`Azimi2kht/JEFFNet`), without deduplicated benchmark splits. |

## 3. Novelty Scope and Limitations
Within the searched corpus (OpenAlex, Crossref, arXiv, Semantic Scholar, and web searches through December 2, 2026, covering 39 verified full-text PDFs; note 10 paywalled Group E papers could not be inspected in full text), **no published paper provides a complete SHA-256 + pixel-hash + perceptual/RMSE duplicate audit alongside reproducible leakage-controlled split files**. This represents a well-supported methodological gap, while acknowledging that inaccessible Group E papers were not verified line-by-line.
