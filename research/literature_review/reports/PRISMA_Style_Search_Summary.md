# PRISMA-Style Systematic Search Summary — InfraredSolarModules

**Search Date:** December 2, 2026  
**Time Window:** January 2020 – December 2, 2026  
**Databases & Engines Queried:** OpenAlex (metadata + full-text index), Crossref, arXiv API, Semantic Scholar API, and targeted web search (Google Scholar / MDPI / ScienceDirect / IEEE / GitHub metadata checks).

## 1. Record Identification & Screening Flow

```mermaid
flowchart TD
    A["Database & Full-Text API Searches<br/>OpenAlex (n=192 FT + 200 metadata), Crossref (n=100),<br/>arXiv (n=22), Semantic Scholar (n=25), Web (n=43)"] --> B["Merged Solar/PV Candidate Pool<br/>(n = 265 unique records after deduplication)"]
    B --> C["Title / Abstract / Relevance Screening<br/>Excluded clearly off-topic physics/chemistry/biology (n = 126)"]
    C --> D["Priority Full-Text Retrieval Attempted<br/>(n = 139 OA / arXiv / repository candidates + Millendorf 2020)"]
    D --> E["Inaccessible / Paywalled / Anti-Bot Blocked<br/>Marked FULL TEXT UNAVAILABLE (Group E, n = 10 prominent ISM papers)<br/>+ Non-OA / Unretrieved Non-ISM (n = 55)"]
    D --> F["Full-Text PDFs Downloaded & Text-Scanned<br/>(n = 75 PDFs inspected programmatically)"]
    F --> G["Excluded Off-Dataset / Score < 2 Noise<br/>(n = 36)"]
    F --> H["Verified Included Studies (n = 39 full-text PDFs)<br/>Group A: 9 (incl. Millendorf 2020) | Group B: 20<br/>Group C: 5 | Group D: 5"]
```

## 2. Screening Summary Counts

| Stage | Count | Notes |
|---|---:|---|
| Raw API / search records retrieved | 582+ | Across 22 initial API queries + 21 OpenAlex full-text/targeted queries + 5 web searches |
| Unique solar/PV-filtered candidates | 265 | Stored in scratch `filtered_solar_candidates.json` |
| Priority OA retrieval targets | 139 | Plus `Millendorf et al. (2020)` (`ai4earth22.pdf`) |
| Full-text PDFs downloaded & parsed | 75 | Validated via `PyMuPDF` (`%PDF` header + keyword scoring) |
| **Group A — Exact Benchmark (20k / 12-class)** | **9** | `Millendorf2020` (benchmark definition) + 8 empirical ML studies |
| **Group B — Modified Benchmark** | **20** | Subsets, merged classes, binary-only, cleaned/doubled, or pre-split augmented |
| **Group C — Related Methodological Studies** | **5** | Different PV datasets (Zeitview, SAKAKA/ELPV, radiometric UAV, Google RGB) |
| **Group D — Foundational Reviews / Surveys** | **5** | Systematic & technical reviews covering PV IRT and CNNs |
| **Group E — Excluded (`FULL TEXT UNAVAILABLE`)** | **10** | Prominent ISM papers blocked by paywalls / HTTP 403 / 202 / timeout |

## 3. Search Constraints & Limitations
- Semantic Scholar API returned HTTP `429` rate-limit errors on 3 of 4 queries; those venues were covered via OpenAlex, Crossref, and web search.
- Elsevier (`ScienceDirect`), Springer subscription journals, Wiley, and IEEE Xplore anti-bot challenges (`HTTP 202/403`) prevented automated full-text retrieval for 10 prominent studies (`Group E`), which are strictly marked `FULL TEXT UNAVAILABLE` without fabricating metrics.
