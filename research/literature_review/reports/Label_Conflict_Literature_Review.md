# Label Conflict and Taxonomy Overlap Literature Review — InfraredSolarModules

## 1. Verified Label Conflicts vs. Literature Awareness
Phase 1 identified two distinct forms of label conflict/ambiguity in `InfraredSolarModules`:
1. **Hard Byte-Identical / Near-Identical Label Conflicts (Unreported in Literature):**
   - **6 exact byte-identical cross-class pairs** (`161`/`4518`, `450`/`7484`, `483`/`6888`, `543`/`5171`, `1124`/`7387`, `3915`/`7027`) where identical JPEG bytes carry two mutually exclusive labels (`Offline-Module` vs. `Cell-Multi`/`Cracking`/`Hot-Spot`/`Cell`, `Diode` vs. `Cracking`, `Cell-Multi` vs. `Cracking`).
   - **4 sub-1.1-RMSE Normal-vs-Anomaly conflicts** (`5687` `Cell` vs `15571` `No-Anomaly`; `1448` & `1594` `Diode` vs `16999` & `13046` `No-Anomaly`; `4616` `Cell-Multi` vs `10147` `No-Anomaly`).
   - **Literature Finding:** **0 / 28** verified Group A/B studies detected, documented, or resolved these exact cross-class duplicate conflicts.
2. **Semantic / Inter-Class Visual Overlap (Partially Investigated):**
   - `Ayunts et al. (2026)` (*Energies* 19:462, Sec. 3.1, Tables 3–4, pp. 8–10) is the strongest study analyzing **inter-class visual ambiguity** quantitatively using SSIM, HOG, LBP, and ResNet-18 Fréchet/Cosine distances, finding **92% SSIM and 92% HOG percentile similarity between `Offline-Module` and `No-Anomaly`** (due to lack of radiometric temperature scale) and high overlap among single vs. multi variants (`Cell`/`Cell-Multi`, `Diode`/`Diode-Multi`, `Hot-Spot`/`Hot-Spot-Multi`).
   - `Lee et al. (2023)` applied K-means clustering to merge visually overlapping classes into `K=8`, improving accuracy from `80%` (12-class) to `89.1%` (K=8).
   - `Agbonifo et al. (2026)` (Sec. 4.6.2, p. 22) qualitatively noted borderline label ambiguity between healthy and degraded panels.
   - `Dişken (2026)` (Table 5, p. 10) empirically demonstrated that `Offline-Module` has the lowest binary anomaly recall (`71.95%`, vs. `98.94%` for `Cracking` and `97.99%` for `Diode`), confirming the non-radiometric `Offline-Module` vs. `No-Anomaly` overlap.
   - `Aksoy (2025)` and `Rahman et al. (2026)` both documented severe minority/environmental overlap for `Soiling` (`F1 = 0.27` in `Aksoy 2025`; `F1 = 0.33 / 0.27` in `Rahman 2026`) and `Cell-Multi` (`F1 = 0.49–0.51`).
