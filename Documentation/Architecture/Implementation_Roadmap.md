# End-to-End Implementation Roadmap (Phases 4–13)

> Execution scope update (December 6, 2026): Phase 5.4 authorizes six independent
> native-DN denoising families and eight prespecified configurations. P0, N1–N7,
> and all nine contrast definitions remain unchanged. P2 stays disabled as a
> future combined bilateral-plus-normalization experiment. Phase 5 as a whole,
> Phases 5.5–5.9, and Phases 6–13 remain locked. Denoising uses the existing
> DALCore/PreprocessingCore, registry, stateless executor, loaders, validators and
> atomic bundle repository. A builder extension preserves the original builder
> and executor bytes included in Phase 5.3 implementation fingerprints. See the
> [Phase 5.4 report](../Implementation/Phase_5_4_Noise_Reduction_Report.md).

> Execution scope update (December 5, 2026): Phase 5.3 now authorizes four independent
> contrast families and nine native grayscale configurations. P0 and N1–N7 retain
> their verified definitions. Historical P3 remains disabled as a future combined
> ablation; it is not silently remapped to the standalone C2A reference. Phase 5 as
> a whole, Phase 5.4–5.9 and Phases 6–13 remain locked. The Phase 5.3 service uses
> the existing DALCore/PreprocessingCore, operation registry, pipeline builder and
> executor, source guards and atomic artifact writers. See the
> [Phase 5.3 technical report](../Implementation/Phase_5_3_Contrast_Enhancement_Report.md).

> Execution scope update (December 3, 2026): the table below is the historical Phase 3 design schedule.
> The researcher's Phase 5.2 handover takes precedence for current execution: Phase 5.1 preserves
> P0 as native 0–255 float32 values, and Phase 5.2 implements seven independent normalization
> arms N1–N7. Phase 5.3–5.9 and Phases 6–13 remain locked. Feature Engineering is Phase 6,
> Classical ML Phase 7, Deep Learning Phase 8, Experiments Phase 9, and Final Evaluation Phase 10
> under that incremental scope. No classifier or feature extraction is authorized by normalization
> verification. See the [Phase 5.2 report](../Implementation/Phase_5_2_Normalization_and_Standardization_Report.md)
> and [recovery handover](../Implementation/Phase_5_2_Codex_Handover_Report.md).

**Phase:** Phase 3 Architecture Specification (Academic Deadline: December 31, 2026)

---

## 1. Phase-by-Phase Execution Plan & Approval Gates

| Phase | Title | Objective | Prerequisite Phases | Target Modules & Execution Order | Mandatory Tests | Deliverables | Approval Checkpoint |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 4** | **Data Access, Deduplication & Leakage-Aware Splitting** | Materialize `clean_19972`, build near-dup connected components (`RMSE <= 2.0`), generate & freeze `70/15/15` + `5-fold Train SGKF` manifests. | Phases 1–3 | `Utilities/*`, `Contracts/*`, `Configuration/schema_validator`, `DAL/metadata_loader`, `duplicate_resolver`, `leakage_aware_splitter`, `dal_core` | `test_dal_leakage_invariants.py` | `clean_19972` split manifests + `split_integrity_report.json` | Researcher sign-off before any training |
| **Phase 5** | **Preprocessing & Domain Feature Engineering** | Implement `OP-01..OP-18`, pipelines `P0–P5`, domain extractors `F1..F8`, `FeatureRegistry`, and fit-only `dimensionality_reduction`. | Phase 4 | `DAL/preprocessing_ops`, `preprocessing_pipeline`, `Feature_Engineering/*` (`global_hist` -> `spatial_zoning` -> `texture` -> `gradient_hog` -> `thermal_blob` -> `frequency` -> `reduction`) | `test_preprocessing_and_features.py` | Validated `FeatureSchema` + deterministic timing benchmark on dry sample | Sign-off on feature schemas (`379` dims) |
| **Phase 6** | **Evaluation Core & Classical Baselines (`E0`, `E1`)** | Build `Evaluation_Core`, `Models_Core` classical wrappers (`CM-01..04`), `Training_Core` CV runner; execute Leakage Audit (`E0`) & Raw-Pixel Baselines (`E1`). | Phases 4–5 | `Evaluation/classification_metrics`, `calibration_and_errors`, `evaluation_core`, `Models/classical/*`, `Training/classical_trainer`, `Experiments/runner_leakage_audit`, `runner_baselines` | `test_evaluation_metrics.py`, `test_models_and_training.py` (classical) | `E0` leakage delta report + `E1` Task A/B raw baselines | Verify zero leakage & baseline metrics |
| **Phase 7** | **Domain Feature, Preprocessing, Reduction & Imbalance Studies (`E2`–`E5`)** | Execute `E2` (Domain features), `E3` (Classical `P0–P4`), `E4` (LOGO + MI/PCA/LDA), and `E5` (Class weights / Train-fold SMOTE). | Phase 6 | `Experiments/runner_baselines`, `runner_ablations` | Ablation integrity checks | Classical leaderboard + `F2..F8` ablation & SHAP/permutation rankings | Select frozen best classical pipeline |
| **Phase 8** | **Deep Learning Models & Resolution/Transfer Studies (`E3-DL`, `E5-DL`, `E6`, `E7`)** | Implement `PyTorchTrainer`, `losses`, `augmentations`, `PVNativeCNN` (`1x40x24`), `ResNet-18` (warp & aspect-pad), optional `MobileNetV3`/`PVNativeCBAMCNN`/`SolarAttnNet_Approx`. | Phases 5–6 (runs cleanly parallelizable after P6) | `DAL/dataset_providers`, `Models/deep_learning/*`, `Training/losses`, `augmentations`, `pytorch_trainer`, `Evaluation/efficiency_profiler`, `Experiments/runner_deep_learning` | `test_models_and_training.py` (DL forward/overfit checks) | Multi-seed (`3` seeds) DL logs, Params/FLOPs/latency profiles, geometry ablation | Verify val early-stopping & latency fairness |
| **Phase 9** | **Unified Cross-Paradigm Evaluation & Optional Ensemble (`E8`, `E9`)** | Run single locked `Test (15%)` cross-paradigm statistical comparison (`1000x` Bootstrap CIs, McNemar + Holm-Bonferroni), plus optional `E9` blend/hybrid check. | Phases 7–8 | `Evaluation/statistical_tests`, `Experiments/runner_comparison` | Full statistical suite checks | Master `E8` statistical table & error taxonomy report | Final statistical claims freeze |
| **Phase 10** | **Visualization & Qualitative Interpretability** | Generate all publication-quality plots (confusion heatmaps, Pareto curves, feature importance, qualitative failure galleries). | Phase 9 | `Visualization/*` | Figure export & non-empty checks | High-DPI figures for thesis/paper under `Results/figures/` | Visual inspection |
| **Phase 11** | **Optional Decoupled UI Polish** | Implement optional read-only Streamlit artifact browser in `UI/` (zero coupling to `Experiments/`). | Phase 9–10 | `UI/ui_core`, `dashboard_app` | Read-only isolation test | Functional local viewer | Optional polish check |
| **Phase 12** | **End-to-End Verification & Reproducibility Audit** | Execute complete `pytest Tests/` regression suite, verify `config_hash`, `split_fingerprint`, and pristine dataset ZIP SHA-256. | Phases 4–11 | `Tests/*`, `RUN.py` | **100% Pass** on all 5 test tiers | Signed Phase 12 Verification Audit | Final technical lock |
| **Phase 13** | **Thesis Writing, Presentation & Course Submission** | Compile final master's Pattern Recognition report, slide deck, and clean reproducible code bundle before Dec 31, 2026 deadline. | Phase 12 | `Documentation/`, deliverables | Document cross-check against `RunResult` JSONs | Complete Academic Submission Package | Final Submission |
