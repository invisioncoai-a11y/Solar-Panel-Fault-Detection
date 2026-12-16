# Automated Testing & Verification Strategy

**Phase:** Phase 3 Architecture Specification (Phase 3 executes contract/guard checks only; full functional tests execute in Phases 4–12)

---

## 1. Five-Tier Verification Pyramid

| Tier | Test Module (`Tests/`) | Target Scope | Activation Phase |
| :--- | :--- | :--- | :--- |
| **Tier 1: Architecture & Guardrails** | `test_architecture_contracts.py` | Dataclass instantiation, DAG import direction (e.g., `DAL` never imports `Models`), YAML template parseability, and `RUN.py` phase-lock enforcement. | **Phase 3+** |
| **Tier 2: Data & Leakage Invariants** | `test_dal_leakage_invariants.py` | Original ZIP SHA-256 integrity, `19,972` count correctness, exclusion of all `6` conflicting cross-class pairs (`12` IDs), `0` shared `image_id`/`group_id`/`sha256` across `train`/`val`/`test`, stratification bounds. | **Phase 4** |
| **Tier 3: Preprocessing & Feature Integrity** | `test_preprocessing_and_features.py` | Output shape `(40, 24)` `float32`, zero-variance guard (constant input -> finite output), train-only global stats freeze, exact feature dimension match (`379` `F_all_core`), determinism (`max_abs_diff == 0`), reduction train-only fit. | **Phase 5** |
| **Tier 4: Model & Training Sanity** | `test_models_and_training.py` | Classical uniform interface (`fit`/`predict_proba`), `PVNativeCNN` `(B,1,40,24)` forward shape, `ResNet-18` `(B,3,224,224)` shape, weighted CE calculation from train counts, 1-batch overfit smoke check on synthetic tensor, deterministic seed repeatability. | **Phase 6 & 8** |
| **Tier 5: Evaluation & Statistical Tests** | `test_evaluation_metrics.py` | Known toy confusion matrices -> exact analytical `Macro-F1`/`Balanced Acc`/`MCC`; bootstrap `95% CI` ordering (`low <= est <= high`); McNemar exact test sanity; `RunResult` schema roundtrip serialization. | **Phase 6 & 9** |

---

## 2. Continuous Leakage Regression Gate
Every CI/local test execution (`pytest Tests/`) verifies that `dataset/InfraredSolarModules/2020-02-14_InfraredSolarModules.zip` SHA-256 equals `b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e` and `extracted/` remains pristine.
