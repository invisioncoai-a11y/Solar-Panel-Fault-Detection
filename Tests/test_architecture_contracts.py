"""Tier 1 Architecture, Contract, Configuration & Phase-Guard Verification Tests."""

from pathlib import Path
import unittest

from Contracts.dataset_contracts import DatasetManifest, ImageRecord, SplitIntegrityReport, SplitManifest
from Contracts.evaluation_contracts import EvaluationMetrics, PredictionRecord, RunResult, StatTestResult
from Contracts.experiment_contracts import ExperimentConfig, PipelineStatus, RuntimeProfile
from Contracts.feature_contracts import FeatureMatrix, FeatureSchema, PreprocessingSpec, ReductionPipelineArtifact
from Contracts.model_contracts import CheckpointMetadata, ModelComplexitySummary, ModelSpec, TrainingConfig
from Utilities.phase_guard import APPROVED_PHASES, PhaseLockError, assert_phase_approved

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestPhase3Architecture(unittest.TestCase):
    def test_phase_guard_locks_future_phases(self) -> None:
        for phase in APPROVED_PHASES:
            assert_phase_approved(phase)
        for locked_phase in (10, 12, 13):
            with self.assertRaises(PhaseLockError):
                assert_phase_approved(locked_phase)

    def test_all_21_contracts_instantiate_cleanly(self) -> None:
        img = ImageRecord("id_0", 0, "images/0.jpg", "Offline-Module", 8, 1, "abc", 24, 40, 100.0, 10.0)
        dm = DatasetManifest("InfraredSolarModules", "sha", 20000, [img], ["No-Anomaly"])
        pre = PreprocessingSpec("P1", [{"op": "raw_float"}])
        fs = FeatureSchema("F_all_core", ["a"], {"g": ["a"]}, 1)
        fm = FeatureMatrix("train", ["id_0"], None, None, None, ["g0"], fs)
        red = ReductionPipelineArtifact("R0", "none", "train", 379, 379)
        ms = ModelSpec("CM-01", "classical", "LogisticRegression", 12, (379,))
        tc = TrainingConfig("multiclass_12")
        cm = CheckpointMetadata("run_1", "CM-01", "none")
        mc = ModelComplexitySummary("CM-01", 100, 100)
        pr = PredictionRecord("run_1", "test", "multiclass_12", ["id_0"], [0], [0], [[1.0]])
        em = EvaluationMetrics("multiclass_12", "test", 1.0, 1.0, 1.0, 1.0, 1.0)
        st = StatTestResult("c1", "A", "B", "McNemar", 0.0, 1.0, 1.0)
        rp = RuntimeProfile()
        ec = ExperimentConfig("E1", "Test", ["binary"], "clean_19972", {}, pre, {}, {}, [ms], tc)
        rr = RunResult("run_1", "E1", 42, "fp", "cfg", ms, pre, fs, em, em, rp, cm)
        ps = PipelineStatus(3, "Design", True, "none", "spec", "completed")
        self.assertEqual(dm.total_images, 20000)
        self.assertIsNotNone(SplitManifest("clean", "clean_19972", 42, 2.0, "fp"))
        self.assertIsNotNone(SplitIntegrityReport("fp", True, True, True, True, 0.0, True))
        self.assertEqual(rr.experiment_id, "E1")
        self.assertEqual(ps.phase_id, 3)
        self.assertEqual((fm.split_role, red.output_dim, mc.total_params, pr.split_role, st.adjusted_p_value, ec.experiment_id)[0], "train")

    def test_required_config_files_exist(self) -> None:
        required = [
            "Configuration/base_config.yaml",
            "Configuration/dataset_clean_19972.yaml",
            "Configuration/preprocessing_pipelines.yaml",
            "Configuration/feature_sets.yaml",
            "Configuration/classical_models.yaml",
            "Configuration/dl_models.yaml",
        ]
        for rel in required:
            self.assertTrue((PROJECT_ROOT / rel).is_file(), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
