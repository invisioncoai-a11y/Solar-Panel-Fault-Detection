"""Lightweight Handover Readiness, TrainingGuard, Hardware, Portability, Resume, and UI Tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np

import RUN
from Contracts.feature_contracts import FitScopeToken
from DAL.Data_Preprocessing.Pipeline_Integration.composed_pipeline import build_integrated_pipeline
from DAL.dataset_providers import PVTensorDataset
from Models.models_core import ModelsCore
from Training.classical_trainer import run_classical_cv_and_val
from Training.pytorch_trainer import train_pytorch_model
from UI.ui_core import UICore
from Utilities.hardware_detector import (
    configure_cpu_parallelism,
    detect_hardware_capabilities,
    resolve_effective_execution_settings,
)
from Utilities.io_utils import resolve_portable_path
from Utilities.phase_guard import PhaseLockError, assert_phase_approved
from Utilities.training_guard import (
    TrainingAuthorizationError,
    assert_final_test_evaluation_authorized,
    assert_production_training_authorized,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestHandoverReadiness(unittest.TestCase):
    """Verify training guards, CUDA fail-fast, portability, resume checkpoints, and UI safety."""

    def test_01_production_training_guard_blocks_development_and_unauth(self) -> None:
        with self.assertRaises(TrainingAuthorizationError):
            assert_production_training_authorized(
                profile_name="development_cpu",
                explicit_authorize=False,
                project_root=PROJECT_ROOT,
            )
        with self.assertRaises(TrainingAuthorizationError):
            assert_production_training_authorized(
                profile_name="development_cpu",
                explicit_authorize=True,
                project_root=PROJECT_ROOT,
            )
        with self.assertRaises(TrainingAuthorizationError):
            assert_production_training_authorized(
                profile_name="training_cpu",
                explicit_authorize=False,
                project_root=PROJECT_ROOT,
            )
        eff = assert_production_training_authorized(
            profile_name="training_cpu",
            explicit_authorize=True,
            project_root=PROJECT_ROOT,
        )
        self.assertEqual(eff["profile_name"], "training_cpu")
        self.assertEqual(eff["effective_device"], "cpu")

        # CLI blocks production training and feature preparation under default profile
        self.assertEqual(RUN.main(["--mode", "experiment", "--experiment", "E1"]), 2)
        self.assertEqual(RUN.main(["--mode", "prepare-features"]), 2)
        self.assertEqual(RUN.main(["--mode", "extract-features"]), 2)

    def test_02_final_evaluation_locked_and_cuda_fails_fast_when_absent(self) -> None:
        with self.assertRaises(PhaseLockError):
            assert_phase_approved("10")
        with self.assertRaises(TrainingAuthorizationError):
            assert_final_test_evaluation_authorized(
                project_root=PROJECT_ROOT,
                profile_name="training_cpu",
                explicit_authorize_training=True,
                explicit_authorize_final_eval=False,
            )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TrainingAuthorizationError):
                assert_final_test_evaluation_authorized(
                    project_root=Path(tmp),
                    profile_name=str(PROJECT_ROOT / "Configuration" / "Hardware_Profiles" / "training_cpu.yaml"),
                    explicit_authorize_training=True,
                    explicit_authorize_final_eval=True,
                )

        hw = detect_hardware_capabilities(PROJECT_ROOT)
        self.assertIn("cuda_available", hw)
        configure_cpu_parallelism(2)
        self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "2")
        if not hw["cuda_available"]:
            with self.assertRaises(RuntimeError):
                resolve_effective_execution_settings("training_cuda", project_root=PROJECT_ROOT)

    def test_03_portable_path_resolution_independent_of_cwd(self) -> None:
        fake_root = PROJECT_ROOT / "tmp_fake_clone"
        p1 = resolve_portable_path("Results/experiments/E1_F1_raw_960/run_model.joblib", fake_root)
        self.assertEqual(p1, (fake_root / "Results/experiments/E1_F1_raw_960/run_model.joblib").resolve())
        p2 = resolve_portable_path(
            "A:\\first semester 2027\\pattern recognition\\project\\Results\\experiments\\E1_F1_raw_960\\run_model.joblib",
            fake_root,
        )
        self.assertEqual(p2, p1)

    def test_04_classical_cv_resume_and_skip_completed_on_synthetic_fixture(self) -> None:
        rng = np.random.default_rng(7)
        n_tr, n_va, d = 30, 10, 8
        y_tr = np.array([i % 2 for i in range(n_tr)], dtype=np.int64)
        y_va = np.array([i % 2 for i in range(n_va)], dtype=np.int64)
        X_tr = rng.normal(0.0, 1.0, (n_tr, d)).astype(np.float32)
        X_va = rng.normal(0.0, 1.0, (n_va, d)).astype(np.float32)
        X_tr[y_tr == 1, :2] += 1.5
        X_va[y_va == 1, :2] += 1.5
        tr_ids = [f"TR_{i}" for i in range(n_tr)]
        va_ids = [f"VA_{i}" for i in range(n_va)]
        cv_tr = {f: {tr_ids[i] for i in range(n_tr) if i % 5 != f - 1} for f in range(1, 6)}
        cv_va = {f: {tr_ids[i] for i in range(n_tr) if i % 5 == f - 1} for f in range(1, 6)}

        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp)
            # Pre-seed partial CV progress for first candidate to test resume reuse
            cv_prog = sdir / "syn_cv__cv_progress.json"
            cv_prog.write_text(
                json.dumps({"cv_search": [{"hyperparameters": {"C": 0.1}, "cv_macro_f1": 0.71}]}),
                encoding="utf-8",
            )
            res = run_classical_cv_and_val(
                model_id="CM-01_logreg",
                estimator_name="LogisticRegression",
                X_train=X_tr,
                y_train=y_tr,
                train_sample_ids=tr_ids,
                cv_fold_train_ids=cv_tr,
                cv_fold_val_ids=cv_va,
                X_val=X_va,
                y_val=y_va,
                val_sample_ids=va_ids,
                task_type="binary",
                hp_candidates=[{"C": 0.1}, {"C": 1.0}],
                save_dir=sdir,
                run_id="syn_cv",
                resume=True,
            )
            self.assertTrue((sdir / "syn_cv_model.joblib").is_file())
            self.assertTrue((sdir / "syn_cv_summary.json").is_file())
            # Second call with resume=True returns saved artifact directly
            res2 = run_classical_cv_and_val(
                model_id="CM-01_logreg",
                estimator_name="LogisticRegression",
                X_train=X_tr,
                y_train=y_tr,
                train_sample_ids=tr_ids,
                cv_fold_train_ids=cv_tr,
                cv_fold_val_ids=cv_va,
                X_val=X_va,
                y_val=y_va,
                val_sample_ids=va_ids,
                task_type="binary",
                hp_candidates=[{"C": 0.1}, {"C": 1.0}],
                save_dir=sdir,
                run_id="syn_cv",
                resume=True,
            )
            self.assertEqual(res["val_metrics"].macro_f1, res2["val_metrics"].macro_f1)

    def test_05_pytorch_mid_training_latest_pt_resume_on_synthetic_fixture(self) -> None:
        rng = np.random.default_rng(19)
        raw_imgs = [rng.integers(0, 255, (40, 24), dtype=np.uint8) for _ in range(12)]
        y_tr = np.array([i % 2 for i in range(12)], dtype=np.int64)
        pipe = build_integrated_pipeline("P1")
        tok = FitScopeToken("outer_train_only", "fp", 12, None, True, True, False)
        pipe.fit(raw_imgs, fit_scope_token=tok)
        ds = PVTensorDataset(raw_imgs, y_tr, pipe, split_role="train")
        mcore = ModelsCore()
        net1, _ = mcore.create_deep_model("DL-A_pv_native_cnn", num_classes=2, in_channels=1)
        net2, _ = mcore.create_deep_model("DL-A_pv_native_cnn", num_classes=2, in_channels=1)

        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp)
            out1 = train_pytorch_model(
                model=net1,
                model_id="DL-A_pv_native_cnn",
                train_dataset=ds,
                val_dataset=ds,
                y_train=y_tr,
                val_sample_ids=[f"S_{i}" for i in range(12)],
                task_type="binary",
                input_shape=(1, 40, 24),
                batch_size=6,
                max_epochs=2,
                patience=5,
                save_dir=sdir,
                run_id="syn_dl",
                resume=False,
            )
            self.assertEqual(len(out1["history"]), 2)
            self.assertTrue((sdir / "syn_dl_latest.pt").is_file())
            # Simulate interrupted training (latest.pt present, *_summary.json absent)
            (sdir / "syn_dl_summary.json").unlink()
            out2 = train_pytorch_model(
                model=net2,
                model_id="DL-A_pv_native_cnn",
                train_dataset=ds,
                val_dataset=ds,
                y_train=y_tr,
                val_sample_ids=[f"S_{i}" for i in range(12)],
                task_type="binary",
                input_shape=(1, 40, 24),
                batch_size=6,
                max_epochs=4,
                patience=5,
                save_dir=sdir,
                run_id="syn_dl",
                resume=True,
            )
            self.assertEqual(len(out2["history"]), 4)
            self.assertEqual([int(h["epoch"]) for h in out2["history"]], [1, 2, 3, 4])
            # Once COMPLETED summary exists, resume=True skips re-training cleanly
            net3, _ = mcore.create_deep_model("DL-A_pv_native_cnn", num_classes=2, in_channels=1)
            out3 = train_pytorch_model(
                model=net3,
                model_id="DL-A_pv_native_cnn",
                train_dataset=ds,
                val_dataset=ds,
                y_train=y_tr,
                val_sample_ids=[f"S_{i}" for i in range(12)],
                task_type="binary",
                input_shape=(1, 40, 24),
                batch_size=6,
                max_epochs=4,
                patience=5,
                save_dir=sdir,
                run_id="syn_dl",
                resume=True,
            )
            self.assertTrue(out3.get("resumed_from_existing", False))

    def test_06_ui_core_read_only_and_test_lock_and_cli_env(self) -> None:
        core = UICore(PROJECT_ROOT)
        ds_sum = core.load_dataset_summary()
        self.assertEqual(ds_sum["clean"]["retained_samples"], 19972)
        self.assertGreaterEqual(len(core.list_available_preprocessing_pipelines()), 6)
        self.assertGreaterEqual(len(core.load_feature_inventory()), 8)
        with self.assertRaises(ValueError):
            core.list_authorized_samples(split="test")
        rows = core.load_registry_rows()
        trained = [r for r in rows if r.get("checkpoint_exists") == "True"]
        val_samples = core.list_authorized_samples("validation", limit=5)
        self.assertTrue(len(val_samples) > 0)
        raw = core.load_native_image_from_path(val_samples[0]["original_filepath"])
        prev = core.preview_preprocessing(raw, "P1")
        self.assertEqual(prev["output_shape"], [40, 24])
        if trained:
            pred = core.predict_single_image(raw, trained[0])
            self.assertIn("predicted_class", pred)
        self.assertEqual(RUN.main(["--mode", "check-environment"]), 0)


if __name__ == "__main__":
    unittest.main()
