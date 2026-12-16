"""Tier 4 Model & Training Sanity Tests for Classical ML and PyTorch DL Engines."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

from DAL.Data_Preprocessing.Pipeline_Integration.composed_pipeline import build_integrated_pipeline
from DAL.dataset_providers import PVTensorDataset
from Contracts.feature_contracts import FitScopeToken
from Models.models_core import ModelsCore
from Training.losses import build_loss_fn
from Training.training_core import TrainingCore
from Utilities.phase_guard import assert_phase_approved
from Utilities.training_guard import TrainingAuthorizationError


class TestTier4ModelsAndTraining(unittest.TestCase):
    """Verify classical wrappers, CV trainer, PyTorch models, MACs, and tiny-batch overfit."""

    def test_01_classical_cv_trainer_and_save_reload(self) -> None:
        assert_phase_approved("7")
        rng = np.random.default_rng(42)
        n_tr, n_va, d = 60, 20, 16
        y_tr = np.array([i % 2 for i in range(n_tr)], dtype=np.int64)
        y_va = np.array([i % 2 for i in range(n_va)], dtype=np.int64)
        X_tr = rng.normal(0.0, 1.0, (n_tr, d)).astype(np.float32)
        X_va = rng.normal(0.0, 1.0, (n_va, d)).astype(np.float32)
        X_tr[y_tr == 1, :3] += 2.0
        X_va[y_va == 1, :3] += 2.0

        tr_ids = [f"TR_{i}" for i in range(n_tr)]
        va_ids = [f"VA_{i}" for i in range(n_va)]
        cv_tr = {f: {tr_ids[i] for i in range(n_tr) if i % 5 != f - 1} for f in range(1, 6)}
        cv_va = {f: {tr_ids[i] for i in range(n_tr) if i % 5 == f - 1} for f in range(1, 6)}

        with tempfile.TemporaryDirectory() as tmp:
            # Verify default workstation guard blocks un-authorized TrainingCore.run_classical
            with self.assertRaises(TrainingAuthorizationError):
                TrainingCore().run_classical(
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
                    save_dir=Path(tmp),
                )
            res = TrainingCore().run_classical(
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
                imbalance_strategy="class_weight",
                save_dir=Path(tmp),
                is_smoke_test=True,
            )
            self.assertGreater(res["val_metrics"].macro_f1, 0.85)
            reloaded = res["model"].load(Path(res["model_path"]))
            np.testing.assert_array_equal(
                res["model"].predict(res["reducer"].transform(X_va)),
                reloaded.predict(res["reducer"].transform(X_va)),
            )

    def test_02_pytorch_models_shapes_losses_and_overfit_sanity(self) -> None:
        assert_phase_approved("8")
        mcore = ModelsCore()
        net, spec = mcore.create_deep_model("DL-A_pv_native_cnn", num_classes=12, in_channels=1)
        x = torch.randn(4, 1, 40, 24)
        out = net(x)
        self.assertEqual(out.shape, (4, 12))

        cbam_net, _ = mcore.create_deep_model("DL-E_pv_native_cbam", num_classes=12, in_channels=1)
        self.assertEqual(cbam_net(x).shape, (4, 12))

        approx_net, approx_spec = mcore.create_deep_model("DL-D_solar_attn_approx", num_classes=12, in_channels=3)
        self.assertTrue(approx_spec.is_approximate_lit_ref)
        self.assertEqual(approx_net(torch.randn(2, 3, 224, 224)).shape, (2, 12))

        res_net, _ = mcore.create_deep_model("DL-B1_resnet18_warp", num_classes=2, in_channels=3, pretrained=False)
        self.assertEqual(res_net(torch.randn(2, 3, 224, 224)).shape, (2, 2))

        # Loss sanity
        y_synth = np.array([0, 0, 0, 1], dtype=np.int64)
        for strat in ("none", "class_weight", "sqrt_weight", "focal"):
            loss_fn = build_loss_fn(strat, y_train=y_synth, num_classes=2)
            l_val = loss_fn(torch.randn(4, 2, requires_grad=True), torch.tensor(y_synth))
            self.assertTrue(torch.isfinite(l_val))

        # Mini end-to-end training & checkpoint save
        rng = np.random.default_rng(7)
        raw_imgs = [rng.integers(0, 255, (40, 24), dtype=np.uint8) for _ in range(16)]
        y_tr = np.array([i % 2 for i in range(16)], dtype=np.int64)
        for i in range(16):
            if y_tr[i] == 1:
                raw_imgs[i][15:25, 8:16] = 250
        pipe = build_integrated_pipeline("P1")
        tok = FitScopeToken("outer_train_only", "fp", 16, None, True, True, False)
        pipe.fit(raw_imgs, fit_scope_token=tok)
        ds = PVTensorDataset(raw_imgs, y_tr, pipe, split_role="train")
        tiny_net, _ = mcore.create_deep_model("DL-A_pv_native_cnn", num_classes=2, in_channels=1)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TrainingAuthorizationError):
                TrainingCore().run_pytorch(
                    model=tiny_net,
                    model_id="DL-A_pv_native_cnn",
                    train_dataset=ds,
                    val_dataset=ds,
                    y_train=y_tr,
                    val_sample_ids=[f"S_{i}" for i in range(16)],
                    task_type="binary",
                    save_dir=Path(tmp),
                )
            out_tr = TrainingCore().run_pytorch(
                model=tiny_net,
                model_id="DL-A_pv_native_cnn",
                train_dataset=ds,
                val_dataset=ds,
                y_train=y_tr,
                val_sample_ids=[f"S_{i}" for i in range(16)],
                task_type="binary",
                input_shape=(1, 40, 24),
                batch_size=8,
                max_epochs=6,
                patience=6,
                save_dir=Path(tmp),
                is_smoke_test=True,
            )
            self.assertGreater(out_tr["total_params"], 100000)
            self.assertGreater(out_tr["macs"], 100000)
            self.assertTrue(Path(out_tr["checkpoint_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
