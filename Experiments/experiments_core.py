"""ExperimentsCore — Hardware-profile and guard-aware orchestrator dispatching E0..E9 & Phase 10."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from Experiments.base_experiment import ExperimentContext
from Experiments.runner_ablations import (
    run_e3_preprocessing_ablation,
    run_e4_feature_and_subspace_ablation,
    run_e5_imbalance_study,
)
from Experiments.runner_baselines import run_e1_raw_baselines, run_e2_domain_baselines
from Experiments.runner_comparison import (
    freeze_phase9_finalists,
    run_e9_soft_vote_ensemble,
    run_phase10_independent_test_evaluation,
)
from Experiments.runner_deep_learning import run_e6_native_dl, run_e7_resolution_transfer
from Experiments.runner_leakage_audit import run_e0_leakage_audit
from Utilities.hardware_detector import configure_cpu_parallelism
from Utilities.phase_guard import assert_phase_approved
from Utilities.training_guard import (
    assert_final_test_evaluation_authorized,
    assert_production_training_authorized,
)


class ExperimentsCore:
    """Dispatches bounded experiments E0..E9 strictly respecting hardware profiles, TrainingGuard & TestSetLock."""

    def __init__(self, project_root: Optional[Path] = None, config_path: Optional[Path] = None) -> None:
        self.ctx = ExperimentContext(project_root=project_root, config_path=config_path)

    def run_experiment(
        self,
        experiment_id: str,
        seed: int = 42,
        profile_name: str = "development_cpu",
        authorize_training: bool = False,
        authorize_final_evaluation: bool = False,
        resume: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        eff = assert_production_training_authorized(
            profile_name=profile_name,
            explicit_authorize=authorize_training,
            project_root=self.ctx.root,
        )
        configure_cpu_parallelism(eff.get("blas_threads"))
        n_jobs = int(eff.get("classical_n_jobs", -1))
        device = str(eff.get("effective_device", "cpu"))
        use_amp = bool(eff.get("effective_amp", False))
        batch_size = int(eff.get("dl_batch_size", 64))
        num_workers = int(eff.get("dl_num_workers", 0))
        pin_memory = bool(eff.get("effective_pin_memory", False))
        allow_pretrained = bool(eff.get("allow_pretrained_downloads", False))

        eid = str(experiment_id).strip().upper()
        if eid == "E0":
            assert_phase_approved("7")
            return run_e0_leakage_audit(self.ctx, seed=seed)
        if eid == "E1":
            assert_phase_approved("7")
            return run_e1_raw_baselines(
                self.ctx, seed=seed, resume=resume, n_jobs=n_jobs,
                profile_name=profile_name, authorize_training=authorize_training,
            )
        if eid == "E2":
            assert_phase_approved("7")
            return run_e2_domain_baselines(
                self.ctx, seed=seed, resume=resume, n_jobs=n_jobs,
                profile_name=profile_name, authorize_training=authorize_training,
            )
        if eid == "E3":
            assert_phase_approved("7")
            return run_e3_preprocessing_ablation(
                self.ctx, seed=seed, resume=resume, n_jobs=n_jobs,
                profile_name=profile_name, authorize_training=authorize_training,
            )
        if eid == "E4":
            assert_phase_approved("7")
            return run_e4_feature_and_subspace_ablation(
                self.ctx, seed=seed, resume=resume, n_jobs=n_jobs,
                profile_name=profile_name, authorize_training=authorize_training, **kwargs,
            )
        if eid == "E5":
            assert_phase_approved("7")
            return run_e5_imbalance_study(
                self.ctx, resume=resume, n_jobs=n_jobs,
                profile_name=profile_name, authorize_training=authorize_training, **kwargs,
            )
        if eid == "E6":
            assert_phase_approved("8")
            return run_e6_native_dl(
                self.ctx, device=device, use_amp=use_amp, batch_size=max(batch_size, 64),
                num_workers=num_workers, pin_memory=pin_memory, resume=resume,
                profile_name=profile_name, authorize_training=authorize_training, **kwargs,
            )
        if eid == "E7":
            assert_phase_approved("8")
            return run_e7_resolution_transfer(
                self.ctx, device=device, use_amp=use_amp, batch_size=batch_size,
                num_workers=num_workers, pin_memory=pin_memory, resume=resume,
                allow_pretrained_downloads=allow_pretrained,
                profile_name=profile_name, authorize_training=authorize_training, **kwargs,
            )
        if eid == "E9":
            assert_phase_approved("9")
            return run_e9_soft_vote_ensemble(self.ctx, seed=seed)
        if eid == "FREEZE_E8":
            assert_phase_approved("9")
            return freeze_phase9_finalists(self.ctx)
        if eid == "E8":
            gate = assert_final_test_evaluation_authorized(
                project_root=self.ctx.root,
                profile_name=profile_name,
                explicit_authorize_training=authorize_training,
                explicit_authorize_final_eval=authorize_final_evaluation,
            )
            return run_phase10_independent_test_evaluation(
                self.ctx,
                device=device,
                authorize_final_evaluation=authorize_final_evaluation,
                gate_token=gate["final_eval_gate_token"],
            )
        raise ValueError(f"Unsupported experiment ID '{experiment_id}'.")
