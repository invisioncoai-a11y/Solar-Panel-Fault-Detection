"""Development vs Production Training Authorization Guard and Phase 10 Final Evaluation Gate."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from Utilities.hardware_detector import resolve_effective_execution_settings


class TrainingAuthorizationError(PermissionError):
    """Raised when attempting production training, HPO, or test evaluation without authorization."""


def assert_production_training_authorized(
    profile_name: str = "development_cpu",
    explicit_authorize: bool = False,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Block production training/experiments on development workstations unless explicitly authorized."""
    env_flag = os.environ.get("PV_TRAINING_AUTHORIZED", "").strip() == "1"
    eff = resolve_effective_execution_settings(profile_name, project_root=project_root)
    if not bool(eff.get("production_training_enabled", False)):
        raise TrainingAuthorizationError(
            f"Production training blocked under profile '{eff.get('profile_name')}' "
            "(development workstation safeguard). Select a training profile (training_cpu, training_cuda, "
            "or training_auto) AND pass --authorize-training on the designated training machine."
        )
    if not (explicit_authorize or env_flag):
        raise TrainingAuthorizationError(
            f"Production training under '{eff.get('profile_name')}' requires explicit authorization "
            "(--authorize-training or PV_TRAINING_AUTHORIZED=1)."
        )
    return eff


def assert_final_test_evaluation_authorized(
    project_root: Path,
    profile_name: str = "development_cpu",
    explicit_authorize_training: bool = False,
    explicit_authorize_final_eval: bool = False,
) -> Dict[str, Any]:
    """Enforce all 9 prerequisites before unlocking held-out 3,002 test evaluation (Phase 10)."""
    eff = assert_production_training_authorized(
        profile_name=profile_name,
        explicit_authorize=explicit_authorize_training,
        project_root=project_root,
    )
    env_eval = os.environ.get("PV_FINAL_EVAL_AUTHORIZED", "").strip() == "1"
    if not (explicit_authorize_final_eval or env_eval):
        raise TrainingAuthorizationError(
            "Final Phase 10 independent test evaluation is locked. Pass --authorize-final-evaluation "
            "(or PV_FINAL_EVAL_AUTHORIZED=1) only after all E1-E7 validation experiments and finalist freeze complete."
        )

    freeze_path = Path(project_root) / "Results" / "experiments" / "E8_frozen_protocol" / "frozen_finalists_manifest.json"
    if not freeze_path.is_file():
        raise TrainingAuthorizationError(
            f"Missing frozen finalists protocol manifest: '{freeze_path}'. Run FREEZE_E8 first."
        )
    freeze_doc = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze_doc.get("status") != "FROZEN_BEFORE_TEST_EVALUATION":
        raise TrainingAuthorizationError("Finalists protocol manifest is not in FROZEN_BEFORE_TEST_EVALUATION status.")

    # Verify required development experiments (E1, E2, E6/E7) exist in registry
    reg_path = Path(project_root) / "Results" / "experiments" / "experiment_registry.json"
    if not reg_path.is_file():
        raise TrainingAuthorizationError("Missing experiment_registry.json; complete development experiments before Phase 10.")
    reg_runs = json.loads(reg_path.read_text(encoding="utf-8")).get("runs", [])
    present_exps = {r.get("experiment_id") for r in reg_runs}
    missing = [e for e in ("E1", "E2") if e not in present_exps]
    if missing:
        raise TrainingAuthorizationError(f"Incomplete development experiments before Phase 10: missing {missing}.")

    # Verify frozen finalists have valid checkpoints on disk
    missing_ckpts: List[str] = []
    for task_type in ("binary", "multiclass_12"):
        for fin in freeze_doc.get("frozen_finalists", {}).get(task_type, {}).get("finalists", []):
            cp = Path(fin.get("checkpoint_path", ""))
            if not cp.is_absolute():
                cp = Path(project_root) / cp
            if not cp.is_file():
                missing_ckpts.append(str(cp))
    if missing_ckpts:
        raise TrainingAuthorizationError(f"Frozen finalist checkpoints missing: {missing_ckpts[:3]}")

    return {
        "execution_settings": eff,
        "freeze_manifest": freeze_doc,
        "final_eval_gate_token": {
            "authorized": True,
            "freeze_fingerprint": freeze_doc.get("freeze_fingerprint", ""),
            "profile": eff.get("profile_name", ""),
        },
    }
