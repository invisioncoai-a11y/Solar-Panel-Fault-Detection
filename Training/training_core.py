"""TrainingCore — Route 5-fold SGKF classical training and CUDA/CPU PyTorch training with resume support."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from Training.classical_trainer import run_classical_cv_and_val
from Training.pytorch_trainer import train_pytorch_model
from Utilities.phase_guard import assert_phase_approved
from Utilities.training_guard import assert_production_training_authorized


class TrainingCore:
    """Authoritative orchestrator for classical CV training (Phase 7) and PyTorch training (Phase 8)."""

    def run_classical(
        self,
        model_id: str,
        estimator_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        train_sample_ids: Sequence[str],
        cv_fold_train_ids: Dict[int, set[str]],
        cv_fold_val_ids: Dict[int, set[str]],
        X_val: np.ndarray,
        y_val: np.ndarray,
        val_sample_ids: Sequence[str],
        task_type: str = "multiclass_12",
        hp_candidates: Optional[List[Dict[str, Any]]] = None,
        reduction_kwargs: Optional[Dict[str, Any]] = None,
        feature_names: Optional[Sequence[str]] = None,
        imbalance_strategy: str = "class_weight",
        seed: int = 42,
        feature_extract_ms_per_img: float = 0.0,
        save_dir: Optional[Path] = None,
        run_id: Optional[str] = None,
        n_jobs: Optional[int] = None,
        resume: bool = False,
        profile_name: str = "development_cpu",
        authorize_training: bool = False,
        is_smoke_test: bool = False,
    ) -> Dict[str, Any]:
        assert_phase_approved("7")
        if not is_smoke_test:
            assert_production_training_authorized(profile_name=profile_name, explicit_authorize=authorize_training)
        return run_classical_cv_and_val(
            model_id=model_id,
            estimator_name=estimator_name,
            X_train=X_train,
            y_train=y_train,
            train_sample_ids=train_sample_ids,
            cv_fold_train_ids=cv_fold_train_ids,
            cv_fold_val_ids=cv_fold_val_ids,
            X_val=X_val,
            y_val=y_val,
            val_sample_ids=val_sample_ids,
            task_type=task_type,
            hp_candidates=hp_candidates,
            reduction_kwargs=reduction_kwargs,
            feature_names=feature_names,
            imbalance_strategy=imbalance_strategy,
            seed=seed,
            feature_extract_ms_per_img=feature_extract_ms_per_img,
            save_dir=save_dir,
            run_id=run_id,
            n_jobs=n_jobs,
            resume=resume,
        )

    def run_pytorch(
        self,
        model: Any,
        model_id: str,
        train_dataset: Any,
        val_dataset: Any,
        y_train: np.ndarray,
        val_sample_ids: Sequence[str],
        task_type: str = "multiclass_12",
        input_shape: Tuple[int, ...] = (1, 40, 24),
        imbalance_strategy: str = "class_weight",
        augmentation_policy: str = "none",
        lr: float = 1.0e-3,
        weight_decay: float = 1.0e-4,
        batch_size: int = 64,
        max_epochs: int = 20,
        patience: int = 6,
        seed: int = 42,
        save_dir: Optional[Path] = None,
        run_id: Optional[str] = None,
        differential_backbone_lr: bool = False,
        device: str = "cpu",
        use_amp: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
        resume: bool = False,
        profile_name: str = "development_cpu",
        authorize_training: bool = False,
        is_smoke_test: bool = False,
    ) -> Dict[str, Any]:
        assert_phase_approved("8")
        if not is_smoke_test:
            assert_production_training_authorized(profile_name=profile_name, explicit_authorize=authorize_training)
        return train_pytorch_model(
            model=model,
            model_id=model_id,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            y_train=y_train,
            val_sample_ids=val_sample_ids,
            task_type=task_type,
            input_shape=input_shape,
            imbalance_strategy=imbalance_strategy,
            augmentation_policy=augmentation_policy,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            seed=seed,
            save_dir=save_dir,
            run_id=run_id,
            differential_backbone_lr=differential_backbone_lr,
            device=device,
            use_amp=use_amp,
            num_workers=num_workers,
            pin_memory=pin_memory,
            resume=resume,
        )
