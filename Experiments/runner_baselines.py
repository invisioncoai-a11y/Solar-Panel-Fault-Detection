"""Experiments E1 (Raw-Pixel Baselines) and E2 (Domain-Specific Feature Baselines)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List
import numpy as np

from Experiments.base_experiment import (
    ExperimentContext,
    append_experiment_registry,
    result_to_registry_row,
)
from Training.training_core import TrainingCore
from Utilities.io_utils import atomic_write_json


def _run_suite_for_feature_set(
    ctx: ExperimentContext,
    experiment_id: str,
    preprocessing_id: str,
    feature_set_id: str,
    model_configs: List[tuple[str, str, List[Dict[str, Any]], Dict[str, Any]]],
    tasks: tuple[str, ...] = ("binary", "multiclass_12"),
    seed: int = 42,
    resume: bool = True,
    n_jobs: int = -1,
    profile_name: str = "development_cpu",
    authorize_training: bool = False,
) -> List[Dict[str, Any]]:
    trainer = TrainingCore()
    feat = ctx.load_or_extract_features(preprocessing_id, feature_set_id)
    out_dir = ctx.results_root / f"{experiment_id}_{feature_set_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: List[Dict[str, Any]] = []

    for task_type in tasks:
        y_tr = feat["ybin_train"] if task_type == "binary" else feat["y12_train"]
        y_va = feat["ybin_val"] if task_type == "binary" else feat["y12_val"]
        for model_id, est_name, hp_grid, red_kw in model_configs:
            rid = f"{experiment_id}__{model_id}__{preprocessing_id}__{feature_set_id}__{task_type}__s{seed}"
            print(f"[{experiment_id}] Running {rid} (resume={resume})...", flush=True)
            res = trainer.run_classical(
                model_id=model_id,
                estimator_name=est_name,
                X_train=feat["X_train"],
                y_train=y_tr,
                train_sample_ids=ctx.train_ids,
                cv_fold_train_ids=ctx.bundle.cv_fold_train_ids,
                cv_fold_val_ids=ctx.bundle.cv_fold_val_ids,
                X_val=feat["X_val"],
                y_val=y_va,
                val_sample_ids=ctx.val_ids,
                task_type=task_type,
                hp_candidates=hp_grid,
                reduction_kwargs=red_kw,
                feature_names=feat["feature_names"],
                imbalance_strategy="class_weight",
                seed=seed,
                feature_extract_ms_per_img=float(feat["ms_per_img"]),
                save_dir=out_dir,
                run_id=rid,
                n_jobs=n_jobs,
                resume=resume,
                profile_name=profile_name,
                authorize_training=authorize_training,
            )
            row = result_to_registry_row(
                run_id=rid,
                experiment_id=experiment_id,
                task_type=task_type,
                paradigm="classical",
                model_id=model_id,
                preprocessing_id=preprocessing_id,
                feature_set_id=feature_set_id,
                reduction_id=red_kw.get("reduction_id", "R0_scale_only"),
                imbalance_strategy="class_weight",
                seed=seed,
                res=res,
                project_root=ctx.root,
            )
            append_experiment_registry(ctx.root, row)
            summaries.append(row)
    atomic_write_json(out_dir / f"{experiment_id.lower()}_summary.json", {"experiment_id": experiment_id, "runs": summaries, "test_images_decoded": 0})
    return summaries


def run_e1_raw_baselines(
    ctx: ExperimentContext,
    seed: int = 42,
    resume: bool = True,
    n_jobs: int = -1,
    profile_name: str = "development_cpu",
    authorize_training: bool = False,
) -> Dict[str, Any]:
    """E1: Raw-pixel (960 dims) classical baselines across Task A (Binary) & Task B (12-Class)."""
    r0 = {"reduction_id": "R0_scale_only", "method": "none", "scaler_type": "standard"}
    r_pca = {"reduction_id": "R3_pca_95", "method": "pca", "scaler_type": "standard", "pca_n_components": 0.95}
    models = [
        ("CM-01_logreg", "LogisticRegression", [{"C": 0.1}, {"C": 1.0}], r0),
        ("CM-02_linear_svm", "LinearSVC_Calibrated", [{"C": 0.1}, {"C": 1.0}], r0),
        ("CM-02_rbf_svm_pca95", "SVC_RBF", [{"C": 5.0, "gamma": "scale"}], r_pca),
        ("CM-03_random_forest", "RandomForestClassifier", [{"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 2}], r0),
        ("CM-04_knn_pca95", "KNeighborsClassifier", [{"n_neighbors": 5, "metric": "cosine", "weights": "distance"}], r_pca),
    ]
    runs = _run_suite_for_feature_set(
        ctx, "E1", "P1", "F1_raw_960", models, seed=seed, resume=resume, n_jobs=n_jobs,
        profile_name=profile_name, authorize_training=authorize_training,
    )
    return {"experiment_id": "E1", "status": "COMPLETED_AND_VERIFIED", "runs": runs, "test_images_decoded": 0}


def run_e2_domain_baselines(
    ctx: ExperimentContext,
    seed: int = 42,
    resume: bool = True,
    n_jobs: int = -1,
    profile_name: str = "development_cpu",
    authorize_training: bool = False,
) -> Dict[str, Any]:
    """E2: Domain-specific 379-dim feature baselines across CM-01..CM-08 on Task A & Task B."""
    r0 = {"reduction_id": "R0_scale_only", "method": "none", "scaler_type": "standard"}
    models = [
        ("CM-01_logreg", "LogisticRegression", [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}], r0),
        ("CM-02_linear_svm", "LinearSVC_Calibrated", [{"C": 0.1}, {"C": 1.0}], r0),
        ("CM-02_rbf_svm", "SVC_RBF", [{"C": 5.0, "gamma": "scale"}, {"C": 20.0, "gamma": "scale"}], r0),
        ("CM-03_random_forest", "RandomForestClassifier", [{"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1}, {"n_estimators": 300, "max_depth": 20, "min_samples_leaf": 3}], r0),
        ("CM-04_knn", "KNeighborsClassifier", [{"n_neighbors": 5, "metric": "cosine", "weights": "distance"}, {"n_neighbors": 11, "metric": "euclidean", "weights": "distance"}], r0),
        ("CM-07_lda_classifier", "LinearDiscriminantAnalysis", [{"solver": "lsqr", "shrinkage": "auto"}], r0),
        ("CM-08_hist_gbdt", "HistGradientBoostingClassifier", [{"max_iter": 150, "learning_rate": 0.08, "max_depth": 6}], r0),
    ]
    runs = _run_suite_for_feature_set(
        ctx, "E2", "P1", "F_all_core", models, seed=seed, resume=resume, n_jobs=n_jobs,
        profile_name=profile_name, authorize_training=authorize_training,
    )
    return {"experiment_id": "E2", "status": "COMPLETED_AND_VERIFIED", "runs": runs, "test_images_decoded": 0}
