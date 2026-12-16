"""Experiments E3 (Preprocessing Ablation), E4 (Feature/Subspace Ablation), and E5 (Imbalance)."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
from sklearn.inspection import permutation_importance

from Experiments.base_experiment import (
    ExperimentContext,
    append_experiment_registry,
    result_to_registry_row,
)
from Feature_Engineering.feature_registry import CORE_FEATURE_GROUPS
from Training.training_core import TrainingCore
from Utilities.io_utils import atomic_write_json


def run_e3_preprocessing_ablation(
    ctx: ExperimentContext,
    seed: int = 42,
    resume: bool = True,
    n_jobs: int = -1,
    profile_name: str = "development_cpu",
    authorize_training: bool = False,
) -> Dict[str, Any]:
    """E3: Compare P0_unit, P1, P2, P3, P4 on F_all_core across LogReg, RBF-SVM, RandomForest (Task B)."""
    trainer = TrainingCore()
    out_dir = ctx.results_root / "E3_preprocessing_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    r0 = {"reduction_id": "R0_scale_only", "method": "none", "scaler_type": "standard"}
    models = [
        ("CM-01_logreg", "LogisticRegression", [{"C": 1.0}, {"C": 10.0}], r0),
        ("CM-02_rbf_svm", "SVC_RBF", [{"C": 10.0, "gamma": "scale"}], r0),
        ("CM-03_random_forest", "RandomForestClassifier", [{"n_estimators": 250, "max_depth": None, "min_samples_leaf": 1}], r0),
    ]
    runs: List[Dict[str, Any]] = []
    for pid in ("P0_unit", "P1", "P2", "P3", "P4"):
        feat = ctx.load_or_extract_features(pid, "F_all_core")
        for model_id, est_name, hp_grid, red_kw in models:
            rid = f"E3__{model_id}__{pid}__F_all_core__multiclass_12__s{seed}"
            print(f"[E3] Running {rid}...", flush=True)
            res = trainer.run_classical(
                model_id=model_id,
                estimator_name=est_name,
                X_train=feat["X_train"],
                y_train=feat["y12_train"],
                train_sample_ids=ctx.train_ids,
                cv_fold_train_ids=ctx.bundle.cv_fold_train_ids,
                cv_fold_val_ids=ctx.bundle.cv_fold_val_ids,
                X_val=feat["X_val"],
                y_val=feat["y12_val"],
                val_sample_ids=ctx.val_ids,
                task_type="multiclass_12",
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
                rid, "E3", "multiclass_12", "classical", model_id, pid, "F_all_core", "R0_scale_only", "class_weight", seed, res,
                project_root=ctx.root,
            )
            append_experiment_registry(ctx.root, row)
            runs.append(row)

    atomic_write_json(out_dir / "e3_summary.json", {"experiment_id": "E3", "runs": runs, "test_images_decoded": 0})
    return {"experiment_id": "E3", "status": "COMPLETED_AND_VERIFIED", "runs": runs, "test_images_decoded": 0}


def run_e4_feature_and_subspace_ablation(
    ctx: ExperimentContext,
    preprocessing_id: str = "P1",
    seed: int = 42,
    resume: bool = True,
    n_jobs: int = -1,
    profile_name: str = "development_cpu",
    authorize_training: bool = False,
) -> Dict[str, Any]:
    """E4: Individual group, Leave-One-Group-Out, CorrPrune/MI/PCA/LDA, and Top-20 Validation importances."""
    trainer = TrainingCore()
    out_dir = ctx.results_root / "E4_feature_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_full = ctx.load_or_extract_features(preprocessing_id, "F_all_plus_freq")
    names_411 = feat_full["feature_names"]
    X_tr_411, X_va_411 = feat_full["X_train"], feat_full["X_val"]
    y_tr, y_va = feat_full["y12_train"], feat_full["y12_val"]

    r0 = {"reduction_id": "R0_scale_only", "method": "none", "scaler_type": "standard"}
    runs: List[Dict[str, Any]] = []

    subsets: List[tuple[str, List[int], List[str]]] = []
    for gid in CORE_FEATURE_GROUPS + ["F8_frequency_optional"]:
        cols = [i for i, n in enumerate(names_411) if n.startswith(gid + "__")]
        subsets.append((gid, cols, [names_411[i] for i in cols]))
    core_cols = [i for i, n in enumerate(names_411) if not n.startswith("F8_frequency_optional__")]
    subsets.append(("F_all_core", core_cols, [names_411[i] for i in core_cols]))
    subsets.append(("F_all_plus_freq", list(range(len(names_411))), list(names_411)))
    for dropped in CORE_FEATURE_GROUPS:
        cols = [i for i in core_cols if not names_411[i].startswith(dropped + "__")]
        subsets.append((f"LOGO_no_{dropped}", cols, [names_411[i] for i in cols]))

    for subset_id, cols, sub_names in subsets:
        rid = f"E4_group__{subset_id}__CM-03_random_forest__s{seed}"
        print(f"[E4] Group ablation {subset_id} (dim={len(cols)})...", flush=True)
        res = trainer.run_classical(
            model_id="CM-03_random_forest",
            estimator_name="RandomForestClassifier",
            X_train=X_tr_411[:, cols],
            y_train=y_tr,
            train_sample_ids=ctx.train_ids,
            cv_fold_train_ids=ctx.bundle.cv_fold_train_ids,
            cv_fold_val_ids=ctx.bundle.cv_fold_val_ids,
            X_val=X_va_411[:, cols],
            y_val=y_va,
            val_sample_ids=ctx.val_ids,
            task_type="multiclass_12",
            hp_candidates=[{"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 2}],
            reduction_kwargs=r0,
            feature_names=sub_names,
            imbalance_strategy="class_weight",
            seed=seed,
            save_dir=out_dir,
            run_id=rid,
            n_jobs=n_jobs,
            resume=resume,
            profile_name=profile_name,
            authorize_training=authorize_training,
        )
        row = result_to_registry_row(
            rid, "E4", "multiclass_12", "classical", "CM-03_random_forest", preprocessing_id, subset_id, "R0_scale_only", "class_weight", seed, res,
            project_root=ctx.root,
        )
        row["total_params"] = len(cols)
        append_experiment_registry(ctx.root, row)
        runs.append(row)

    X_tr_core = X_tr_411[:, core_cols]
    X_va_core = X_va_411[:, core_cols]
    core_names = [names_411[i] for i in core_cols]

    reduction_configs = [
        ("R0_scale_only", {"reduction_id": "R0_scale_only", "method": "none", "scaler_type": "standard"}),
        ("R1_corr_prune_95", {"reduction_id": "R1_corr_prune_95", "method": "corr_prune", "scaler_type": "standard", "corr_threshold": 0.95}),
        ("R2_mi_top100", {"reduction_id": "R2_mi_top100", "method": "mi_topk", "scaler_type": "standard", "mi_top_k": 100}),
        ("R2_mi_top200", {"reduction_id": "R2_mi_top200", "method": "mi_topk", "scaler_type": "standard", "mi_top_k": 200}),
        ("R3_pca_90", {"reduction_id": "R3_pca_90", "method": "pca", "scaler_type": "standard", "pca_n_components": 0.90}),
        ("R3_pca_95", {"reduction_id": "R3_pca_95", "method": "pca", "scaler_type": "standard", "pca_n_components": 0.95}),
        ("R4_lda_11", {"reduction_id": "R4_lda_11", "method": "lda", "scaler_type": "standard", "lda_n_components": 11}),
    ]
    for red_id, red_kw in reduction_configs:
        for model_id, est_name, hp in (
            ("CM-01_logreg", "LogisticRegression", [{"C": 1.0}]),
            ("CM-02_rbf_svm", "SVC_RBF", [{"C": 10.0, "gamma": "scale"}]),
            ("CM-04_knn", "KNeighborsClassifier", [{"n_neighbors": 7, "metric": "cosine", "weights": "distance"}]),
        ):
            rid = f"E4_red__{red_id}__{model_id}__s{seed}"
            print(f"[E4] Subspace {red_id} + {model_id}...", flush=True)
            res = trainer.run_classical(
                model_id=model_id,
                estimator_name=est_name,
                X_train=X_tr_core,
                y_train=y_tr,
                train_sample_ids=ctx.train_ids,
                cv_fold_train_ids=ctx.bundle.cv_fold_train_ids,
                cv_fold_val_ids=ctx.bundle.cv_fold_val_ids,
                X_val=X_va_core,
                y_val=y_va,
                val_sample_ids=ctx.val_ids,
                task_type="multiclass_12",
                hp_candidates=hp,
                reduction_kwargs=red_kw,
                feature_names=core_names,
                imbalance_strategy="class_weight",
                seed=seed,
                save_dir=out_dir,
                run_id=rid,
                n_jobs=n_jobs,
                resume=resume,
                profile_name=profile_name,
                authorize_training=authorize_training,
            )
            row = result_to_registry_row(
                rid, "E4", "multiclass_12", "classical", model_id, preprocessing_id, "F_all_core", red_id, "class_weight", seed, res,
                project_root=ctx.root,
            )
            row["total_params"] = res["reducer"].output_dim
            append_experiment_registry(ctx.root, row)
            runs.append(row)

    rf_ref = trainer.run_classical(
        model_id="CM-03_random_forest",
        estimator_name="RandomForestClassifier",
        X_train=X_tr_core,
        y_train=y_tr,
        train_sample_ids=ctx.train_ids,
        cv_fold_train_ids=ctx.bundle.cv_fold_train_ids,
        cv_fold_val_ids=ctx.bundle.cv_fold_val_ids,
        X_val=X_va_core,
        y_val=y_va,
        val_sample_ids=ctx.val_ids,
        task_type="multiclass_12",
        hp_candidates=[{"n_estimators": 250, "max_depth": 20, "min_samples_leaf": 2}],
        reduction_kwargs=r0,
        feature_names=core_names,
        imbalance_strategy="class_weight",
        seed=seed,
        n_jobs=n_jobs,
        profile_name=profile_name,
        authorize_training=authorize_training,
    )
    X_va_scaled = rf_ref["reducer"].transform(X_va_core)
    kept_names = list(rf_ref["reducer"].kept_feature_names_ or core_names)
    perm = permutation_importance(
        rf_ref["model"].estimator,
        X_va_scaled,
        y_va,
        scoring="f1_macro",
        n_repeats=3,
        random_state=seed,
        n_jobs=n_jobs,
    )
    gini = rf_ref["model"].estimator.feature_importances_
    top_idx = np.argsort(-perm.importances_mean)[:25]
    top_features = [
        {
            "feature_name": kept_names[i],
            "val_perm_importance_mean": round(float(perm.importances_mean[i]), 6),
            "val_perm_importance_std": round(float(perm.importances_std[i]), 6),
            "rf_gini_importance": round(float(gini[i]), 6),
        }
        for i in top_idx
    ]

    payload = {
        "experiment_id": "E4",
        "status": "COMPLETED_AND_VERIFIED",
        "runs": runs,
        "top_features": top_features,
        "test_images_decoded": 0,
    }
    atomic_write_json(out_dir / "e4_summary.json", payload)
    return payload


def run_e5_imbalance_study(
    ctx: ExperimentContext,
    preprocessing_id: str = "P1",
    seeds: tuple[int, ...] = (42, 102, 202),
    resume: bool = True,
    n_jobs: int = -1,
    profile_name: str = "development_cpu",
    authorize_training: bool = False,
) -> Dict[str, Any]:
    """E5: Classical imbalance compensation study (none vs class_weight vs train_fold_smote) over 3 seeds."""
    trainer = TrainingCore()
    out_dir = ctx.results_root / "E5_imbalance_study"
    out_dir.mkdir(parents=True, exist_ok=True)
    feat = ctx.load_or_extract_features(preprocessing_id, "F_all_core")
    r0 = {"reduction_id": "R0_scale_only", "method": "none", "scaler_type": "standard"}

    runs: List[Dict[str, Any]] = []
    for seed in seeds:
        for strat in ("none", "class_weight", "train_fold_smote"):
            for model_id, est_name, hp in (
                ("CM-03_random_forest", "RandomForestClassifier", [{"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 2}]),
                ("CM-01_logreg", "LogisticRegression", [{"C": 1.0}]),
            ):
                rid = f"E5__{model_id}__{strat}__s{seed}"
                print(f"[E5] {rid}...", flush=True)
                res = trainer.run_classical(
                    model_id=model_id,
                    estimator_name=est_name,
                    X_train=feat["X_train"],
                    y_train=feat["y12_train"],
                    train_sample_ids=ctx.train_ids,
                    cv_fold_train_ids=ctx.bundle.cv_fold_train_ids,
                    cv_fold_val_ids=ctx.bundle.cv_fold_val_ids,
                    X_val=feat["X_val"],
                    y_val=feat["y12_val"],
                    val_sample_ids=ctx.val_ids,
                    task_type="multiclass_12",
                    hp_candidates=hp,
                    reduction_kwargs=r0,
                    feature_names=feat["feature_names"],
                    imbalance_strategy=strat,
                    seed=seed,
                    save_dir=out_dir,
                    run_id=rid,
                    n_jobs=n_jobs,
                    resume=resume,
                    profile_name=profile_name,
                    authorize_training=authorize_training,
                )
                row = result_to_registry_row(
                    rid, "E5", "multiclass_12", "classical", model_id, preprocessing_id, "F_all_core", "R0_scale_only", strat, seed, res,
                    project_root=ctx.root,
                )
                append_experiment_registry(ctx.root, row)
                runs.append(row)
    atomic_write_json(out_dir / "e5_classical_summary.json", {"experiment_id": "E5", "runs": runs, "test_images_decoded": 0})
    return {"experiment_id": "E5", "status": "COMPLETED_AND_VERIFIED", "runs": runs, "test_images_decoded": 0}
