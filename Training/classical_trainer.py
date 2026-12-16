"""5-fold StratifiedGroupKFold classical trainer with fold-only scaling, reduction, and resumable CV search."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import joblib
import numpy as np

from Contracts.evaluation_contracts import PredictionRecord
from Evaluation.classification_metrics import (
    BINARY_CLASS_NAMES,
    MULTICLASS_12_NAMES,
    compute_classification_metrics,
)
from Evaluation.efficiency_profiler import artifact_size_mb, build_runtime_profile, profile_predict_latency
from Feature_Engineering.dimensionality_reduction import FeatureReductionPipeline
from Models.classical.classical_wrappers import create_classical_model
from Utilities.io_utils import atomic_write_json


def _apply_train_fold_smote(
    X_fold: np.ndarray,
    y_fold: np.ndarray,
    seed: int = 42,
    cap_ratio: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic lightweight minority linear-interpolation oversampling inside a single train fold."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y_fold, return_counts=True)
    max_cnt = int(np.max(counts))
    target_min = max(1, int(max_cnt * cap_ratio))
    X_parts = [X_fold]
    y_parts = [y_fold]
    for cls, cnt in zip(classes, counts):
        if int(cnt) >= target_min or int(cnt) < 2:
            continue
        need = target_min - int(cnt)
        cls_X = X_fold[y_fold == cls]
        idx_a = rng.integers(0, len(cls_X), size=need)
        idx_b = rng.integers(0, len(cls_X), size=need)
        alpha = rng.uniform(0.0, 1.0, size=(need, 1)).astype(np.float32)
        synth = cls_X[idx_a] + alpha * (cls_X[idx_b] - cls_X[idx_a])
        X_parts.append(synth.astype(np.float32))
        y_parts.append(np.full(need, cls, dtype=y_fold.dtype))
    return np.vstack(X_parts), np.concatenate(y_parts)


def run_classical_cv_and_val(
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
) -> Dict[str, Any]:
    """Run inner 5-fold SGKF CV hyperparameter selection on Train only, refit on full Train, evaluate on Val."""
    t_start = time.perf_counter()
    num_classes = 2 if task_type == "binary" else 12
    class_names = BINARY_CLASS_NAMES if task_type == "binary" else MULTICLASS_12_NAMES
    sid_to_idx = {sid: i for i, sid in enumerate(train_sample_ids)}
    red_kw = dict(reduction_kwargs or {"reduction_id": "R0_scale_only", "method": "none", "scaler_type": "standard"})
    cands = list(hp_candidates) if hp_candidates else [{}]
    rid = run_id or f"{model_id}_{task_type}_seed{seed}"

    # Check completed run reuse if resume=True
    if resume and save_dir is not None:
        sdir = Path(save_dir)
        sum_file = sdir / f"{rid}_summary.json"
        mod_file = sdir / f"{rid}_model.joblib"
        red_file = sdir / f"{rid}_reducer.joblib"
        if sum_file.is_file() and mod_file.is_file() and red_file.is_file():
            saved = json.loads(sum_file.read_text(encoding="utf-8"))
            from Evaluation.classification_metrics import EvaluationMetrics
            from Models.classical.classical_wrappers import ClassicalModelWrapper
            vm = saved["val_metrics"]
            val_metrics = EvaluationMetrics(**vm)
            return {
                "model": ClassicalModelWrapper.load(mod_file),
                "reducer": joblib.load(red_file),
                "best_hyperparameters": saved["best_hyperparameters"],
                "best_cv_macro_f1": float(saved["best_cv_macro_f1"]),
                "cv_search": saved["cv_search"],
                "val_record": None,
                "val_metrics": val_metrics,
                "runtime_profile": build_runtime_profile(
                    feature_extract_ms_per_img=feature_extract_ms_per_img,
                    train_wall_time_sec=float(saved["train_wall_time_sec"]),
                    infer_b1_ms_per_img=float(saved["infer_b1_ms"]),
                    infer_b64_ms_per_img=float(saved["infer_b64_ms"]),
                ),
                "model_path": str(mod_file),
                "disk_size_mb": float(saved["disk_size_mb"]),
                "resumed_from_existing": True,
            }

    fold_indices: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for fid in sorted(cv_fold_train_ids.keys()):
        tr_idx = np.array([sid_to_idx[s] for s in sorted(cv_fold_train_ids[fid]) if s in sid_to_idx], dtype=np.int64)
        va_idx = np.array([sid_to_idx[s] for s in sorted(cv_fold_val_ids[fid]) if s in sid_to_idx], dtype=np.int64)
        fold_indices.append((fid, tr_idx, va_idx))

    cv_prog_file = (Path(save_dir) / f"{rid}__cv_progress.json") if save_dir is not None else None
    cv_search_log: List[Dict[str, Any]] = []
    if resume and cv_prog_file is not None and cv_prog_file.is_file():
        prog_obj = json.loads(cv_prog_file.read_text(encoding="utf-8"))
        cv_search_log = list(prog_obj.get("cv_search", []))

    best_hp: Dict[str, Any] = cands[0]
    best_cv_score = -1.0
    for prev_entry in cv_search_log:
        if float(prev_entry["cv_macro_f1"]) > best_cv_score:
            best_cv_score = float(prev_entry["cv_macro_f1"])
            best_hp = dict(prev_entry["hyperparameters"])

    for cand_idx, hp in enumerate(cands):
        if cand_idx < len(cv_search_log):
            continue
        hp_eff = dict(hp)
        if n_jobs is not None and estimator_name in ("RandomForestClassifier", "KNeighborsClassifier"):
            hp_eff["n_jobs"] = int(n_jobs)
        if imbalance_strategy == "none" and estimator_name not in ("KNeighborsClassifier", "GaussianNB"):
            hp_eff["class_weight"] = None
        elif imbalance_strategy in ("class_weight", "balanced"):
            if estimator_name not in ("KNeighborsClassifier", "GaussianNB"):
                hp_eff["class_weight"] = "balanced"
        elif imbalance_strategy == "train_fold_smote":
            if estimator_name not in ("KNeighborsClassifier", "GaussianNB"):
                hp_eff["class_weight"] = None

        oof_pred = np.zeros(len(y_train), dtype=np.int64)
        covered = np.zeros(len(y_train), dtype=bool)

        for fid, tr_idx, va_idx in fold_indices:
            reducer = FeatureReductionPipeline(random_state=seed, **red_kw)
            X_f_tr = reducer.fit_transform(X_train[tr_idx], y_train=y_train[tr_idx], feature_names=feature_names)
            X_f_va = reducer.transform(X_train[va_idx])
            y_f_tr = y_train[tr_idx]

            if imbalance_strategy == "train_fold_smote":
                X_f_tr, y_f_tr = _apply_train_fold_smote(X_f_tr, y_f_tr, seed=seed + fid)

            cv_hp = dict(hp_eff)
            if estimator_name == "SVC_RBF":
                cv_hp["probability"] = False
            elif estimator_name == "LinearSVC_Calibrated":
                cv_hp["cv"] = 0
            clf = create_classical_model(
                model_id=model_id,
                estimator_name=estimator_name,
                num_classes=num_classes,
                input_dim=X_f_tr.shape[1],
                hyperparameters=cv_hp,
                seed=seed,
            )
            clf.fit(X_f_tr, y_f_tr)
            oof_pred[va_idx] = clf.predict(X_f_va)
            covered[va_idx] = True

        rec_cv = PredictionRecord(
            run_id=f"{rid}_cv",
            split_role="cv_oof",
            task_type=task_type,  # type: ignore[arg-type]
            image_ids=[train_sample_ids[i] for i in np.flatnonzero(covered)],
            y_true=y_train[covered],
            y_pred=oof_pred[covered],
            y_prob=None,
            class_names=class_names,
        )
        m_cv = compute_classification_metrics(rec_cv)
        score = m_cv.macro_f1
        entry = {
            "candidate_index": cand_idx,
            "hyperparameters": hp_eff,
            "cv_macro_f1": m_cv.macro_f1,
            "cv_balanced_accuracy": m_cv.balanced_accuracy,
            "cv_overall_accuracy": m_cv.overall_accuracy,
            "completed_folds": len(fold_indices),
        }
        cv_search_log.append(entry)
        if cv_prog_file is not None:
            atomic_write_json(cv_prog_file, {"run_id": rid, "status": "IN_PROGRESS", "cv_search": cv_search_log})
        if score > best_cv_score:
            best_cv_score = score
            best_hp = hp_eff

    # Refit winning configuration on full outer Train split ONLY
    final_reducer = FeatureReductionPipeline(random_state=seed, **red_kw)
    X_tr_red = final_reducer.fit_transform(X_train, y_train=y_train, feature_names=feature_names)
    y_tr_fit = y_train
    if imbalance_strategy == "train_fold_smote":
        X_tr_red, y_tr_fit = _apply_train_fold_smote(X_tr_red, y_train, seed=seed)

    final_model = create_classical_model(
        model_id=model_id,
        estimator_name=estimator_name,
        num_classes=num_classes,
        input_dim=X_tr_red.shape[1],
        hyperparameters=best_hp,
        seed=seed,
    )
    final_model.fit(X_tr_red, y_tr_fit)
    train_wall = time.perf_counter() - t_start

    # Transform & evaluate strictly on Validation
    X_val_red = final_reducer.transform(X_val)
    val_pred = final_model.predict(X_val_red)
    val_prob = final_model.predict_proba(X_val_red)
    val_rec = PredictionRecord(
        run_id=rid,
        split_role="val",
        task_type=task_type,  # type: ignore[arg-type]
        image_ids=list(val_sample_ids),
        y_true=y_val,
        y_pred=val_pred,
        y_prob=val_prob,
        class_names=class_names,
    )
    val_metrics = compute_classification_metrics(val_rec)
    b1_ms, b64_ms = profile_predict_latency(final_model.predict_proba, X_val_red)

    disk_mb = 0.0
    model_path = None
    if save_dir is not None:
        sdir = Path(save_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        model_path = final_model.save(sdir / f"{rid}_model.joblib")
        joblib.dump(final_reducer, sdir / f"{rid}_reducer.joblib")
        disk_mb = artifact_size_mb(model_path)
        atomic_write_json(
            sdir / f"{rid}_summary.json",
            {
                "run_id": rid,
                "status": "COMPLETED",
                "model_id": model_id,
                "estimator_name": estimator_name,
                "task_type": task_type,
                "best_hyperparameters": best_hp,
                "best_cv_macro_f1": round(best_cv_score, 6),
                "cv_search": cv_search_log,
                "reduced_dim": X_tr_red.shape[1],
                "val_metrics": asdict(val_metrics),
                "train_wall_time_sec": round(train_wall, 4),
                "infer_b1_ms": b1_ms,
                "infer_b64_ms": b64_ms,
                "disk_size_mb": disk_mb,
            },
        )
        if cv_prog_file is not None and cv_prog_file.is_file():
            cv_prog_file.unlink(missing_ok=True)

    return {
        "model": final_model,
        "reducer": final_reducer,
        "best_hyperparameters": best_hp,
        "best_cv_macro_f1": best_cv_score,
        "cv_search": cv_search_log,
        "val_record": val_rec,
        "val_metrics": val_metrics,
        "runtime_profile": build_runtime_profile(
            feature_extract_ms_per_img=feature_extract_ms_per_img,
            train_wall_time_sec=train_wall,
            infer_b1_ms_per_img=b1_ms,
            infer_b64_ms_per_img=b64_ms,
        ),
        "model_path": str(model_path) if model_path is not None else "",
        "disk_size_mb": disk_mb,
    }
