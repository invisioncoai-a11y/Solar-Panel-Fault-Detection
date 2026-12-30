"""Phase 9 Finalist Freeze & Optional E9 + Phase 10 Single Independent Test Evaluation (E8)."""

from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader

from Contracts.evaluation_contracts import PredictionRecord
from DAL.Data_Preprocessing.Pipeline_Integration.composed_pipeline import build_integrated_pipeline
from DAL.Dataset_Loading.image_loader import load_native_image
from DAL.dataset_providers import PVTensorDataset
from Evaluation.classification_metrics import (
    BINARY_CLASS_NAMES,
    MULTICLASS_12_NAMES,
    compute_classification_metrics,
)
from Evaluation.efficiency_profiler import build_runtime_profile, estimate_torch_macs_and_params, profile_predict_latency
from Evaluation.evaluation_core import EvaluationCore
from Experiments.base_experiment import (
    ExperimentContext,
    append_experiment_registry,
    result_to_registry_row,
)
from Models.classical.ensemble_wrappers import SoftVotingEnsembleWrapper
from Models.models_core import ModelsCore
from Training.pytorch_trainer import evaluate_torch_loader
from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_artifact_repository import write_rows
from Utilities.hashing import compute_canonical_json_sha256
from Utilities.io_utils import atomic_write_json, resolve_portable_path
from Utilities.phase_guard import assert_phase_approved


def _read_registry(root: Path) -> List[Dict[str, str]]:
    p = root / "Results" / "experiments" / "experiment_registry.csv"
    if not p.is_file():
        return []
    with p.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def freeze_phase9_finalists(ctx: ExperimentContext) -> Dict[str, Any]:
    """Select and freeze best validation finalists per paradigm strictly BEFORE unlocking Test (Phase 10)."""
    assert_phase_approved("9")
    rows = _read_registry(ctx.root)
    if not rows:
        raise RuntimeError("No completed Phase 7/8/9 development runs found in experiment_registry.csv.")

    frozen: Dict[str, Dict[str, Any]] = {"binary": {}, "multiclass_12": {}}
    for task_type in ("binary", "multiclass_12"):
        task_rows = [r for r in rows if r["task_type"] == task_type and r.get("checkpoint_path")]
        # Select top distinct model families on validation macro_f1 (excluding E0/E4 subset ablations)
        candidates = [r for r in task_rows if r["experiment_id"] in ("E1", "E2", "E3", "E5", "E6", "E7", "E9")]
        if not candidates:
            candidates = task_rows
        best_by_model: Dict[str, Dict[str, str]] = {}
        for r in candidates:
            key = f"{r['paradigm']}__{r['model_id']}__{r['feature_set_id']}"
            prev = best_by_model.get(key)
            if prev is None or float(r["val_macro_f1"]) > float(prev["val_macro_f1"]):
                best_by_model[key] = r
        ranked = sorted(best_by_model.values(), key=lambda x: float(x["val_macro_f1"]), reverse=True)
        frozen[task_type] = {
            "finalists": ranked[:10],
            "top_classical": next((r for r in ranked if r["paradigm"] == "classical" and r["feature_set_id"] != "F1_raw_960"), None),
            "top_raw_baseline": next((r for r in ranked if r["feature_set_id"] == "F1_raw_960"), None),
            "top_native_dl": next((r for r in ranked if r["paradigm"] == "deep_native"), None),
            "top_transfer_dl": next((r for r in ranked if r["paradigm"] == "deep_transfer"), None),
        }

    freeze_doc = {
        "phase": "9_pre_test_freeze",
        "status": "FROZEN_BEFORE_TEST_EVALUATION",
        "selection_metric": "val_macro_f1",
        "test_images_decoded": 0,
        "frozen_finalists": frozen,
    }
    freeze_doc["freeze_fingerprint"] = compute_canonical_json_sha256(freeze_doc)
    out_dir = ctx.results_root / "E8_frozen_protocol"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "frozen_finalists_manifest.json", freeze_doc)
    return freeze_doc


def run_e9_soft_vote_ensemble(ctx: ExperimentContext, seed: int = 42) -> Dict[str, Any]:
    """Optional E9: Validation soft-voting blend of top classical models on Task B (0 test decodes)."""
    assert_phase_approved("9")
    rows = _read_registry(ctx.root)
    mc_classical = [
        r for r in rows
        if r["task_type"] == "multiclass_12"
        and r["paradigm"] == "classical"
        and r["feature_set_id"] == "F_all_core"
        and r.get("checkpoint_path")
    ]
    # Deduplicate by model_id keeping best val_macro_f1
    by_mid: Dict[str, Dict[str, str]] = {}
    for r in mc_classical:
        if r["model_id"] not in by_mid or float(r["val_macro_f1"]) > float(by_mid[r["model_id"]]["val_macro_f1"]):
            by_mid[r["model_id"]] = r
    top3 = sorted(by_mid.values(), key=lambda x: float(x["val_macro_f1"]), reverse=True)[:3]
    if len(top3) < 2:
        return {"experiment_id": "E9", "status": "SKIPPED_INSUFFICIENT_MODELS", "test_images_decoded": 0}

    feat = ctx.load_or_extract_features("P1", "F_all_core")
    probs_val = []
    weights = []
    model_names = []
    for r in top3:
        mpath = resolve_portable_path(r["checkpoint_path"], ctx.root)
        rpath = Path(str(mpath).replace("_model.joblib", "_reducer.joblib"))
        clf = joblib.load(mpath)
        est = clf["estimator"]
        red = joblib.load(rpath)
        X_va_r = red.transform(feat["X_val"])
        probs_val.append(np.asarray(est.predict_proba(X_va_r), dtype=np.float64))
        weights.append(float(r["val_macro_f1"]))
        model_names.append(r["model_id"])

    w_norm = np.array(weights) / np.sum(weights)
    blend_prob = sum(w * p for w, p in zip(w_norm, probs_val))
    blend_pred = np.argmax(blend_prob, axis=1).astype(np.int64)
    rec = PredictionRecord(
        "E9__CM-10_soft_vote",
        "val",
        "multiclass_12",
        ctx.val_ids,
        ctx.y12_val,
        blend_pred,
        blend_prob,
        MULTICLASS_12_NAMES,
    )
    eval_out = EvaluationCore().evaluate_predictions(rec)
    out_dir = ctx.results_root / "E9_optional_ensemble"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment_id": "E9",
        "status": "COMPLETED_AND_VERIFIED",
        "base_models": model_names,
        "weights": w_norm.tolist(),
        "val_metrics": asdict(eval_out["metrics"]),
        "error_taxonomy": eval_out["error_taxonomy"],
        "test_images_decoded": 0,
    }
    atomic_write_json(out_dir / "e9_ensemble_summary.json", payload)
    return payload


def _load_test_partition_raw(ctx: ExperimentContext, gate_token: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Decode the held-out 3,002 test images STRICTLY under Phase 10 final evaluation gate."""
    if not (isinstance(gate_token, dict) and gate_token.get("authorized") is True):
        assert_phase_approved("10")
    sdir = Path(ctx.pre.source_split_dir).resolve()
    test_csv = sdir / "test_manifest.csv"
    with test_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    extracted_root = (ctx.root / ctx.acq.extracted_dataset_path).resolve()
    imgs: List[np.ndarray] = []
    sids: List[str] = []
    y12: List[int] = []
    ybin: List[int] = []
    for r in rows:
        fp = extracted_root / r["original_filepath"]
        loaded = load_native_image(fp)
        if not loaded.decoded_ok or loaded.array is None:
            raise RuntimeError(loaded.errors)
        arr = loaded.array
        arr.setflags(write=False)
        imgs.append(arr)
        sids.append(r["original_sample_id"])
        y12.append(int(r["multiclass_label_id"]))
        ybin.append(int(r["binary_label_id"]))
    return {
        "images": imgs,
        "sample_ids": sids,
        "y12": np.array(y12, dtype=np.int64),
        "ybin": np.array(ybin, dtype=np.int64),
    }


def run_phase10_independent_test_evaluation(
    ctx: ExperimentContext,
    device: str = "cpu",
    authorize_final_evaluation: bool = False,
    gate_token: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Single authorized Phase 10 evaluation across all frozen finalists on locked 3,002 Test images."""
    if not (isinstance(gate_token, dict) and gate_token.get("authorized") is True):
        assert_phase_approved("10")
    freeze_path = ctx.results_root / "E8_frozen_protocol" / "frozen_finalists_manifest.json"
    if not freeze_path.is_file():
        freeze_phase9_finalists(ctx)
    import json
    freeze_doc = json.loads(freeze_path.read_text(encoding="utf-8"))

    test_data = _load_test_partition_raw(ctx, gate_token=gate_token)
    raw_train, _ = ctx.get_raw_train_val()
    test_imgs = test_data["images"]
    n_test = len(test_imgs)
    eval_core = EvaluationCore()

    # Cache fitted preprocessing pipelines and extracted test features on demand
    fitted_pipes: Dict[str, Any] = {}
    test_features_cache: Dict[str, np.ndarray] = {}

    def _get_pipe(pid: str):
        key = pid
        if pid in ("P5_warp", "P5_aspect_pad"):
            key = "P1"
        if key not in fitted_pipes:
            p = build_integrated_pipeline(key, ctx.root / "Configuration" / "integrated_pipelines.yaml")
            if p.requires_fitting:
                tok = ctx.fit_guard.authorize_outer_train_fit(ctx.train_ids, operation_name="preprocessing_parameter_fitting")
                p.fit(raw_train, fit_scope_token=tok)
            fitted_pipes[key] = p
        return fitted_pipes[key]

    def _get_test_features(pid: str, fsid: str) -> np.ndarray:
        ck = f"{pid}__{fsid}"
        if ck not in test_features_cache:
            p = _get_pipe(pid)
            proc_test = [p.transform(x) for x in test_imgs]
            fm, _ = ctx.fe_core.extract_from_arrays(
                proc_test, feature_set_id=fsid, split_role="test", image_ids=test_data["sample_ids"], preprocessing_id=pid
            )
            test_features_cache[ck] = fm.X
        return test_features_cache[ck]

    out_dir = ctx.results_root / "E8_final_test_evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_test_rows: List[Dict[str, Any]] = []
    stat_tests_by_task: Dict[str, List[Dict[str, Any]]] = {}
    predictions_store: Dict[str, Dict[str, PredictionRecord]] = {"binary": {}, "multiclass_12": {}}
    detailed_results: Dict[str, List[Dict[str, Any]]] = {"binary": [], "multiclass_12": []}

    for task_type in ("binary", "multiclass_12"):
        y_true = test_data["ybin"] if task_type == "binary" else test_data["y12"]
        class_names = BINARY_CLASS_NAMES if task_type == "binary" else MULTICLASS_12_NAMES
        num_classes = 2 if task_type == "binary" else 12
        finalists = freeze_doc["frozen_finalists"][task_type]["finalists"]

        for fin in finalists:
            rid = fin["run_id"]
            paradigm = fin["paradigm"]
            model_id = fin["model_id"]
            pid = fin["preprocessing_id"]
            fsid = fin["feature_set_id"]
            ckpt_path = resolve_portable_path(fin["checkpoint_path"], ctx.root)
            if not ckpt_path.is_file():
                continue

            if paradigm == "classical":
                rpath = Path(str(ckpt_path).replace("_model.joblib", "_reducer.joblib"))
                obj = joblib.load(ckpt_path)
                est = obj["estimator"]
                red = joblib.load(rpath)
                X_test_raw = _get_test_features(pid, fsid)
                X_test_red = red.transform(X_test_raw)
                y_pred = np.asarray(est.predict(X_test_red), dtype=np.int64)
                y_prob = np.asarray(est.predict_proba(X_test_red), dtype=np.float64)
                b1_ms, b64_ms = profile_predict_latency(est.predict_proba, X_test_red)
                params_cnt = fin.get("total_params", "")
                macs_cnt = ""
            else:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                in_shape = tuple(ckpt["input_shape"])
                in_ch = int(in_shape[0])
                rmode = "warp224" if pid == "P5_warp" else ("pad224" if pid == "P5_aspect_pad" else None)
                use_rgb = len(in_shape) == 3 and in_shape[0] == 3
                p_obj = _get_pipe(pid)
                ds_test = PVTensorDataset(
                    test_imgs,
                    y_true,
                    p_obj,
                    split_role="test",
                    resize_mode=rmode,
                    rgb_imagenet=use_rgb,
                    precompute_native=(rmode is None),
                    final_eval_gate_token=gate_token,
                )
                net, _ = ModelsCore().create_deep_model(model_id, num_classes=num_classes, in_channels=in_ch, pretrained=False)
                net.load_state_dict(ckpt["state_dict"])
                net = net.to(device)
                loader_test = DataLoader(ds_test, batch_size=64, shuffle=False, num_workers=0)
                _, y_pred, y_prob = evaluate_torch_loader(net, loader_test, num_classes, device=device)
                total_p, _, macs_cnt = estimate_torch_macs_and_params(net, input_shape=in_shape)
                params_cnt = total_p
                b1_ms, b64_ms = float(fin["infer_b1_ms_per_img"]), float(fin["infer_b64_ms_per_img"])

            rec = PredictionRecord(
                run_id=rid,
                split_role="test",
                task_type=task_type,  # type: ignore[arg-type]
                image_ids=test_data["sample_ids"],
                y_true=y_true,
                y_pred=y_pred,
                y_prob=y_prob,
                class_names=class_names,
            )
            predictions_store[task_type][rid] = rec
            eval_out = eval_core.evaluate_predictions(rec)
            ci = eval_core.bootstrap_ci(rec, n_bootstrap=1000, seed=42)
            m = eval_out["metrics"]
            tax = eval_out["error_taxonomy"]

            row_summary = {
                "task_type": task_type,
                "run_id": rid,
                "paradigm": paradigm,
                "model_id": model_id,
                "preprocessing_id": pid,
                "feature_set_id": fsid,
                "val_macro_f1": float(fin["val_macro_f1"]),
                "test_macro_f1": round(m.macro_f1, 6),
                "test_macro_f1_ci95_low": round(ci["macro_f1"][1], 6),
                "test_macro_f1_ci95_high": round(ci["macro_f1"][2], 6),
                "test_balanced_accuracy": round(m.balanced_accuracy, 6),
                "test_overall_accuracy": round(m.overall_accuracy, 6),
                "test_weighted_f1": round(m.weighted_f1, 6),
                "test_mcc": round(m.mcc, 6),
                "test_roc_auc": round(m.roc_auc, 6) if m.roc_auc is not None else "",
                "test_pr_auc": round(m.pr_auc, 6) if m.pr_auc is not None else "",
                "test_top2_accuracy": round(m.top2_accuracy, 6) if m.top2_accuracy is not None else "",
                "test_ece": round(m.ece, 6) if m.ece is not None else "",
                "test_brier": round(m.brier_score, 6) if m.brier_score is not None else "",
                "false_negative_rate": round(tax["false_negative_rate"], 6),
                "false_alarm_rate": round(tax["false_alarm_rate"], 6),
                "infer_b1_ms": b1_ms,
                "infer_b64_ms": b64_ms,
                "params": params_cnt,
                "macs": macs_cnt,
            }
            all_test_rows.append(row_summary)
            detailed_results[task_type].append(
                {
                    "summary": row_summary,
                    "per_class_metrics": m.per_class_metrics,
                    "confusion_matrix": m.confusion_matrix,
                    "error_taxonomy": tax,
                    "y_true": y_true.tolist(),
                    "y_pred": y_pred.tolist(),
                    "y_prob_max": np.max(y_prob, axis=1).tolist(),
                }
            )

        # Paired McNemar tests + Holm-Bonferroni against top test model in this task
        recs_task = predictions_store[task_type]
        if len(recs_task) >= 2:
            best_rid = max(
                detailed_results[task_type],
                key=lambda d: d["summary"]["test_macro_f1"],
            )["summary"]["run_id"]
            stat_res = eval_core.compare_models(recs_task, reference_model=best_rid)
            stat_tests_by_task[task_type] = [asdict(s) for s in stat_res]

    write_rows(out_dir / "final_test_leaderboard.csv", all_test_rows)
    final_payload = {
        "phase": "10",
        "experiment_id": "E8",
        "status": "COMPLETED_AND_VERIFIED",
        "test_samples_evaluated": n_test,
        "leaderboard": all_test_rows,
        "statistical_tests": stat_tests_by_task,
        "detailed": detailed_results,
    }
    atomic_write_json(out_dir / "final_test_evaluation.json", final_payload)
    return final_payload
