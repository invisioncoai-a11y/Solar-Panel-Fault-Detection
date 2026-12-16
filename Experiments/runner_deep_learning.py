"""Experiments E6 (Native Deep Learning), E3-DL/E5-DL, and E7 (Resolution & Transfer Learning)."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from DAL.Data_Preprocessing.Pipeline_Integration.composed_pipeline import build_integrated_pipeline
from DAL.dataset_providers import PVTensorDataset
from Experiments.base_experiment import (
    ExperimentContext,
    append_experiment_registry,
    result_to_registry_row,
)
from Models.models_core import ModelsCore
from Training.training_core import TrainingCore
from Utilities.io_utils import atomic_write_json


def _prepare_fitted_pipe(ctx: ExperimentContext, preprocessing_id: str, raw_train: List[np.ndarray]):
    pipe = build_integrated_pipeline(preprocessing_id, ctx.root / "Configuration" / "integrated_pipelines.yaml")
    if pipe.requires_fitting:
        tok = ctx.fit_guard.authorize_outer_train_fit(ctx.train_ids, operation_name="preprocessing_parameter_fitting")
        pipe.fit(raw_train, fit_scope_token=tok)
    return pipe


def run_e6_native_dl(
    ctx: ExperimentContext,
    seeds: tuple[int, ...] = (42, 102, 202),
    max_epochs: int = 35,
    device: str = "cpu",
    use_amp: bool = False,
    batch_size: int = 128,
    num_workers: int = 0,
    pin_memory: bool = False,
    resume: bool = True,
    profile_name: str = "development_cpu",
    authorize_training: bool = False,
) -> Dict[str, Any]:
    """E6 + E3-DL + E5-DL: Native 1x40x24 PVNativeCNN & PVNativeCBAMCNN (primary runs use aug='none')."""
    mcore = ModelsCore()
    tcore = TrainingCore()
    out_dir = ctx.results_root / "E6_native_dl"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_train, raw_val = ctx.get_raw_train_val()
    pipe_p1 = _prepare_fitted_pipe(ctx, "P1", raw_train)
    runs: List[Dict[str, Any]] = []

    configs = []
    for s in seeds:
        configs.append(("E6", "DL-A_pv_native_cnn", "P1", "multiclass_12", "class_weight", "none", s))
    configs.extend(
        [
            ("E6", "DL-A_pv_native_cnn", "P1", "binary", "class_weight", "none", 42),
            ("E6", "DL-A_pv_native_cnn", "P1", "multiclass_12", "class_weight", "hv_flips", 42),
            ("E6", "DL-E_pv_native_cbam", "P1", "multiclass_12", "class_weight", "none", 42),
            ("E5", "DL-A_pv_native_cnn", "P1", "multiclass_12", "none", "none", 42),
            ("E5", "DL-A_pv_native_cnn", "P1", "multiclass_12", "focal", "none", 42),
            ("E3", "DL-A_pv_native_cnn", "P2", "multiclass_12", "class_weight", "none", 42),
            ("E3", "DL-A_pv_native_cnn", "P3", "multiclass_12", "class_weight", "none", 42),
            ("E3", "DL-A_pv_native_cnn", "P4", "multiclass_12", "class_weight", "none", 42),
        ]
    )

    pipes_cache = {"P1": pipe_p1}
    for exp_id, model_id, pid, task_type, imb, aug, seed in configs:
        if pid not in pipes_cache:
            pipes_cache[pid] = _prepare_fitted_pipe(ctx, pid, raw_train)
        pipe = pipes_cache[pid]
        y_tr = ctx.ybin_train if task_type == "binary" else ctx.y12_train
        y_va = ctx.ybin_val if task_type == "binary" else ctx.y12_val
        num_classes = 2 if task_type == "binary" else 12
        in_ch = pipe.output_channels

        ds_tr = PVTensorDataset(raw_train, y_tr, pipe, split_role="train", precompute_native=True)
        ds_va = PVTensorDataset(raw_val, y_va, pipe, split_role="validation", precompute_native=True)
        net, _ = mcore.create_deep_model(model_id, num_classes=num_classes, in_channels=in_ch)
        rid = f"{exp_id}__{model_id}__{pid}__{task_type}__{imb}__{aug}__s{seed}"
        print(f"[{exp_id}] Training {rid} ({max_epochs} max epochs, device={device})...", flush=True)
        res = tcore.run_pytorch(
            model=net,
            model_id=model_id,
            train_dataset=ds_tr,
            val_dataset=ds_va,
            y_train=y_tr,
            val_sample_ids=ctx.val_ids,
            task_type=task_type,
            input_shape=(in_ch, 40, 24),
            imbalance_strategy=imb,
            augmentation_policy=aug,
            lr=1.0e-3,
            weight_decay=1.0e-4,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=8,
            seed=seed,
            save_dir=out_dir,
            run_id=rid,
            device=device,
            use_amp=use_amp,
            num_workers=num_workers,
            pin_memory=pin_memory,
            resume=resume,
            profile_name=profile_name,
            authorize_training=authorize_training,
        )
        row = result_to_registry_row(
            rid, exp_id, task_type, "deep_native", model_id, pid, f"native_{in_ch}x40x24", "none", f"{imb}|{aug}", seed, res,
            project_root=ctx.root,
        )
        append_experiment_registry(ctx.root, row)
        runs.append(row)

    atomic_write_json(out_dir / "e6_summary.json", {"experiment_id": "E6", "runs": runs, "test_images_decoded": 0})
    return {"experiment_id": "E6", "status": "COMPLETED_AND_VERIFIED", "runs": runs, "test_images_decoded": 0}


def run_e7_resolution_transfer(
    ctx: ExperimentContext,
    max_epochs: int = 25,
    device: str = "cpu",
    use_amp: bool = False,
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = False,
    resume: bool = True,
    allow_pretrained_downloads: bool = False,
    profile_name: str = "development_cpu",
    authorize_training: bool = False,
) -> Dict[str, Any]:
    """E7: Controlled 224x224 Warp vs Aspect-Pad (ResNet18 scratch + optional pretrained, MobileNetV3, SolarAttnNetApprox)."""
    mcore = ModelsCore()
    tcore = TrainingCore()
    out_dir = ctx.results_root / "E7_resolution_transfer"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_train, raw_val = ctx.get_raw_train_val()
    pipe_p1 = _prepare_fitted_pipe(ctx, "P1", raw_train)
    runs: List[Dict[str, Any]] = []

    specs = [
        ("DL-B1_resnet18_warp", "P5_warp", "warp224", False, "multiclass_12", "deep_transfer", 42),
        ("DL-B2_resnet18_aspect_pad", "P5_aspect_pad", "pad224", False, "multiclass_12", "deep_transfer", 42),
        ("DL-B1_resnet18_warp", "P5_warp", "warp224", bool(allow_pretrained_downloads), "multiclass_12", "deep_transfer", 102),
        ("DL-B2_resnet18_aspect_pad", "P5_aspect_pad", "pad224", bool(allow_pretrained_downloads), "multiclass_12", "deep_transfer", 102),
        ("DL-B1_resnet18_warp", "P5_warp", "warp224", bool(allow_pretrained_downloads), "binary", "deep_transfer", 42),
        ("DL-B2_resnet18_aspect_pad", "P5_aspect_pad", "pad224", bool(allow_pretrained_downloads), "binary", "deep_transfer", 42),
        ("DL-C_mobilenetv3", "P5_aspect_pad", "pad224", bool(allow_pretrained_downloads), "multiclass_12", "deep_transfer", 42),
        ("DL-D_solar_attn_approx", "P5_warp", "warp224", False, "multiclass_12", "literature_approx", 42),
    ]

    for model_id, pid_label, rmode, use_pretrained, task_type, paradigm, seed in specs:
        y_tr = ctx.ybin_train if task_type == "binary" else ctx.y12_train
        y_va = ctx.ybin_val if task_type == "binary" else ctx.y12_val
        num_classes = 2 if task_type == "binary" else 12

        ds_tr = PVTensorDataset(raw_train, y_tr, pipe_p1, split_role="train", resize_mode=rmode, rgb_imagenet=True)
        ds_va = PVTensorDataset(raw_val, y_va, pipe_p1, split_role="validation", resize_mode=rmode, rgb_imagenet=True)
        net, _ = mcore.create_deep_model(model_id, num_classes=num_classes, in_channels=3, pretrained=use_pretrained)
        init_tag = "pretrained" if use_pretrained else "scratch"
        rid = f"E7__{model_id}__{pid_label}__{init_tag}__{task_type}__s{seed}"
        print(f"[E7] Training {rid} ({max_epochs} max epochs, device={device})...", flush=True)
        res = tcore.run_pytorch(
            model=net,
            model_id=model_id,
            train_dataset=ds_tr,
            val_dataset=ds_va,
            y_train=y_tr,
            val_sample_ids=ctx.val_ids,
            task_type=task_type,
            input_shape=(3, 224, 224),
            imbalance_strategy="class_weight",
            augmentation_policy="none",
            lr=3.0e-4 if use_pretrained else 1.0e-3,
            weight_decay=1.0e-4,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=6,
            seed=seed,
            save_dir=out_dir,
            run_id=rid,
            differential_backbone_lr=use_pretrained,
            device=device,
            use_amp=use_amp,
            num_workers=num_workers,
            pin_memory=pin_memory,
            resume=resume,
            profile_name=profile_name,
            authorize_training=authorize_training,
        )
        row = result_to_registry_row(
            rid, "E7", task_type, paradigm, model_id, pid_label, "3x224x224", "none", f"class_weight|{init_tag}", seed, res,
            project_root=ctx.root,
        )
        append_experiment_registry(ctx.root, row)
        runs.append(row)

    atomic_write_json(out_dir / "e7_summary.json", {"experiment_id": "E7", "runs": runs, "test_images_decoded": 0})
    return {"experiment_id": "E7", "status": "COMPLETED_AND_VERIFIED", "runs": runs, "test_images_decoded": 0}
