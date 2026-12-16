"""Deterministic PyTorch trainer supporting CPU/CUDA, AMP, periodic checkpoints, and resume."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from Contracts.evaluation_contracts import PredictionRecord
from Evaluation.classification_metrics import (
    BINARY_CLASS_NAMES,
    MULTICLASS_12_NAMES,
    compute_classification_metrics,
)
from Evaluation.efficiency_profiler import (
    artifact_size_mb,
    build_runtime_profile,
    estimate_torch_macs_and_params,
    profile_predict_latency,
)
from Training.augmentations import PVTrainAugmentor
from Training.losses import build_loss_fn
from Utilities.io_utils import atomic_write_json


def set_torch_deterministic(seed: int = 42, use_cuda: bool = False) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_torch_loader(
    model: nn.Module,
    loader: DataLoader,
    num_classes: int,
    device: str | torch.device = "cpu",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dev = torch.device(device)
    model.eval()
    ys: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(dev, non_blocking=True)
            logits = model(xb)
            p = torch.softmax(logits, dim=1).detach().cpu().numpy()
            ys.append(yb.numpy())
            probs.append(p)
    y_true = np.concatenate(ys, axis=0)
    y_prob = np.vstack(probs)
    y_pred = np.argmax(y_prob, axis=1).astype(np.int64)
    return y_true, y_pred, y_prob


def train_pytorch_model(
    model: nn.Module,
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
) -> Dict[str, Any]:
    """Train PyTorch network strictly on train_dataset with epoch checkpointing and resume."""
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested in train_pytorch_model, but CUDA is unavailable.")
    set_torch_deterministic(seed, use_cuda=(dev.type == "cuda"))

    t_start = time.perf_counter()
    num_classes = 2 if task_type == "binary" else 12
    class_names = BINARY_CLASS_NAMES if task_type == "binary" else MULTICLASS_12_NAMES
    rid = run_id or f"{model_id}_{task_type}_seed{seed}"

    model = model.to(dev)
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory and dev.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory and dev.type == "cuda"),
    )

    criterion = build_loss_fn(imbalance_strategy, y_train=y_train, num_classes=num_classes).to(dev)
    augmentor = PVTrainAugmentor(policy=augmentation_policy, seed=seed)

    if differential_backbone_lr and hasattr(model, "backbone") and hasattr(model.backbone, "fc"):
        head_params = list(model.backbone.fc.parameters())
        head_ids = {id(p) for p in head_params}
        base_params = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
        optimizer = torch.optim.AdamW(
            [{"params": base_params, "lr": lr * 0.2}, {"params": head_params, "lr": lr}],
            weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs))
    amp_enabled = bool(use_amp and dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_val_f1 = -1.0
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    epochs_no_improve = 0
    start_epoch = 1
    history: List[Dict[str, Any]] = []

    latest_ckpt = Path(save_dir) / f"{rid}_latest.pt" if save_dir is not None else None
    best_ckpt = Path(save_dir) / f"{rid}_best.pt" if save_dir is not None else None
    summary_file = Path(save_dir) / f"{rid}_summary.json" if save_dir is not None else None

    if resume and summary_file is not None and summary_file.is_file() and best_ckpt is not None and best_ckpt.is_file():
        saved = json.loads(summary_file.read_text(encoding="utf-8"))
        if saved.get("status") == "COMPLETED":
            from Evaluation.classification_metrics import EvaluationMetrics
            ckpt = torch.load(best_ckpt, map_location=dev, weights_only=False)
            model.load_state_dict(ckpt["state_dict"])
            return {
                "model": model,
                "best_epoch": int(saved["best_epoch"]),
                "best_val_macro_f1": float(saved["best_val_macro_f1"]),
                "history": saved["history"],
                "val_record": None,
                "val_metrics": EvaluationMetrics(**saved["val_metrics"]),
                "total_params": int(saved["total_params"]),
                "trainable_params": int(saved["trainable_params"]),
                "macs": int(saved["macs"]),
                "runtime_profile": build_runtime_profile(
                    train_wall_time_sec=float(saved["train_wall_time_sec"]),
                    infer_b1_ms_per_img=float(saved["infer_b1_ms"]),
                    infer_b64_ms_per_img=float(saved["infer_b64_ms"]),
                    device_descriptor=str(dev),
                ),
                "checkpoint_path": str(best_ckpt),
                "disk_size_mb": float(saved["disk_size_mb"]),
                "resumed_from_existing": True,
            }

    if resume and latest_ckpt is not None and latest_ckpt.is_file():
        ckpt = torch.load(latest_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt["best_val_f1"])
        best_epoch = int(ckpt["best_epoch"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        history = list(ckpt.get("history", []))
        if best_ckpt is not None and best_ckpt.is_file():
            best_state = torch.load(best_ckpt, map_location="cpu", weights_only=False)["state_dict"]

    for epoch in range(start_epoch, max_epochs + 1):
        model.train()
        ep_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = augmentor(xb).to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ep_loss += float(loss.item()) * len(yb)
            n_seen += len(yb)
        scheduler.step()

        y_val_t, y_val_p, y_val_prob = evaluate_torch_loader(model, val_loader, num_classes, device=dev)
        rec = PredictionRecord(
            run_id=rid,
            split_role="val",
            task_type=task_type,  # type: ignore[arg-type]
            image_ids=list(val_sample_ids),
            y_true=y_val_t,
            y_pred=y_val_p,
            y_prob=y_val_prob,
            class_names=class_names,
        )
        m = compute_classification_metrics(rec)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(ep_loss / max(1, n_seen), 6),
                "val_macro_f1": round(m.macro_f1, 6),
                "val_balanced_accuracy": round(m.balanced_accuracy, 6),
                "val_overall_accuracy": round(m.overall_accuracy, 6),
            }
        )
        if m.macro_f1 > best_val_f1 + 1.0e-5:
            best_val_f1 = m.macro_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            if best_ckpt is not None:
                best_ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"model_id": model_id, "task_type": task_type, "input_shape": input_shape, "state_dict": best_state},
                    best_ckpt,
                )
        else:
            epochs_no_improve += 1

        if latest_ckpt is not None:
            latest_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_f1": best_val_f1,
                    "best_epoch": best_epoch,
                    "epochs_no_improve": epochs_no_improve,
                    "history": history,
                },
                latest_ckpt,
            )

        if epochs_no_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    train_wall = time.perf_counter() - t_start

    y_val_t, y_val_p, y_val_prob = evaluate_torch_loader(model, val_loader, num_classes, device=dev)
    val_rec = PredictionRecord(
        run_id=rid,
        split_role="val",
        task_type=task_type,  # type: ignore[arg-type]
        image_ids=list(val_sample_ids),
        y_true=y_val_t,
        y_pred=y_val_p,
        y_prob=y_val_prob,
        class_names=class_names,
    )
    val_metrics = compute_classification_metrics(val_rec)
    total_p, train_p, macs = estimate_torch_macs_and_params(model, input_shape=input_shape)

    sample_x = np.stack([val_dataset[i][0].numpy() for i in range(min(64, len(val_dataset)))], axis=0)

    def _infer_np(x_arr: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            xt = torch.from_numpy(x_arr).to(dev)
            return torch.softmax(model(xt), dim=1).detach().cpu().numpy()

    b1_ms, b64_ms = profile_predict_latency(_infer_np, sample_x, n_b1_runs=50, n_b64_runs=10)

    ckpt_path = ""
    disk_mb = 0.0
    if save_dir is not None and best_ckpt is not None:
        sdir = Path(save_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        if not best_ckpt.is_file():
            torch.save(
                {"model_id": model_id, "task_type": task_type, "input_shape": input_shape, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
                best_ckpt,
            )
        ckpt_path = str(best_ckpt)
        disk_mb = artifact_size_mb(best_ckpt)
        atomic_write_json(
            sdir / f"{rid}_summary.json",
            {
                "run_id": rid,
                "status": "COMPLETED",
                "model_id": model_id,
                "task_type": task_type,
                "device": str(dev),
                "amp": amp_enabled,
                "augmentation_policy": augmentation_policy,
                "best_epoch": best_epoch,
                "best_val_macro_f1": round(best_val_f1, 6),
                "total_params": total_p,
                "trainable_params": train_p,
                "macs": macs,
                "history": history,
                "val_metrics": asdict(val_metrics),
                "train_wall_time_sec": round(train_wall, 4),
                "infer_b1_ms": b1_ms,
                "infer_b64_ms": b64_ms,
                "disk_size_mb": disk_mb,
            },
        )

    return {
        "model": model,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "history": history,
        "val_record": val_rec,
        "val_metrics": val_metrics,
        "total_params": total_p,
        "trainable_params": train_p,
        "macs": macs,
        "runtime_profile": build_runtime_profile(
            train_wall_time_sec=train_wall,
            infer_b1_ms_per_img=b1_ms,
            infer_b64_ms_per_img=b64_ms,
            device_descriptor=str(dev),
        ),
        "checkpoint_path": ckpt_path,
        "disk_size_mb": disk_mb,
    }
