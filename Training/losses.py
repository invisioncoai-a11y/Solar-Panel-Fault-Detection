"""Inverse-frequency weighted Cross-Entropy and Class-Balanced Focal Loss for PyTorch."""

from __future__ import annotations

from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_train_class_weights(
    y_train: np.ndarray,
    num_classes: int,
    mode: str = "balanced",
) -> torch.Tensor:
    """Compute class weights strictly from training split counts (never val or test)."""
    counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    total = float(np.sum(counts))
    if mode == "sqrt":
        w = np.sqrt(total / (float(num_classes) * counts))
    else:
        w = total / (float(num_classes) * counts)
    w = w / np.mean(w)
    return torch.tensor(w, dtype=torch.float32)


class BalancedFocalLoss(nn.Module):
    """Focal Loss with optional train-only per-class alpha weights."""

    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = float(gamma)
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            w = self.alpha[targets]
            focal = w * focal
        return torch.mean(focal)


def build_loss_fn(
    strategy: str,
    y_train: np.ndarray,
    num_classes: int,
) -> nn.Module:
    st = str(strategy).strip().lower()
    if st in ("none", "ce", "unweighted"):
        return nn.CrossEntropyLoss()
    if st in ("class_weight", "wce", "weighted"):
        w = compute_train_class_weights(y_train, num_classes, mode="balanced")
        return nn.CrossEntropyLoss(weight=w)
    if st == "sqrt_weight":
        w = compute_train_class_weights(y_train, num_classes, mode="sqrt")
        return nn.CrossEntropyLoss(weight=w)
    if st == "focal":
        w = compute_train_class_weights(y_train, num_classes, mode="sqrt")
        return BalancedFocalLoss(alpha=w, gamma=2.0)
    raise ValueError(f"Unsupported loss/imbalance strategy '{strategy}'.")
