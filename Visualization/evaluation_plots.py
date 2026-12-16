"""Phase 10 evaluation plots: normalized confusion matrices, per-class F1 bars, and calibration/error views."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Evaluation.classification_metrics import BINARY_CLASS_NAMES, MULTICLASS_12_NAMES


def plot_confusion_matrix(
    cm: List[List[int]],
    class_names: List[str],
    title: str,
    out_path: Path,
    dpi: int = 150,
) -> str:
    arr = np.asarray(cm, dtype=np.float64)
    row_sums = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    norm = arr / row_sums

    fig, ax = plt.subplots(figsize=(max(6.5, len(class_names) * 0.78), max(5.2, len(class_names) * 0.65)))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted Class", fontweight="bold")
    ax.set_ylabel("True Class", fontweight="bold")
    ax.set_title(title, fontsize=11, fontweight="bold")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = int(arr[i, j])
            pct = norm[i, j] * 100.0
            color = "white" if norm[i, j] > 0.55 else "black"
            txt = f"{val}\n({pct:.0f}%)" if len(class_names) <= 4 else (f"{val}" if val > 0 else "")
            if txt:
                ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=7 if len(class_names) > 4 else 9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return str(out_path)


def plot_per_class_f1_comparison(
    detailed_runs: List[Dict[str, Any]],
    out_path: Path,
    dpi: int = 150,
) -> str:
    if not detailed_runs:
        return ""
    fig, ax = plt.subplots(figsize=(13, 5.5))
    x = np.arange(len(MULTICLASS_12_NAMES))
    width = 0.8 / max(1, len(detailed_runs))
    for i, item in enumerate(detailed_runs):
        label = item["summary"]["model_id"]
        pcm = item["per_class_metrics"]
        f1s = [float(pcm.get(c, {}).get("f1", 0.0)) for c in MULTICLASS_12_NAMES]
        ax.bar(x + (i - (len(detailed_runs) - 1) / 2.0) * width, f1s, width=width, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels(MULTICLASS_12_NAMES, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Test F1-Score")
    ax.set_title("Per-Class Test F1 Comparison Across Finalist Paradigms (Task B)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return str(out_path)


def plot_training_curves(history: List[Dict[str, Any]], title: str, out_path: Path, dpi: int = 150) -> str:
    if not history:
        return ""
    epochs = [h["epoch"] for h in history]
    loss = [h["train_loss"] for h in history]
    f1 = [h["val_macro_f1"] for h in history]
    fig, ax1 = plt.subplots(figsize=(7.5, 4.2))
    ax1.plot(epochs, loss, marker="o", color="#d95f02", label="Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train Loss", color="#d95f02")
    ax2 = ax1.twinx()
    ax2.plot(epochs, f1, marker="s", color="#1b9e77", label="Val Macro-F1")
    ax2.set_ylabel("Validation Macro-F1", color="#1b9e77")
    ax1.set_title(title, fontsize=10, fontweight="bold")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return str(out_path)
