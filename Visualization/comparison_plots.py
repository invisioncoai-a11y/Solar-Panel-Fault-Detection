"""Phase 10 comparison plots: Pareto frontier, ablation bars, E0 leakage delta, and feature importance."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_pareto_latency_vs_macro_f1(
    test_rows: List[Dict[str, Any]],
    task_type: str,
    out_path: Path,
    dpi: int = 150,
) -> str:
    subset = [r for r in test_rows if r.get("task_type") == task_type]
    if not subset:
        return ""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    colors = {
        "classical": "#2b5c8f",
        "deep_native": "#1b9e77",
        "deep_transfer": "#d95f02",
        "literature_approx": "#7570b3",
    }
    for r in subset:
        lat = max(1e-4, float(r.get("infer_b1_ms") or 0.01))
        mf1 = float(r["test_macro_f1"])
        p = r.get("paradigm", "classical")
        ax.scatter(lat, mf1, s=95, color=colors.get(p, "#333333"), alpha=0.88, edgecolors="black", linewidths=0.7)
        ax.annotate(
            f"{r['model_id']} ({r['feature_set_id']})" if p == "classical" else r["model_id"],
            (lat, mf1),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=7.5,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Batch=1 Inference Latency (ms / image, log scale)")
    ax.set_ylabel("Test Macro-F1")
    ax.set_title(f"Accuracy vs Inference Latency Pareto Frontier ({task_type})", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return str(out_path)


def plot_ablation_bar(
    items: List[tuple[str, float]],
    title: str,
    ylabel: str,
    out_path: Path,
    dpi: int = 150,
) -> str:
    if not items:
        return ""
    labels = [k for k, _ in items]
    vals = [float(v) for _, v in items]
    fig, ax = plt.subplots(figsize=(max(7.5, len(labels) * 0.65), 4.6))
    bars = ax.bar(np.arange(len(labels)), vals, color="#2b5c8f")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0.0, min(1.05, max(vals) + 0.09))
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return str(out_path)


def plot_top_features(top_features: List[Dict[str, Any]], out_path: Path, dpi: int = 150) -> str:
    if not top_features:
        return ""
    top15 = list(reversed(top_features[:15]))
    names = [r["feature_name"] for r in top15]
    scores = [float(r["val_perm_importance_mean"]) for r in top15]
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.barh(np.arange(len(names)), scores, color="#1b9e77")
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Validation Permutation Importance (Delta Macro-F1)")
    ax.set_title("Top-15 Domain PV Features on Validation Set (Phase 7 E4)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return str(out_path)
