"""Decoupled Matplotlib visualizations for Phase 5.8 integrated composed pipelines."""

from pathlib import Path
from typing import Any, Dict, List
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_integration_visualizations(
    out_dir: Path,
    representatives: Dict[str, Dict[str, Any]],
    summary_rows: List[Dict[str, Any]],
    dpi: int = 120,
) -> List[str]:
    """Render training-only comparison grid of INT_P1..INT_P6 and pipeline summary metrics."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    # Figure 1: Sample Gallery across 4 representative fault classes & INT_P1..INT_P6
    target_classes = ["No-Anomaly", "Hot-Spot", "Diode", "Cracking"]
    available = [c for c in target_classes if c in representatives]
    if not available:
        available = sorted(representatives.keys())[:4]

    if available:
        cols = ["raw", "INT_P1_global_zscore_v1", "INT_P2_bilateral_rel_zscore_v1", "INT_P3_clahe_global_zscore_v1", "INT_P4_dual_zscore_bg_v1_ch1", "INT_P6_pad224_zscore_v1"]
        col_labels = ["Raw uint8", "INT_P1 (Global Z)", "INT_P2 (Bilat+Z)", "INT_P3 (CLAHE+Z)", "INT_P4 (BG Ch1)", "INT_P6 (224 Pad)"]
        fig, axes = plt.subplots(len(available), len(cols), figsize=(15, 2.8 * len(available)), squeeze=False)
        for r_idx, cname in enumerate(available):
            rec = representatives[cname]
            for c_idx, key in enumerate(cols):
                ax = axes[r_idx, c_idx]
                arr = rec.get(key)
                if arr is not None:
                    cmap = "inferno" if key != "INT_P4_dual_zscore_bg_v1_ch1" else "coolwarm"
                    ax.imshow(arr, cmap=cmap, aspect="auto")
                if r_idx == 0:
                    ax.set_title(col_labels[c_idx], fontsize=9, fontweight="bold")
                if c_idx == 0:
                    ax.set_ylabel(cname, fontsize=9, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle("Phase 5.8 Integrated Preprocessing Representations (Training Representatives Only)", fontsize=11, fontweight="bold")
        fig.tight_layout()
        p1 = out_dir / "01_integrated_pipelines_gallery.png"
        fig.savefig(p1, dpi=dpi)
        plt.close(fig)
        generated.append(str(p1))

    # Figure 2: Runtime & output distribution summary
    if summary_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        pids = [r["research_alias"] for r in summary_rows]
        means = [float(r["train_mean"]) for r in summary_rows]
        stds = [float(r["train_std"]) for r in summary_rows]
        runtimes = [float(r["runtime_seconds"]) for r in summary_rows]

        x = np.arange(len(pids))
        ax1.bar(x - 0.18, means, width=0.35, label="Train Mean", color="#2b5c8f")
        ax1.bar(x + 0.18, stds, width=0.35, label="Train Std", color="#d95f02")
        ax1.set_xticks(x)
        ax1.set_xticklabels(pids, rotation=20, ha="right", fontsize=8)
        ax1.set_title("Training Output Mean & Std by Integrated Pipeline", fontsize=10, fontweight="bold")
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.3)

        ax2.bar(x, runtimes, color="#1b9e77")
        ax2.set_xticks(x)
        ax2.set_xticklabels(pids, rotation=20, ha="right", fontsize=8)
        ax2.set_ylabel("Seconds")
        ax2.set_title("Execution Runtime (16,970 Auth Images)", fontsize=10, fontweight="bold")
        ax2.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        p2 = out_dir / "02_integrated_statistics_and_runtime.png"
        fig.savefig(p2, dpi=dpi)
        plt.close(fig)
        generated.append(str(p2))

    return generated
