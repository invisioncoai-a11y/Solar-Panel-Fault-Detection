"""Calibration metrics (ECE, Brier score) and error taxonomy audit (FN, FA, inter-fault confusion)."""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
    n_bins: int = 10,
) -> Tuple[float, float]:
    """Compute 10-bin Expected Calibration Error (ECE) and multiclass/binary Brier score."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    probs = np.asarray(y_prob, dtype=np.float64)
    if probs.ndim == 1:
        probs = np.stack([1.0 - probs, probs], axis=1)

    row_sums = np.sum(probs, axis=1, keepdims=True)
    probs = np.where(row_sums > 0.0, probs / np.maximum(row_sums, 1.0e-12), 1.0 / float(num_classes))

    one_hot = np.zeros((len(yt), num_classes), dtype=np.float64)
    one_hot[np.arange(len(yt)), yt] = 1.0
    if num_classes == 2:
        brier = float(np.mean((probs[:, 1] - yt.astype(np.float64)) ** 2))
    else:
        brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == yt).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(yt))
    if n > 0:
        for b in range(n_bins):
            lo, hi = bin_edges[b], bin_edges[b + 1]
            mask = (confidences >= lo) & (confidences <= hi if b == n_bins - 1 else confidences < hi)
            cnt = int(np.sum(mask))
            if cnt > 0:
                acc_bin = float(np.mean(accuracies[mask]))
                conf_bin = float(np.mean(confidences[mask]))
                ece += (float(cnt) / n) * abs(acc_bin - conf_bin)
    return float(ece), float(brier)


def compute_error_taxonomy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normal_class_id: int = 11,
    task_type: str = "multiclass_12",
) -> Dict[str, float]:
    """Compute False Negative Rate (fault -> Normal), False Alarm Rate (Normal -> fault), and inter-fault rate."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    norm_id = 0 if task_type == "binary" else int(normal_class_id)
    is_norm = yt == norm_id
    is_fault = ~is_norm

    n_fault = int(np.sum(is_fault))
    n_norm = int(np.sum(is_norm))
    fn_count = int(np.sum(is_fault & (yp == norm_id)))
    fa_count = int(np.sum(is_norm & (yp != norm_id)))
    inter_fault = int(np.sum(is_fault & (yp != norm_id) & (yp != yt)))

    return {
        "total_samples": int(len(yt)),
        "fault_support": n_fault,
        "normal_support": n_norm,
        "false_negative_count": fn_count,
        "false_negative_rate": float(fn_count / n_fault) if n_fault > 0 else 0.0,
        "false_alarm_count": fa_count,
        "false_alarm_rate": float(fa_count / n_norm) if n_norm > 0 else 0.0,
        "inter_fault_confusion_count": inter_fault,
        "inter_fault_confusion_rate": float(inter_fault / n_fault) if n_fault > 0 else 0.0,
    }
