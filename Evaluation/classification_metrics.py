"""Standardized Task A (Binary) and Task B (12-Class) classification metrics calculator."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
    top_k_accuracy_score,
)
from sklearn.preprocessing import label_binarize

from Contracts.evaluation_contracts import EvaluationMetrics, PredictionRecord
from Evaluation.calibration_and_errors import compute_calibration_metrics

BINARY_CLASS_NAMES: List[str] = ["Normal", "Anomaly"]
MULTICLASS_12_NAMES: List[str] = [
    "Cell",
    "Cell-Multi",
    "Cracking",
    "Hot-Spot",
    "Hot-Spot-Multi",
    "Shadowing",
    "Diode",
    "Diode-Multi",
    "Vegetation",
    "Soiling",
    "Offline-Module",
    "No-Anomaly",
]


def compute_classification_metrics(record: PredictionRecord) -> EvaluationMetrics:
    """Compute standardized Task A or Task B EvaluationMetrics from a PredictionRecord."""
    yt = np.asarray(record.y_true, dtype=np.int64).ravel()
    yp = np.asarray(record.y_pred, dtype=np.int64).ravel()
    probs = np.asarray(record.y_prob, dtype=np.float64) if record.y_prob is not None else None

    if record.task_type == "binary":
        names = list(record.class_names) if record.class_names else list(BINARY_CLASS_NAMES)
        n_cls = 2
    else:
        names = list(record.class_names) if record.class_names else list(MULTICLASS_12_NAMES)
        n_cls = len(names)
    labels = list(range(n_cls))

    macro_f1 = float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    overall_acc = float(accuracy_score(yt, yp))
    mcc = float(matthews_corrcoef(yt, yp)) if len(np.unique(yt)) > 1 and len(np.unique(yp)) > 1 else 0.0
    cm = confusion_matrix(yt, yp, labels=labels).tolist()

    prec, rec, f1s, sup = precision_recall_fscore_support(
        yt, yp, labels=labels, average=None, zero_division=0
    )
    per_class: Dict[str, Dict[str, float]] = {}
    for idx, cname in enumerate(names):
        per_class[cname] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1s[idx]),
            "support": int(sup[idx]),
        }

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    top2: Optional[float] = None
    ece: Optional[float] = None
    brier: Optional[float] = None

    if probs is not None and len(probs) == len(yt):
        if probs.ndim == 1:
            probs = np.stack([1.0 - probs, probs], axis=1)
        row_sums = np.sum(probs, axis=1, keepdims=True)
        probs = np.where(row_sums > 0.0, probs / np.maximum(row_sums, 1.0e-12), 1.0 / float(n_cls))
        ece, brier = compute_calibration_metrics(yt, probs, num_classes=n_cls)

        if n_cls == 2:
            if len(np.unique(yt)) == 2:
                roc_auc = float(roc_auc_score(yt, probs[:, 1]))
                pr_auc = float(average_precision_score(yt, probs[:, 1]))
        else:
            present = np.unique(yt)
            if len(present) >= 2:
                try:
                    top2 = float(top_k_accuracy_score(yt, probs, k=2, labels=labels))
                except Exception:
                    top2 = None
                try:
                    y_bin = label_binarize(yt, classes=labels)
                    valid_cols = [c for c in range(n_cls) if np.sum(y_bin[:, c]) > 0]
                    if len(valid_cols) >= 2:
                        roc_auc = float(
                            np.mean([roc_auc_score(y_bin[:, c], probs[:, c]) for c in valid_cols])
                        )
                        pr_auc = float(
                            np.mean([average_precision_score(y_bin[:, c], probs[:, c]) for c in valid_cols])
                        )
                except Exception:
                    pass

    return EvaluationMetrics(
        task_type=record.task_type,
        split_role=record.split_role,
        macro_f1=macro_f1,
        balanced_accuracy=bal_acc,
        overall_accuracy=overall_acc,
        weighted_f1=weighted_f1,
        mcc=mcc,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        top2_accuracy=top2,
        ece=ece,
        brier_score=brier,
        per_class_metrics=per_class,
        confusion_matrix=cm,
    )
