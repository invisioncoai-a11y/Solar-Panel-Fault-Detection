"""Bootstrap 95% confidence intervals, McNemar paired tests, and Holm-Bonferroni correction."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from Contracts.evaluation_contracts import StatTestResult


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float, float]]:
    """Compute point estimate and 95% percentile bootstrap CI (point, low, high)."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    labels = list(range(num_classes))
    rng = np.random.default_rng(seed)
    n = len(yt)

    pt_mf1 = float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))
    pt_ba = float(balanced_accuracy_score(yt, yp))
    pt_acc = float(accuracy_score(yt, yp))

    mf1_boots = np.empty(n_bootstrap, dtype=np.float64)
    ba_boots = np.empty(n_bootstrap, dtype=np.float64)
    acc_boots = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb, pb = yt[idx], yp[idx]
        mf1_boots[b] = f1_score(yb, pb, labels=labels, average="macro", zero_division=0)
        ba_boots[b] = balanced_accuracy_score(yb, pb)
        acc_boots[b] = accuracy_score(yb, pb)

    return {
        "macro_f1": (pt_mf1, float(np.percentile(mf1_boots, 2.5)), float(np.percentile(mf1_boots, 97.5))),
        "balanced_accuracy": (pt_ba, float(np.percentile(ba_boots, 2.5)), float(np.percentile(ba_boots, 97.5))),
        "overall_accuracy": (pt_acc, float(np.percentile(acc_boots, 2.5)), float(np.percentile(acc_boots, 97.5))),
    }


def mcnemar_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    model_a: str,
    model_b: str,
    comparison_id: str = "",
) -> StatTestResult:
    """Paired McNemar test on correctness indicators (exact binomial if b+c < 25, else Edwards chi2)."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    ca = np.asarray(pred_a, dtype=np.int64).ravel() == yt
    cb = np.asarray(pred_b, dtype=np.int64).ravel() == yt
    b = int(np.sum(ca & (~cb)))  # A right, B wrong
    c = int(np.sum((~ca) & cb))  # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        stat = 0.0
        p_val = 1.0
    elif n_disc < 25:
        stat = float(abs(b - c))
        p_val = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    else:
        stat = float(((abs(b - c) - 1.0) ** 2) / float(n_disc))
        p_val = float(chi2.sf(stat, df=1))

    cid = comparison_id or f"{model_a}__vs__{model_b}"
    return StatTestResult(
        comparison_id=cid,
        model_a=model_a,
        model_b=model_b,
        metric_or_test="McNemar",
        statistic=stat,
        raw_p_value=p_val,
        adjusted_p_value=p_val,
        significant_alpha_05=p_val < 0.05,
    )


def apply_holm_bonferroni(results: Sequence[StatTestResult], alpha: float = 0.05) -> List[StatTestResult]:
    """Adjust p-values across multiple paired comparisons using Holm-Bonferroni step-down."""
    m = len(results)
    if m == 0:
        return []
    indexed = sorted(enumerate(results), key=lambda kv: kv[1].raw_p_value)
    adjusted = [0.0] * m
    prev_adj = 0.0
    for rank, (orig_idx, res) in enumerate(indexed):
        adj = min(1.0, max(prev_adj, float(res.raw_p_value) * float(m - rank)))
        adjusted[orig_idx] = adj
        prev_adj = adj

    return [
        StatTestResult(
            comparison_id=r.comparison_id,
            model_a=r.model_a,
            model_b=r.model_b,
            metric_or_test=r.metric_or_test,
            statistic=r.statistic,
            raw_p_value=r.raw_p_value,
            adjusted_p_value=adjusted[i],
            ci_95_low=r.ci_95_low,
            ci_95_high=r.ci_95_high,
            significant_alpha_05=adjusted[i] < alpha,
        )
        for i, r in enumerate(results)
    ]
