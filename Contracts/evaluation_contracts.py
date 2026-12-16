"""Prediction, metric, statistical test, and RunResult contracts (Contracts 15-18)."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple


@dataclass(frozen=True)
class PredictionRecord:
    run_id: str
    split_role: Literal["val", "test", "cv_oof"]
    task_type: Literal["binary", "multiclass_12"]
    image_ids: List[str]
    y_true: Any
    y_pred: Any
    y_prob: Any
    class_names: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class EvaluationMetrics:
    task_type: str
    split_role: str
    macro_f1: float
    balanced_accuracy: float
    overall_accuracy: float
    weighted_f1: float
    mcc: float
    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    top2_accuracy: Optional[float] = None
    ece: Optional[float] = None
    brier_score: Optional[float] = None
    per_class_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    confusion_matrix: List[List[int]] = field(default_factory=list)


@dataclass(frozen=True)
class StatTestResult:
    comparison_id: str
    model_a: str
    model_b: str
    metric_or_test: str
    statistic: float
    raw_p_value: float
    adjusted_p_value: float
    ci_95_low: Optional[float] = None
    ci_95_high: Optional[float] = None
    significant_alpha_05: bool = False


@dataclass(frozen=True)
class RunResult:
    run_id: str
    experiment_id: str
    seed: int
    split_fingerprint: str
    config_hash: str
    model_spec: Any
    preproc_spec: Any
    feature_schema: Optional[Any]
    val_metrics: EvaluationMetrics
    test_metrics: Optional[EvaluationMetrics]
    runtime_profile: Any
    checkpoint_meta: Any
    bootstrap_ci_95: Optional[Dict[str, Tuple[float, float, float]]] = None
