"""EvaluationCore — Standardized metrics, error taxonomy, bootstrap CIs, and McNemar orchestration."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from Contracts.evaluation_contracts import EvaluationMetrics, PredictionRecord, StatTestResult
from Evaluation.calibration_and_errors import compute_error_taxonomy
from Evaluation.classification_metrics import (
    BINARY_CLASS_NAMES,
    MULTICLASS_12_NAMES,
    compute_classification_metrics,
)
from Evaluation.statistical_tests import (
    apply_holm_bonferroni,
    bootstrap_metric_ci,
    mcnemar_test,
)
from Utilities.io_utils import atomic_write_json
from Utilities.phase_guard import assert_phase_approved


class EvaluationCore:
    """Authoritative orchestrator for Task A/B metrics, calibration, error audit, and statistical tests."""

    TARGET_PHASE = "6"

    def evaluate_predictions(self, record: PredictionRecord) -> Dict[str, Any]:
        assert_phase_approved(self.TARGET_PHASE)
        metrics = compute_classification_metrics(record)
        taxonomy = compute_error_taxonomy(
            y_true=np.asarray(record.y_true),
            y_pred=np.asarray(record.y_pred),
            normal_class_id=0 if record.task_type == "binary" else 11,
            task_type=record.task_type,
        )
        return {"metrics": metrics, "error_taxonomy": taxonomy}

    def bootstrap_ci(
        self,
        record: PredictionRecord,
        n_bootstrap: int = 1000,
        seed: int = 42,
    ) -> Dict[str, tuple[float, float, float]]:
        assert_phase_approved(self.TARGET_PHASE)
        n_cls = 2 if record.task_type == "binary" else len(MULTICLASS_12_NAMES)
        return bootstrap_metric_ci(
            y_true=np.asarray(record.y_true),
            y_pred=np.asarray(record.y_pred),
            num_classes=n_cls,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )

    def compare_models(
        self,
        records: Dict[str, PredictionRecord],
        reference_model: Optional[str] = None,
    ) -> List[StatTestResult]:
        assert_phase_approved(self.TARGET_PHASE)
        keys = list(records.keys())
        raw_tests: List[StatTestResult] = []
        if reference_model is not None and reference_model in records:
            ref = records[reference_model]
            for other in keys:
                if other == reference_model:
                    continue
                raw_tests.append(
                    mcnemar_test(
                        y_true=np.asarray(ref.y_true),
                        pred_a=np.asarray(ref.y_pred),
                        pred_b=np.asarray(records[other].y_pred),
                        model_a=reference_model,
                        model_b=other,
                    )
                )
        else:
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    ka, kb = keys[i], keys[j]
                    raw_tests.append(
                        mcnemar_test(
                            y_true=np.asarray(records[ka].y_true),
                            pred_a=np.asarray(records[ka].y_pred),
                            pred_b=np.asarray(records[kb].y_pred),
                            model_a=ka,
                            model_b=kb,
                        )
                    )
        return apply_holm_bonferroni(raw_tests)

    @staticmethod
    def save_metrics_bundle(out_dir: Path, run_id: str, eval_bundle: Dict[str, Any]) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            out_dir / f"{run_id}_metrics.json",
            {
                "run_id": run_id,
                "metrics": asdict(eval_bundle["metrics"]),
                "error_taxonomy": eval_bundle["error_taxonomy"],
            },
        )
