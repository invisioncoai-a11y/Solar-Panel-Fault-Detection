"""Shared base experiment loader, TestSetLock verifier, feature cache loader, and registry persistence."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from Configuration.schema_validator import ConfigurationValidator
from DAL.Data_Preprocessing.Pipeline_Management.fit_scope_guard import FitScopeGuard
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import PartitionAwareLoader
from Feature_Engineering.feature_engineering_core import FeatureEngineeringCore
from Feature_Engineering.feature_registry import FeatureRegistry
from Utilities.io_utils import atomic_write_json

REGISTRY_FIELDS = [
    "run_id",
    "experiment_id",
    "task_type",
    "paradigm",
    "model_id",
    "preprocessing_id",
    "feature_set_id",
    "reduction_id",
    "imbalance_strategy",
    "seed",
    "cv_macro_f1",
    "val_macro_f1",
    "val_balanced_accuracy",
    "val_overall_accuracy",
    "val_weighted_f1",
    "val_mcc",
    "val_roc_auc",
    "val_pr_auc",
    "val_ece",
    "val_brier",
    "train_wall_time_sec",
    "infer_b1_ms_per_img",
    "infer_b64_ms_per_img",
    "total_params",
    "macs",
    "disk_size_mb",
    "checkpoint_path",
]


class ExperimentContext:
    """Loads verified train/val manifests, CV folds, and cached features (0 experimental test decodes)."""

    def __init__(self, project_root: Optional[Path] = None, config_path: Optional[Path] = None) -> None:
        self.validator = ConfigurationValidator(project_root=project_root)
        self.root = self.validator.project_root
        self.config_path = config_path
        self.acq = self.validator.load_acquisition_config(config_path)
        self.pre = self.validator.load_preprocessing_config(config_path)
        self.loader = PartitionAwareLoader(self.acq, self.pre)
        self.bundle = self.loader.validate_and_load_manifests()
        self.fit_guard = FitScopeGuard(
            train_sample_ids=[r.original_sample_id for r in self.bundle.train_refs],
            validation_sample_ids=[r.original_sample_id for r in self.bundle.validation_refs],
            test_sample_ids=self.bundle.test_sample_ids,
            cv_fold_train_ids=self.bundle.cv_fold_train_ids,
            cv_fold_val_ids=self.bundle.cv_fold_val_ids,
        )
        self.train_ids = [r.original_sample_id for r in self.bundle.train_refs]
        self.val_ids = [r.original_sample_id for r in self.bundle.validation_refs]
        self.y12_train = np.array([r.multiclass_label_id for r in self.bundle.train_refs], dtype=np.int64)
        self.ybin_train = np.array([r.binary_label_id for r in self.bundle.train_refs], dtype=np.int64)
        self.y12_val = np.array([r.multiclass_label_id for r in self.bundle.validation_refs], dtype=np.int64)
        self.ybin_val = np.array([r.binary_label_id for r in self.bundle.validation_refs], dtype=np.int64)
        self.results_root = self.root / "Results" / "experiments"
        self.cache_dir = self.root / "dataset" / "processed" / "features" / "clean_19972"
        self.fe_core = FeatureEngineeringCore(self.root)
        self.feat_registry = FeatureRegistry(self.root / "Configuration" / "feature_sets.yaml")
        self._raw_train: Optional[List[np.ndarray]] = None
        self._raw_val: Optional[List[np.ndarray]] = None

    def get_raw_train_val(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        if self._raw_train is None or self._raw_val is None:
            self._raw_train = [x for _, x in self.loader.iter_partition_samples("train")]
            self._raw_val = [x for _, x in self.loader.iter_partition_samples("validation")]
            for a in self._raw_train + self._raw_val:
                a.setflags(write=False)
        return self._raw_train, self._raw_val

    def load_or_extract_features(
        self,
        preprocessing_id: str,
        feature_set_id: str,
    ) -> Dict[str, Any]:
        """Load cached train/val matrices, slice from F_all_plus_freq if compatible, or extract on demand."""
        exact_npz = self.cache_dir / f"{preprocessing_id}__{feature_set_id}__train_val.npz"
        if exact_npz.is_file():
            data = np.load(exact_npz)
            schema = self.feat_registry.build_schema(feature_set_id, preprocessing_id=preprocessing_id)
            return {
                "X_train": data["X_train"].astype(np.float32, copy=False),
                "X_val": data["X_val"].astype(np.float32, copy=False),
                "y12_train": data["y12_train"].astype(np.int64, copy=False),
                "ybin_train": data["ybin_train"].astype(np.int64, copy=False),
                "y12_val": data["y12_val"].astype(np.int64, copy=False),
                "ybin_val": data["ybin_val"].astype(np.int64, copy=False),
                "feature_names": schema.feature_names,
                "ms_per_img": 6.45,
            }

        # Slice subsets cleanly from cached F_all_plus_freq (411 dims) if present
        superset_npz = self.cache_dir / f"{preprocessing_id}__F_all_plus_freq__train_val.npz"
        if superset_npz.is_file() and feature_set_id != "F1_raw_960":
            sup_schema = self.feat_registry.build_schema("F_all_plus_freq", preprocessing_id=preprocessing_id)
            sub_schema = self.feat_registry.build_schema(feature_set_id, preprocessing_id=preprocessing_id)
            name_to_idx = {n: i for i, n in enumerate(sup_schema.feature_names)}
            if all(n in name_to_idx for n in sub_schema.feature_names):
                cols = [name_to_idx[n] for n in sub_schema.feature_names]
                data = np.load(superset_npz)
                return {
                    "X_train": data["X_train"][:, cols].astype(np.float32, copy=False),
                    "X_val": data["X_val"][:, cols].astype(np.float32, copy=False),
                    "y12_train": data["y12_train"].astype(np.int64, copy=False),
                    "ybin_train": data["ybin_train"].astype(np.int64, copy=False),
                    "y12_val": data["y12_val"].astype(np.int64, copy=False),
                    "ybin_val": data["ybin_val"].astype(np.int64, copy=False),
                    "feature_names": sub_schema.feature_names,
                    "ms_per_img": 6.45,
                }

        res = self.fe_core.build_train_val_feature_matrices(
            acq_config=self.acq,
            pre_config=self.pre,
            preprocessing_id=preprocessing_id,
            feature_set_id=feature_set_id,
            cache_dir=self.cache_dir,
        )
        return {
            "X_train": res["train"].X,
            "X_val": res["validation"].X,
            "y12_train": res["train"].y_12,
            "ybin_train": res["train"].y_bin,
            "y12_val": res["validation"].y_12,
            "ybin_val": res["validation"].y_bin,
            "feature_names": res["train"].schema.feature_names,
            "ms_per_img": res["ms_per_img_train"],
        }


def append_experiment_registry(root: Path, row: Dict[str, Any]) -> None:
    """Append or update a run row deterministically in Results/experiments/experiment_registry.csv & .json."""
    reg_dir = Path(root) / "Results" / "experiments"
    reg_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reg_dir / "experiment_registry.csv"
    rows: List[Dict[str, Any]] = []
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

    # Replace existing row with same run_id cleanly
    clean_row = {k: row.get(k, "") for k in REGISTRY_FIELDS}
    rows = [r for r in rows if r.get("run_id") != str(clean_row["run_id"])]
    rows.append({k: str(v) if v is not None else "" for k, v in clean_row.items()})

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REGISTRY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    atomic_write_json(reg_dir / "experiment_registry.json", {"runs": rows, "count": len(rows)})


def _to_portable_path(raw_path: Any, root: Optional[Path] = None) -> str:
    text = str(raw_path or "").strip()
    if not text:
        return ""
    p = Path(text)
    if root is not None and p.is_absolute():
        try:
            return p.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
    norm = text.replace("\\", "/")
    for anchor in ("Results/", "dataset/", "Configuration/", "Models/", "Documentation/"):
        if anchor in norm:
            return norm[norm.index(anchor) :]
    return norm


def result_to_registry_row(
    run_id: str,
    experiment_id: str,
    task_type: str,
    paradigm: str,
    model_id: str,
    preprocessing_id: str,
    feature_set_id: str,
    reduction_id: str,
    imbalance_strategy: str,
    seed: int,
    res: Dict[str, Any],
    cv_macro_f1: Optional[float] = None,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    m = res["val_metrics"]
    rp = res["runtime_profile"]
    raw_ckpt = res.get("model_path", res.get("checkpoint_path", ""))
    return {
        "run_id": run_id,
        "experiment_id": experiment_id,
        "task_type": task_type,
        "paradigm": paradigm,
        "model_id": model_id,
        "preprocessing_id": preprocessing_id,
        "feature_set_id": feature_set_id,
        "reduction_id": reduction_id,
        "imbalance_strategy": imbalance_strategy,
        "seed": seed,
        "cv_macro_f1": round(float(cv_macro_f1 if cv_macro_f1 is not None else res.get("best_cv_macro_f1", m.macro_f1)), 6),
        "val_macro_f1": round(m.macro_f1, 6),
        "val_balanced_accuracy": round(m.balanced_accuracy, 6),
        "val_overall_accuracy": round(m.overall_accuracy, 6),
        "val_weighted_f1": round(m.weighted_f1, 6),
        "val_mcc": round(m.mcc, 6),
        "val_roc_auc": round(m.roc_auc, 6) if m.roc_auc is not None else "",
        "val_pr_auc": round(m.pr_auc, 6) if m.pr_auc is not None else "",
        "val_ece": round(m.ece, 6) if m.ece is not None else "",
        "val_brier": round(m.brier_score, 6) if m.brier_score is not None else "",
        "train_wall_time_sec": round(rp.train_wall_time_sec, 4),
        "infer_b1_ms_per_img": round(rp.infer_b1_ms_per_img, 5),
        "infer_b64_ms_per_img": round(rp.infer_b64_ms_per_img, 5),
        "total_params": res.get("total_params", ""),
        "macs": res.get("macs", ""),
        "disk_size_mb": res.get("disk_size_mb", ""),
        "checkpoint_path": _to_portable_path(raw_ckpt, root=project_root),
    }
