"""Training-only 5-fold group-aware StratifiedGroupKFold cross-validation builder."""

from dataclasses import dataclass
from typing import Any, Dict, List, Set

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from Contracts.dataset_contracts import (
    CrossValidationIntegrityReport,
    DatasetSplittingConfig,
)
from DAL.Data_Splitting.split_fingerprint import compute_cv_fingerprint
from DAL.Dataset_Loading.label_encoder import ID_TO_CLASS_NAME


@dataclass(frozen=True)
class CrossValidationResult:
    """Strictly training-partition 5-fold group-aware cross-validation bundle."""

    fold_assignments_rows: List[Dict[str, Any]]
    fold_distribution_rows: List[Dict[str, Any]]
    fold_train_rows: Dict[int, List[Dict[str, str]]]
    fold_val_rows: Dict[int, List[Dict[str, str]]]
    integrity_report: CrossValidationIntegrityReport
    cv_fingerprint: str


def build_training_only_cv_folds(
    train_rows: List[Dict[str, str]],
    outer_validation_sample_ids: Set[str],
    outer_test_sample_ids: Set[str],
    split_config: DatasetSplittingConfig,
) -> CrossValidationResult:
    """Construct group-aware CV folds strictly inside `train_rows` without outer val/test access."""
    n_splits = split_config.cv_n_splits
    ordered_train = sorted(
        train_rows,
        key=lambda r: (int(r["original_image_id"]), r["original_sample_id"]),
    )

    train_sids = [r["original_sample_id"].strip() for r in ordered_train]
    train_set = set(train_sids)
    y = np.asarray([int(r["multiclass_label_id"]) for r in ordered_train], dtype=np.int64)
    groups = np.asarray([r["similarity_group_id"].strip() for r in ordered_train], dtype=object)
    x_dummy = np.zeros(len(ordered_train), dtype=np.int8)

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=split_config.cv_shuffle,
        random_state=split_config.cv_random_seed,
    )

    sample_to_val_fold: Dict[str, int] = {}
    fold_train_rows: Dict[int, List[Dict[str, str]]] = {}
    fold_val_rows: Dict[int, List[Dict[str, str]]] = {}

    for fold_zero_idx, (tr_idx, va_idx) in enumerate(sgkf.split(x_dummy, y, groups)):
        fold_id = fold_zero_idx + 1
        tr_list = [ordered_train[int(i)] for i in tr_idx]
        va_list = [ordered_train[int(i)] for i in va_idx]
        fold_train_rows[fold_id] = tr_list
        fold_val_rows[fold_id] = va_list
        for row in va_list:
            sid = row["original_sample_id"].strip()
            sample_to_val_fold[sid] = fold_id

    fold_assignments_rows: List[Dict[str, Any]] = []
    for row in ordered_train:
        sid = row["original_sample_id"].strip()
        fold_assignments_rows.append({
            "original_sample_id": sid,
            "original_image_id": row["original_image_id"].strip(),
            "original_filepath": row["original_filepath"].strip(),
            "original_class_name": row["original_class_name"].strip(),
            "multiclass_label_id": int(row["multiclass_label_id"]),
            "binary_label_id": int(row["binary_label_id"]),
            "similarity_group_id": row["similarity_group_id"].strip(),
            "outer_partition": "train",
            "cv_fold_id": sample_to_val_fold.get(sid, -1),
        })

    # Verify all CV invariants strictly
    violations: List[str] = []
    zero_outer_val = len(train_set & outer_validation_sample_ids) == 0
    zero_outer_test = len(train_set & outer_test_sample_ids) == 0
    if not zero_outer_val:
        violations.append("Outer validation samples found inside training CV pool.")
    if not zero_outer_test:
        violations.append("Outer test samples found inside training CV pool.")

    every_in_one = (
        len(sample_to_val_fold) == len(ordered_train)
        and set(sample_to_val_fold.keys()) == train_set
        and all(1 <= f <= n_splits for f in sample_to_val_fold.values())
    )
    if not every_in_one:
        violations.append("Not every training sample mapped to exactly one valid CV validation fold.")

    fold_by_group: Dict[str, Set[int]] = {}
    for sid, fid in sample_to_val_fold.items():
        pass
    for r in fold_assignments_rows:
        fold_by_group.setdefault(r["similarity_group_id"], set()).add(int(r["cv_fold_id"]))
    zero_cv_group_overlap = all(len(fset) == 1 for fset in fold_by_group.values())
    if not zero_cv_group_overlap:
        violations.append("Similarity group crossed CV fold boundaries.")

    fold_counts: Dict[int, Dict[str, int]] = {}
    fold_class_dists: Dict[int, Dict[str, int]] = {}
    fold_dist_rows: List[Dict[str, Any]] = []
    all_classes_in_every_fold = True
    expected_classes = {ID_TO_CLASS_NAME[cid] for cid in ID_TO_CLASS_NAME}

    for fold_id in range(1, n_splits + 1):
        val_r = fold_val_rows[fold_id]
        tr_r = fold_train_rows[fold_id]
        tr_sids = {x["original_sample_id"].strip() for x in tr_r}
        va_sids = {x["original_sample_id"].strip() for x in val_r}
        if tr_sids & va_sids:
            violations.append(f"CV fold {fold_id} has overlap between fold train and fold val.")
        if (tr_sids & outer_test_sample_ids) or (va_sids & outer_test_sample_ids):
            violations.append(f"CV fold {fold_id} touched outer test samples.")
        if (tr_sids & outer_validation_sample_ids) or (va_sids & outer_validation_sample_ids):
            violations.append(f"CV fold {fold_id} touched outer validation samples.")

        fold_counts[fold_id] = {"fold_train": len(tr_r), "fold_val": len(val_r)}
        c_dist = {ID_TO_CLASS_NAME[cid]: 0 for cid in sorted(ID_TO_CLASS_NAME.keys())}
        for x in val_r:
            c_dist[x["original_class_name"].strip()] += 1
        fold_class_dists[fold_id] = c_dist

        if not all(c_dist[cn] > 0 for cn in expected_classes):
            all_classes_in_every_fold = False
            if len(ordered_train) >= n_splits * len(expected_classes):
                violations.append(f"CV fold {fold_id} missing at least one of 12 classes.")

        for cid in sorted(ID_TO_CLASS_NAME.keys()):
            cn = ID_TO_CLASS_NAME[cid]
            fold_dist_rows.append({
                "cv_fold_id": fold_id,
                "fold_train_total": len(tr_r),
                "fold_val_total": len(val_r),
                "class_id": cid,
                "original_class_name": cn,
                "fold_val_class_count": c_dist[cn],
            })

    cv_fp = compute_cv_fingerprint(
        split_version=split_config.split_version,
        cv_n_splits=n_splits,
        cv_random_seed=split_config.cv_random_seed,
        fold_assignments_rows=fold_assignments_rows,
    )

    report = CrossValidationIntegrityReport(
        cv_n_splits=n_splits,
        cv_random_seed=split_config.cv_random_seed,
        total_train_samples=len(ordered_train),
        total_cv_assignments=len(fold_assignments_rows),
        zero_outer_val_in_cv=zero_outer_val,
        zero_outer_test_in_cv=zero_outer_test,
        zero_group_overlap_across_folds=zero_cv_group_overlap,
        every_train_sample_in_one_val_fold=every_in_one,
        all_classes_in_every_fold=all_classes_in_every_fold,
        mixed_groups_atomic=zero_cv_group_overlap,
        cv_fingerprint=cv_fp,
        fold_counts=fold_counts,
        fold_class_distributions=fold_class_dists,
        passed=(len(violations) == 0),
        violations=violations,
    )

    return CrossValidationResult(
        fold_assignments_rows=fold_assignments_rows,
        fold_distribution_rows=fold_dist_rows,
        fold_train_rows=fold_train_rows,
        fold_val_rows=fold_val_rows,
        integrity_report=report,
        cv_fingerprint=cv_fp,
    )
