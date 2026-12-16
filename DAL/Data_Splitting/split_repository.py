"""Atomic artifact writer persisting all 19 split manifests, CV folds, and lock files."""

import csv
from dataclasses import asdict
import io
import json
from pathlib import Path
from typing import Any, Dict, List

from Contracts.dataset_contracts import (
    DatasetSplittingConfig,
    TestSetLock,
)
from DAL.Data_Splitting.cross_validation_splitter import CrossValidationResult
from DAL.Data_Splitting.split_distribution_analyzer import SplitDistributionSummary
from DAL.Data_Splitting.split_leakage_validator import LeakageAuditOutputs
from DAL.Data_Splitting.stratified_group_splitter import GroupSplitResult
from Utilities.io_utils import atomic_write_json, atomic_write_text


def _csv_str(headers: List[str], rows: List[List[Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue()


def _check_existing_compatibility(
    out_dir: Path,
    split_config: DatasetSplittingConfig,
    split_fingerprint: str,
    cv_fingerprint: str,
) -> None:
    if split_config.allow_incompatible_overwrite:
        return
    meta_p = out_dir / "split_metadata.json"
    if not meta_p.is_file():
        return
    try:
        prev = json.loads(meta_p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Existing split metadata '{meta_p}' is unreadable: {exc}") from exc

    mismatches: List[str] = []
    for key, old_v, new_v in (
        ("split_version", prev.get("split_version"), split_config.split_version),
        ("split_fingerprint", prev.get("split_fingerprint"), split_fingerprint),
        ("cv_fingerprint", prev.get("cv_fingerprint"), cv_fingerprint),
    ):
        if old_v is not None and str(old_v) != str(new_v):
            mismatches.append(f"{key}: existing='{old_v}' vs current='{new_v}'")
    if mismatches:
        raise RuntimeError(
            f"Incompatible existing split version at '{out_dir}' ({'; '.join(mismatches)}). "
            "Refusing silent overwrite."
        )


def persist_split_artifacts(
    split_config: DatasetSplittingConfig,
    dataset_version_fingerprint: str,
    source_grouping_fingerprint: str,
    group_split: GroupSplitResult,
    combined_rows: List[Dict[str, str]],
    by_partition: Dict[str, List[Dict[str, str]]],
    dist_summary: SplitDistributionSummary,
    audit: LeakageAuditOutputs,
    cv_res: CrossValidationResult,
    test_lock: TestSetLock,
    split_fingerprint: str,
    split_report_md: str,
    visualizations: List[str],
) -> List[str]:
    """Persist all 19 top-level split artifacts + 5-fold CV directory cleanly."""
    out = Path(split_config.output_split_dir).resolve()
    cv_dir = out / "cross_validation"
    viz_dir = out / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    cv_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    _check_existing_compatibility(out, split_config, split_fingerprint, cv_res.cv_fingerprint)

    written: List[str] = []

    def _w_csv(dest: Path, headers: List[str], rows: List[List[Any]]) -> None:
        atomic_write_text(dest, _csv_str(headers, rows))
        written.append(str(dest))

    def _w_json(dest: Path, payload: Any) -> None:
        atomic_write_json(dest, payload)
        written.append(str(dest))

    def _w_text(dest: Path, content: str) -> None:
        atomic_write_text(dest, content)
        written.append(str(dest))

    manifest_headers = list(combined_rows[0].keys())
    # 1. split_manifest.csv
    _w_csv(out / "split_manifest.csv", manifest_headers, [[r[h] for h in manifest_headers] for r in combined_rows])
    # 2. train_manifest.csv
    _w_csv(out / "train_manifest.csv", manifest_headers, [[r[h] for h in manifest_headers] for r in by_partition["train"]])
    # 3. validation_manifest.csv
    _w_csv(out / "validation_manifest.csv", manifest_headers, [[r[h] for h in manifest_headers] for r in by_partition["validation"]])
    # 4. test_manifest.csv
    _w_csv(out / "test_manifest.csv", manifest_headers, [[r[h] for h in manifest_headers] for r in by_partition["test"]])

    # 5. split_metadata.json
    _w_json(
        out / "split_metadata.json",
        {
            "split_version": split_config.split_version,
            "source_dataset_version": split_config.source_dataset_version,
            "dataset_version_fingerprint": dataset_version_fingerprint,
            "approved_grouping_policy_name": split_config.approved_grouping_policy_name,
            "source_grouping_fingerprint": source_grouping_fingerprint,
            "split_algorithm": group_split.algorithm_name,
            "random_seed": split_config.random_seed,
            "requested_ratios": {
                "train": split_config.train_ratio,
                "validation": split_config.validation_ratio,
                "test": split_config.test_ratio,
            },
            "cv_method": f"StratifiedGroupKFold(n_splits={split_config.cv_n_splits}, shuffle={split_config.cv_shuffle}, random_state={split_config.cv_random_seed})",
            "split_fingerprint": split_fingerprint,
            "cv_fingerprint": cv_res.cv_fingerprint,
            "physical_image_copying": False,
        },
    )

    total_elig = sum(dist_summary.partition_counts.values())
    # 6. split_summary.json
    _w_json(
        out / "split_summary.json",
        {
            "split_version": split_config.split_version,
            "total_eligible": total_elig,
            "partition_counts": dist_summary.partition_counts,
            "actual_ratios": {
                p: round(dist_summary.partition_counts[p] / total_elig, 6) if total_elig else 0.0
                for p in ("train", "validation", "test")
            },
            "max_class_proportion_deviation": dist_summary.max_class_proportion_deviation,
            "binary_distribution_by_split": dist_summary.binary_distribution_by_split,
            "class_distribution_by_split": dist_summary.class_distribution_by_split,
            "leakage_validation_passed": audit.validation.passed,
            "cv_validation_passed": cv_res.integrity_report.passed,
            "test_set_locked": test_lock.locked,
            "split_fingerprint": split_fingerprint,
            "cv_fingerprint": cv_res.cv_fingerprint,
        },
    )

    # 7. split_class_distribution.csv
    c_hdrs = list(dist_summary.class_distribution_rows[0].keys())
    _w_csv(out / "split_class_distribution.csv", c_hdrs, [[r[h] for h in c_hdrs] for r in dist_summary.class_distribution_rows])
    # 8. split_binary_distribution.csv
    b_hdrs = list(dist_summary.binary_distribution_rows[0].keys())
    _w_csv(out / "split_binary_distribution.csv", b_hdrs, [[r[h] for h in b_hdrs] for r in dist_summary.binary_distribution_rows])
    # 9. split_group_distribution.csv
    g_hdrs = list(dist_summary.group_distribution_rows[0].keys())
    _w_csv(out / "split_group_distribution.csv", g_hdrs, [[r[h] for h in g_hdrs] for r in dist_summary.group_distribution_rows])

    # 10. group_partition_assignments.csv
    _w_csv(
        out / "group_partition_assignments.csv",
        ["similarity_group_id", "partition", "member_count", "is_mixed_class", "is_mixed_binary", "class_counts_json", "image_ids"],
        [
            [
                ga.similarity_group_id, ga.partition, ga.member_count,
                ga.is_mixed_class, ga.is_mixed_binary,
                json.dumps(ga.class_counts, sort_keys=True),
                ";".join(ga.image_ids),
            ]
            for ga in group_split.group_assignments
        ],
    )

    # 11. split_integrity_validation.json
    _w_json(out / "split_integrity_validation.json", asdict(audit.validation))
    # 12. exact_duplicate_overlap_report.json
    _w_json(out / "exact_duplicate_overlap_report.json", audit.exact_overlap_report)
    # 13. similarity_group_overlap_report.json
    _w_json(out / "similarity_group_overlap_report.json", audit.group_overlap_report)
    # 14. residual_similarity_diagnostics.csv
    res_hdrs = list(audit.residual_diagnostics_rows[0].keys())
    _w_csv(out / "residual_similarity_diagnostics.csv", res_hdrs, [[r[h] for h in res_hdrs] for r in audit.residual_diagnostics_rows])
    # 15. excluded_sample_validation.json
    _w_json(out / "excluded_sample_validation.json", audit.excluded_validation_report)
    # 16. test_set_lock.json
    _w_json(out / "test_set_lock.json", asdict(test_lock))
    # 17. split_config_snapshot.json
    _w_json(
        out / "split_config_snapshot.json",
        {
            "split_version": split_config.split_version,
            "source_dataset_version": split_config.source_dataset_version,
            "dataset_version_fingerprint": dataset_version_fingerprint,
            "source_grouping_fingerprint": source_grouping_fingerprint,
            "config_fingerprint": split_config.config_fingerprint,
            "split_fingerprint": split_fingerprint,
            "cv_fingerprint": cv_res.cv_fingerprint,
            "visualizations_generated": [Path(v).name for v in visualizations],
        },
    )
    # 18. split_fingerprint.sha256
    _w_text(out / "split_fingerprint.sha256", f"{split_fingerprint}  split_manifest.csv\n")
    # 19. Dataset_Splitting_Report.md
    _w_text(out / "Dataset_Splitting_Report.md", split_report_md)

    # Cross-validation folder artifacts (strictly training-only)
    cv_asgn_hdrs = list(cv_res.fold_assignments_rows[0].keys())
    _w_csv(cv_dir / "cv_fold_assignments.csv", cv_asgn_hdrs, [[r[h] for h in cv_asgn_hdrs] for r in cv_res.fold_assignments_rows])
    cv_dist_hdrs = list(cv_res.fold_distribution_rows[0].keys())
    _w_csv(cv_dir / "cv_fold_distributions.csv", cv_dist_hdrs, [[r[h] for h in cv_dist_hdrs] for r in cv_res.fold_distribution_rows])
    _w_json(cv_dir / "cv_integrity_validation.json", asdict(cv_res.integrity_report))
    _w_text(cv_dir / "cv_fingerprint.sha256", f"{cv_res.cv_fingerprint}  cv_fold_assignments.csv\n")

    for fold_id in range(1, split_config.cv_n_splits + 1):
        fdir = cv_dir / f"fold_{fold_id:02d}"
        fdir.mkdir(parents=True, exist_ok=True)
        _w_csv(fdir / "fold_train_manifest.csv", manifest_headers, [[r[h] for h in manifest_headers] for r in cv_res.fold_train_rows[fold_id]])
        _w_csv(fdir / "fold_val_manifest.csv", manifest_headers, [[r[h] for h in manifest_headers] for r in cv_res.fold_val_rows[fold_id]])

    return written
