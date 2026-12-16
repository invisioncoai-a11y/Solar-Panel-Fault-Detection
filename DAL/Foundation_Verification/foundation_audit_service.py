"""End-to-end Phase 4.9 DAL foundation audit, cross-stage verification, and artifact persistence."""

import csv
import hashlib
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional, Tuple

from Contracts.dataset_contracts import (
    DALFoundationConfig,
    DatasetAcquisitionConfig,
    DatasetAcquisitionResult,
    DatasetSplittingConfig,
    DatasetSplittingResult,
    DatasetVersioningConfig,
    DatasetVersionResult,
    FoundationVerificationResult,
)
from DAL.Data_Splitting.test_set_guard import assert_test_set_protected
from DAL.Foundation_Verification.environment_inspector import collect_environment_manifest
from Utilities.hashing import compute_canonical_json_sha256
from Utilities.io_utils import atomic_write_json, atomic_write_text
from Utilities.phase_guard import PhaseLockError


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in '{path}'.")
    return data


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_sha256_token(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    return text.split()[0] if text else ""


def _canonical_hash(payload: Dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _scan_image_files_under(directory: Path, exclude_subdir: str = "visualizations") -> List[str]:
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    found: List[str] = []
    if not directory.exists():
        return found
    for item in sorted(directory.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(directory).as_posix()
        if rel == exclude_subdir or rel.startswith(f"{exclude_subdir}/"):
            continue
        if item.suffix.lower() in image_exts:
            found.append(rel)
    return found


class FoundationAuditService:
    """Verify full DAL foundation integrity (Phases 4.1 -> 4.8) cleanly and deterministically."""

    def execute(
        self,
        acq_config: DatasetAcquisitionConfig,
        ver_config: DatasetVersioningConfig,
        split_config: DatasetSplittingConfig,
        foundation_config: DALFoundationConfig,
        acq_result: DatasetAcquisitionResult,
        version_result: Optional[DatasetVersionResult] = None,
        split_result: Optional[DatasetSplittingResult] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> FoundationVerificationResult:
        t0 = time.perf_counter()
        tracemalloc.start()
        errors: List[str] = []
        warnings: List[str] = []
        cb = progress_callback or (lambda _msg: None)

        root = Path(foundation_config.project_root).resolve()
        out_dir = Path(foundation_config.output_verification_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        cb("Inspecting Phase 4.1-4.8 persisted artifacts...")
        orig_manifest_dir = Path(ver_config.source_manifest_dir).resolve()
        exact_audit_dir = Path(ver_config.source_exact_audit_dir).resolve()
        cleaning_dir = Path(ver_config.source_cleaning_decision_dir).resolve()
        near_dir = Path(ver_config.source_near_audit_dir).resolve()
        clean_dir = Path(ver_config.output_version_dir).resolve()
        registry_path = Path(ver_config.registry_path).resolve()
        split_dir = Path(split_config.output_split_dir).resolve()
        cv_dir = split_dir / "cross_validation"

        # 1. Source Integrity (4.1, 4.2, raw files, zero copied images in clean/splits)
        orig_rows = _read_csv_rows(orig_manifest_dir / "dataset_manifest.csv")
        orig_summary = _read_json(orig_manifest_dir / "dataset_summary.json")
        orig_integrity = _read_json(orig_manifest_dir / "integrity_verification.json")
        orig_manifest_fp = _read_sha256_token(orig_manifest_dir / "manifest_fingerprint.sha256")
        extracted_root = Path(acq_result.extracted_dataset_path).resolve() if acq_result.extracted_dataset_path else (root / acq_config.extracted_dataset_path).resolve()

        clean_rows = _read_csv_rows(clean_dir / "dataset_manifest.csv")
        missing_source_files: List[str] = []
        for r in orig_rows:
            fp = extracted_root / r["relative_image_path"]
            if not fp.is_file():
                missing_source_files.append(r["relative_image_path"])
        copied_in_clean = _scan_image_files_under(clean_dir)
        copied_in_splits = _scan_image_files_under(split_dir)

        source_checks = {
            "acquisition_verified": acq_result.dataset_availability_status == "AVAILABLE_AND_VERIFIED",
            "archive_sha256_match": acq_result.archive_sha256 == acq_config.expected_archive_sha256,
            "original_sample_count_match": len(orig_rows) == acq_config.expected_image_count,
            "original_manifest_fingerprint_match": orig_manifest_fp == ver_config.expected_manifest_fingerprint,
            "all_raw_images_present": len(missing_source_files) == 0,
            "zero_copied_images_in_clean": len(copied_in_clean) == 0,
            "zero_copied_images_in_splits": len(copied_in_splits) == 0,
        }
        source_integrity_passed = all(source_checks.values())
        dataset_integrity_report = {
            "dataset_name": acq_config.dataset_name,
            "source_dataset_version": ver_config.source_dataset_version,
            "target_dataset_version": ver_config.target_dataset_version,
            "archive_sha256": acq_result.archive_sha256,
            "original_sample_count": len(orig_rows),
            "original_summary_classes": len(orig_summary.get("class_counts", {})),
            "original_manifest_fingerprint": orig_manifest_fp,
            "integrity_verification_status": orig_integrity.get("status"),
            "missing_source_files_count": len(missing_source_files),
            "copied_images_in_clean_count": len(copied_in_clean),
            "copied_images_in_splits_count": len(copied_in_splits),
            "checks": source_checks,
            "passed": source_integrity_passed,
        }

        # 2. Cleaning & Versioning Integrity (4.4, 4.5, 4.7)
        exact_fp = _read_sha256_token(exact_audit_dir / "audit_fingerprint.sha256")
        policy_fp = _read_sha256_token(cleaning_dir / "policy_fingerprint.sha256")
        cleaning_val = _read_json(cleaning_dir / "cleaning_policy_validation.json")
        res_summary = _read_json(cleaning_dir / "duplicate_resolution_summary.json")

        ver_meta = _read_json(clean_dir / "dataset_version_metadata.json")
        ver_val = _read_json(clean_dir / "dataset_version_validation.json")
        ver_fp = _read_sha256_token(clean_dir / "dataset_version_fingerprint.sha256")
        excl_lineage_rows = _read_csv_rows(clean_dir / "exclusion_lineage.csv")
        registry = _read_json(registry_path)

        clean_file_hashes = {r["file_sha256"] for r in clean_rows}
        clean_pixel_hashes = {r["pixel_sha256"] for r in clean_rows}
        orig_by_id = {r["sample_id"]: r for r in orig_rows}
        unchanged_labels = all(
            (r["original_sample_id"] in orig_by_id)
            and (r["original_class_name"] == orig_by_id[r["original_sample_id"]]["original_class_name"])
            and (int(r["multiclass_label_id"]) == int(orig_by_id[r["original_sample_id"]]["multiclass_label_id"]))
            for r in clean_rows
        )
        reg_entry = registry.get("versions", {}).get(ver_config.target_dataset_version, {})
        cleaning_checks = {
            "exact_audit_fingerprint_match": exact_fp == ver_config.expected_exact_audit_fingerprint,
            "cleaning_policy_fingerprint_match": policy_fp == ver_config.expected_cleaning_policy_fingerprint,
            "cleaning_validation_passed": bool(cleaning_val.get("passed", False)),
            "clean_sample_count_match": len(clean_rows) == ver_config.expected_eligible_count,
            "excluded_sample_count_match": len(excl_lineage_rows) == ver_config.expected_excluded_count,
            "total_accounted_match": (len(clean_rows) + len(excl_lineage_rows)) == len(orig_rows),
            "zero_duplicate_file_hashes_in_clean": len(clean_file_hashes) == len(clean_rows),
            "zero_duplicate_pixel_hashes_in_clean": len(clean_pixel_hashes) == len(clean_rows),
            "original_labels_unchanged": unchanged_labels,
            "version_validation_passed": bool(ver_val.get("passed", False)),
            "version_fingerprint_consistent": (
                ver_fp == str(ver_meta.get("dataset_version_fingerprint", ""))
                and ver_fp == str(reg_entry.get("dataset_version_fingerprint", ""))
                and (version_result is None or ver_fp == version_result.dataset_version_fingerprint)
            ),
        }
        cleaning_integrity_passed = all(cleaning_checks.values())
        cleaning_integrity_report = {
            "exact_audit_fingerprint": exact_fp,
            "cleaning_policy_fingerprint": policy_fp,
            "dataset_version_fingerprint": ver_fp,
            "original_samples": len(orig_rows),
            "eligible_samples": len(clean_rows),
            "excluded_samples": len(excl_lineage_rows),
            "same_class_copies_excluded": int(res_summary.get("redundant_exact_copies_excluded", 0)),
            "quarantined_conflict_samples": int(res_summary.get("total_excluded", 0)) - int(res_summary.get("redundant_exact_copies_excluded", 0)),
            "checks": cleaning_checks,
            "passed": cleaning_integrity_passed,
        }

        # 3. Grouping Integrity (4.6 + 4.7)
        near_fp = _read_sha256_token(near_dir / "near_duplicate_audit_fingerprint.sha256")
        near_summary = _read_json(near_dir / "near_duplicate_summary.json")
        near_consistency = _read_json(near_dir / "group_consistency_validation.json")
        cand_group_fp = str(near_summary.get("candidate_grouping_fingerprint", ""))

        clean_groups_rows = _read_csv_rows(clean_dir / "similarity_groups.csv")
        clean_assign_rows = _read_csv_rows(clean_dir / "similarity_group_assignments.csv")
        clean_edges_rows = _read_csv_rows(clean_dir / "accepted_similarity_edges.csv")

        assign_sample_ids = {r["original_sample_id"] for r in clean_assign_rows}
        clean_sample_ids = {r["original_sample_id"] for r in clean_rows}
        multi_member_groups = sum(1 for r in clean_groups_rows if int(r["member_count"]) > 1)
        mixed_groups = sum(1 for r in clean_groups_rows if str(r.get("is_mixed_class", "")).lower() == "true")

        grouping_checks = {
            "near_audit_fingerprint_match": near_fp == ver_config.expected_near_audit_fingerprint,
            "candidate_grouping_fingerprint_match": cand_group_fp == ver_config.expected_candidate_grouping_fingerprint,
            "phase46_consistency_passed": bool(near_consistency.get("passed", False)),
            "accepted_edges_match": len(clean_edges_rows) == ver_config.expected_accepted_edge_count,
            "single_group_assignment_per_clean_sample": (
                len(clean_assign_rows) == len(clean_rows) and assign_sample_ids == clean_sample_ids
            ),
            "every_clean_record_has_similarity_group": all(bool(r.get("similarity_group_id")) for r in clean_rows),
        }
        grouping_integrity_passed = all(grouping_checks.values())
        grouping_integrity_report = {
            "near_audit_fingerprint": near_fp,
            "candidate_grouping_fingerprint": cand_group_fp,
            "approved_grouping_policy": ver_config.approved_grouping_policy_name,
            "total_similarity_groups": len(clean_groups_rows),
            "singleton_groups": len(clean_groups_rows) - multi_member_groups,
            "multi_member_groups": multi_member_groups,
            "mixed_label_groups": mixed_groups,
            "accepted_edges": len(clean_edges_rows),
            "checks": grouping_checks,
            "passed": grouping_integrity_passed,
        }

        # 4. Splitting, Leakage Prevention, CV & Test Protection (4.8)
        cb("Verifying outer partitions, 5-fold Train CV, and TestSetLock...")
        split_meta = _read_json(split_dir / "split_metadata.json")
        split_summary = _read_json(split_dir / "split_summary.json")
        split_val = _read_json(split_dir / "split_integrity_validation.json")
        exact_overlap = _read_json(split_dir / "exact_duplicate_overlap_report.json")
        group_overlap = _read_json(split_dir / "similarity_group_overlap_report.json")
        excl_val = _read_json(split_dir / "excluded_sample_validation.json")
        test_lock_data = _read_json(split_dir / "test_set_lock.json")
        split_fp = _read_sha256_token(split_dir / "split_fingerprint.sha256")

        train_rows = _read_csv_rows(split_dir / "train_manifest.csv")
        val_rows = _read_csv_rows(split_dir / "validation_manifest.csv")
        test_rows = _read_csv_rows(split_dir / "test_manifest.csv")

        train_ids = {r["original_sample_id"] for r in train_rows}
        val_ids = {r["original_sample_id"] for r in val_rows}
        test_ids = {r["original_sample_id"] for r in test_rows}
        train_groups = {r["similarity_group_id"] for r in train_rows}
        val_groups = {r["similarity_group_id"] for r in val_rows}
        test_groups = {r["similarity_group_id"] for r in test_rows}

        splitting_checks = {
            "split_validation_passed": bool(split_val.get("passed", False)),
            "partition_sum_equals_clean": (len(train_rows) + len(val_rows) + len(test_rows)) == len(clean_rows),
            "sample_ids_disjoint": (len(train_ids & val_ids) == 0 and len(train_ids & test_ids) == 0 and len(val_ids & test_ids) == 0),
            "similarity_groups_disjoint": (len(train_groups & val_groups) == 0 and len(train_groups & test_groups) == 0 and len(val_groups & test_groups) == 0),
            "exact_overlap_zero": bool(exact_overlap.get("zero_exact_overlap", False)),
            "group_overlap_zero": bool(group_overlap.get("zero_canonical_group_overlap", False)),
            "excluded_zero_in_splits": bool(excl_val.get("zero_excluded_leakage", False)) and len(excl_val.get("excluded_samples_found_in_splits", ["missing"])) == 0,
            "stratification_within_tolerance": float(split_summary.get("max_class_proportion_deviation", 1.0)) <= split_config.stratification_tolerance,
            "split_fingerprint_consistent": (
                split_fp == str(split_meta.get("split_fingerprint", ""))
                and (split_result is None or split_fp == split_result.split_fingerprint)
            ),
        }
        splitting_integrity_passed = all(splitting_checks.values())
        splitting_integrity_report = {
            "split_version": split_config.split_version,
            "split_fingerprint": split_fp,
            "train_count": len(train_rows),
            "validation_count": len(val_rows),
            "test_count": len(test_rows),
            "actual_ratios": split_summary.get("actual_ratios", {}),
            "max_class_proportion_deviation": split_summary.get("max_class_proportion_deviation"),
            "stratification_tolerance": split_config.stratification_tolerance,
            "checks": splitting_checks,
            "passed": splitting_integrity_passed,
        }

        # CV verification
        cv_val = _read_json(cv_dir / "cv_integrity_validation.json")
        cv_fp = _read_sha256_token(cv_dir / "cv_fingerprint.sha256")
        fold_dirs_ok = True
        fold_val_union: set[str] = set()
        fold_leaks: List[str] = []
        for fid in range(1, split_config.cv_n_splits + 1):
            fdir = cv_dir / f"fold_{fid:02d}"
            ftr_p = fdir / "fold_train_manifest.csv"
            fva_p = fdir / "fold_val_manifest.csv"
            if not (ftr_p.is_file() and fva_p.is_file()):
                fold_dirs_ok = False
                continue
            ftr = _read_csv_rows(ftr_p)
            fva = _read_csv_rows(fva_p)
            ftr_ids = {r["original_sample_id"] for r in ftr}
            fva_ids = {r["original_sample_id"] for r in fva}
            ftr_grps = {r["similarity_group_id"] for r in ftr}
            fva_grps = {r["similarity_group_id"] for r in fva}
            if (ftr_ids & fva_ids) or (ftr_grps & fva_grps):
                fold_leaks.append(f"fold_{fid:02d}_overlap")
            if (ftr_ids | fva_ids) != train_ids:
                fold_leaks.append(f"fold_{fid:02d}_non_train_or_incomplete")
            fold_val_union |= fva_ids

        cv_checks = {
            "cv_validation_passed": bool(cv_val.get("passed", False)),
            "fold_manifests_exist": fold_dirs_ok,
            "zero_fold_leakage": len(fold_leaks) == 0,
            "fold_val_union_equals_outer_train": fold_val_union == train_ids,
            "zero_outer_val_in_cv": bool(cv_val.get("zero_outer_val_in_cv", False)),
            "zero_outer_test_in_cv": bool(cv_val.get("zero_outer_test_in_cv", False)),
            "cv_fingerprint_consistent": (
                cv_fp == str(cv_val.get("cv_fingerprint", ""))
                and (split_result is None or cv_fp == split_result.cv_fingerprint)
            ),
        }
        cv_integrity_passed = all(cv_checks.values())
        cv_integrity_report = {
            "cv_n_splits": split_config.cv_n_splits,
            "cv_random_seed": split_config.cv_random_seed,
            "cv_fingerprint": cv_fp,
            "total_train_samples": len(train_rows),
            "fold_leaks": fold_leaks,
            "checks": cv_checks,
            "passed": cv_integrity_passed,
        }

        leakage_prevention_report = {
            "zero_exact_duplicate_leakage": cleaning_checks["zero_duplicate_file_hashes_in_clean"] and cleaning_checks["zero_duplicate_pixel_hashes_in_clean"],
            "zero_similarity_group_leakage_outer": splitting_checks["similarity_groups_disjoint"],
            "zero_similarity_group_leakage_cv": cv_checks["zero_fold_leakage"],
            "zero_excluded_samples_in_splits": splitting_checks["excluded_zero_in_splits"],
            "zero_outer_val_or_test_in_cv": cv_checks["zero_outer_val_in_cv"] and cv_checks["zero_outer_test_in_cv"],
            "accepted_similarity_edges_preserved": grouping_checks["accepted_edges_match"],
            "passed": (
                cleaning_integrity_passed
                and grouping_integrity_passed
                and splitting_integrity_passed
                and cv_integrity_passed
            ),
        }

        # Test set protection verification
        recomputed_test_ids_sha = compute_canonical_json_sha256({"test_sample_ids": sorted(test_ids)})
        guard_blocked_fitting = False
        try:
            assert_test_set_protected("feature_scaler_fitting", split_dir=split_dir)
        except PermissionError:
            guard_blocked_fitting = True
        guard_blocked_overlap = False
        try:
            assert_test_set_protected(
                "pca_fitting",
                candidate_sample_ids=sorted(test_ids)[:1],
                test_sample_ids=test_ids,
            )
        except PermissionError:
            guard_blocked_overlap = True
        guard_locks_pre_phase10_eval = False
        try:
            assert_test_set_protected("final_test_evaluation")
        except PhaseLockError:
            guard_locks_pre_phase10_eval = True

        test_lock_active = (
            bool(test_lock_data.get("locked", False))
            and recomputed_test_ids_sha == str(test_lock_data.get("test_sample_ids_sha256", ""))
            and int(test_lock_data.get("test_sample_count", -1)) == len(test_rows)
            and guard_blocked_fitting
            and guard_blocked_overlap
            and guard_locks_pre_phase10_eval
        )
        test_set_protection_report = {
            "split_version": split_config.split_version,
            "test_sample_count": len(test_rows),
            "locked": bool(test_lock_data.get("locked", False)),
            "test_sample_ids_sha256_expected": test_lock_data.get("test_sample_ids_sha256"),
            "test_sample_ids_sha256_verified": recomputed_test_ids_sha,
            "guard_blocks_pre_eval_fitting": guard_blocked_fitting,
            "guard_blocks_test_sample_overlap": guard_blocked_overlap,
            "guard_locks_pre_phase10_eval": guard_locks_pre_phase10_eval,
            "authorized_evaluation_phase": test_lock_data.get("authorized_evaluation_phase"),
            "forbidden_operations": test_lock_data.get("forbidden_operations", []),
            "passed": test_lock_active,
        }

        # Reproducibility & Environment
        reproducibility_verified = (
            source_checks["original_manifest_fingerprint_match"]
            and cleaning_checks["version_fingerprint_consistent"]
            and splitting_checks["split_fingerprint_consistent"]
            and cv_checks["cv_fingerprint_consistent"]
        )
        reproducibility_report = {
            "random_seed": split_config.random_seed,
            "cv_random_seed": split_config.cv_random_seed,
            "dataset_version_fingerprint": ver_fp,
            "split_fingerprint": split_fp,
            "cv_fingerprint": cv_fp,
            "reproducibility_verified": reproducibility_verified,
            "passed": reproducibility_verified,
        }

        all_checks_passed = (
            source_integrity_passed
            and cleaning_integrity_passed
            and grouping_integrity_passed
            and splitting_integrity_passed
            and cv_integrity_passed
            and test_lock_active
            and reproducibility_verified
        )

        foundation_fingerprint = _canonical_hash(
            {
                "archive_sha256": acq_result.archive_sha256,
                "manifest_fingerprint": orig_manifest_fp,
                "exact_audit_fingerprint": exact_fp,
                "cleaning_policy_fingerprint": policy_fp,
                "near_audit_fingerprint": near_fp,
                "candidate_grouping_fingerprint": cand_group_fp,
                "dataset_version_fingerprint": ver_fp,
                "split_fingerprint": split_fp,
                "cv_fingerprint": cv_fp,
                "test_sample_ids_sha256": recomputed_test_ids_sha,
                "all_checks_passed": all_checks_passed,
            }
        )

        artifact_registry = {
            "schema_version": "1.0.0",
            "foundation_fingerprint": foundation_fingerprint,
            "artifacts": {
                "original_manifest_dir": "dataset/processed/manifests/original_20000",
                "exact_duplicate_audit_dir": "dataset/processed/duplicate_audit/original_20000/exact",
                "cleaning_decision_dir": "dataset/processed/cleaning_decisions/original_20000/exact",
                "near_duplicate_audit_dir": "dataset/processed/duplicate_audit/original_20000/near",
                "clean_dataset_version_dir": "dataset/processed/clean_19972",
                "dataset_version_registry": "dataset/processed/dataset_version_registry.json",
                "split_dir": f"dataset/processed/splits/{split_config.split_version}",
                "cv_dir": f"dataset/processed/splits/{split_config.split_version}/cross_validation",
                "foundation_verification_dir": "dataset/processed/foundation_verification",
            },
            "fingerprints": {
                "original_archive_sha256": acq_result.archive_sha256,
                "original_manifest_fingerprint": orig_manifest_fp,
                "exact_audit_fingerprint": exact_fp,
                "cleaning_policy_fingerprint": policy_fp,
                "near_audit_fingerprint": near_fp,
                "candidate_grouping_fingerprint": cand_group_fp,
                "dataset_version_fingerprint": ver_fp,
                "split_fingerprint": split_fp,
                "cv_fingerprint": cv_fp,
                "foundation_fingerprint": foundation_fingerprint,
            },
        }

        dal_foundation_summary = {
            "status": "COMPLETED_AND_VERIFIED" if all_checks_passed else "FAILED",
            "dataset_version": ver_config.target_dataset_version,
            "split_version": split_config.split_version,
            "original_samples": len(orig_rows),
            "eligible_samples": len(clean_rows),
            "excluded_samples": len(excl_lineage_rows),
            "train_count": len(train_rows),
            "validation_count": len(val_rows),
            "test_count": len(test_rows),
            "cv_folds_verified": split_config.cv_n_splits,
            "gates": {
                "source_integrity_passed": source_integrity_passed,
                "cleaning_integrity_passed": cleaning_integrity_passed,
                "grouping_integrity_passed": grouping_integrity_passed,
                "splitting_integrity_passed": splitting_integrity_passed,
                "cv_integrity_passed": cv_integrity_passed,
                "test_lock_active": test_lock_active,
                "reproducibility_verified": reproducibility_verified,
                "all_checks_passed": all_checks_passed,
            },
            "fingerprints": artifact_registry["fingerprints"],
        }

        env_manifest = collect_environment_manifest()
        report_md = self._build_markdown_report(
            dal_foundation_summary=dal_foundation_summary,
            grouping_report=grouping_integrity_report,
            splitting_report=splitting_integrity_report,
            env_manifest=env_manifest,
        )

        written: List[str] = []

        def _write_j(name: str, obj: Dict[str, Any]) -> None:
            p = out_dir / name
            atomic_write_json(p, obj)
            written.append(str(p))

        def _write_t(name: str, txt: str) -> None:
            p = out_dir / name
            atomic_write_text(p, txt)
            written.append(str(p))

        _write_j("dal_foundation_summary.json", dal_foundation_summary)
        _write_j("dataset_integrity_report.json", dataset_integrity_report)
        _write_j("cleaning_integrity_report.json", cleaning_integrity_report)
        _write_j("grouping_integrity_report.json", grouping_integrity_report)
        _write_j("splitting_integrity_report.json", splitting_integrity_report)
        _write_j("cross_validation_integrity_report.json", cv_integrity_report)
        _write_j("leakage_prevention_report.json", leakage_prevention_report)
        _write_j("test_set_protection_report.json", test_set_protection_report)
        _write_j("reproducibility_report.json", reproducibility_report)
        _write_j("artifact_registry.json", artifact_registry)
        _write_j("environment_manifest.json", env_manifest)
        _write_t("foundation_fingerprint.sha256", f"{foundation_fingerprint}  dal_foundation_summary.json\n")
        _write_t("DAL_Foundation_Verification_Report.md", report_md)

        if not all_checks_passed:
            errors.append("One or more DAL foundation verification gates failed.")

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        elapsed = time.perf_counter() - t0

        return FoundationVerificationResult(
            dataset_version=ver_config.target_dataset_version,
            split_version=split_config.split_version,
            original_samples=len(orig_rows),
            eligible_samples=len(clean_rows),
            excluded_samples=len(excl_lineage_rows),
            train_count=len(train_rows),
            validation_count=len(val_rows),
            test_count=len(test_rows),
            cv_folds_verified=split_config.cv_n_splits,
            source_integrity_passed=source_integrity_passed,
            cleaning_integrity_passed=cleaning_integrity_passed,
            grouping_integrity_passed=grouping_integrity_passed,
            splitting_integrity_passed=splitting_integrity_passed,
            cv_integrity_passed=cv_integrity_passed,
            test_lock_active=test_lock_active,
            reproducibility_verified=reproducibility_verified,
            all_checks_passed=all_checks_passed,
            dataset_version_fingerprint=ver_fp,
            split_fingerprint=split_fp,
            cv_fingerprint=cv_fp,
            foundation_fingerprint=foundation_fingerprint,
            generated_artifacts=written,
            output_dir=str(out_dir),
            runtime_seconds=elapsed,
            peak_memory_mb=peak_bytes / (1024 * 1024),
            memory_measurement_method="python_tracemalloc_peak",
            status="COMPLETED_AND_VERIFIED" if all_checks_passed else "FAILED",
            errors=errors,
            warnings=warnings,
        )

    @staticmethod
    def _build_markdown_report(
        dal_foundation_summary: Dict[str, Any],
        grouping_report: Dict[str, Any],
        splitting_report: Dict[str, Any],
        env_manifest: Dict[str, Any],
    ) -> str:
        gates = dal_foundation_summary["gates"]
        fps = dal_foundation_summary["fingerprints"]
        lines = [
            "# DAL Foundation Verification Report (Phases 4.1-4.9)",
            "",
            "## 1. End-to-End Verification Status",
            "",
            f"- **Overall Status:** `{dal_foundation_summary['status']}`",
            f"- **Clean Dataset Version:** `{dal_foundation_summary['dataset_version']}` (`{dal_foundation_summary['eligible_samples']:,}` eligible, `{dal_foundation_summary['excluded_samples']}` excluded from `{dal_foundation_summary['original_samples']:,}`)",
            f"- **Split Version:** `{dal_foundation_summary['split_version']}` (`train={dal_foundation_summary['train_count']:,}`, `validation={dal_foundation_summary['validation_count']:,}`, `test={dal_foundation_summary['test_count']:,}`)",
            f"- **CV Folds Verified:** `{dal_foundation_summary['cv_folds_verified']}` (strictly outer-train only)",
            "",
            "## 2. Gate Matrix",
            "",
            "| Gate | Passed |",
            "| :--- | :--- |",
        ]
        for k, v in gates.items():
            lines.append(f"| `{k}` | `{v}` |")
        lines.extend([
            "",
            "## 3. Similarity Group & Stratification Summary",
            "",
            f"- **Total Similarity Groups:** `{grouping_report['total_similarity_groups']:,}` (`{grouping_report['multi_member_groups']}` multi-member, `{grouping_report['mixed_label_groups']}` mixed-label, `{grouping_report['accepted_edges']}` accepted edges)",
            f"- **Max Class Proportion Deviation:** `{splitting_report['max_class_proportion_deviation']:.6f}` (tolerance: `{splitting_report['stratification_tolerance']}`)",
            "",
            "## 4. Cryptographic Fingerprints",
            "",
        ])
        for k, v in fps.items():
            lines.append(f"- **`{k}`:** `{v}`")
        lines.extend([
            "",
            "## 5. Runtime Environment",
            "",
            f"- **Python:** `{env_manifest['python_version']}` (`{env_manifest['python_implementation']}`)",
            f"- **OS:** `{env_manifest['os']} {env_manifest['os_release']}` (`{env_manifest['machine']}`)",
            f"- **Device:** `{env_manifest['execution_device']}` (CPUs: `{env_manifest['cpu_count']}`)",
        ])
        return "\n".join(lines) + "\n"


def format_foundation_summary_console(result: FoundationVerificationResult) -> str:
    """Format concise console output for `--mode verify-dal` and `--mode prepare-data-foundation`."""
    return "\n".join([
        "=" * 72,
        "PHASE 4.9 - COMPLETE DAL FOUNDATION VERIFICATION SUMMARY",
        "=" * 72,
        f"Status                       : {result.status}",
        f"Clean Dataset Version        : {result.dataset_version} ({result.eligible_samples:,} eligible / {result.excluded_samples} excluded)",
        f"Split Version                : {result.split_version} (train={result.train_count:,}, val={result.validation_count:,}, test={result.test_count:,})",
        f"CV Folds Verified            : {result.cv_folds_verified} (train-only StratifiedGroupKFold)",
        f"Source Integrity             : {result.source_integrity_passed}",
        f"Cleaning & Version Integrity : {result.cleaning_integrity_passed}",
        f"Grouping Integrity           : {result.grouping_integrity_passed}",
        f"Splitting Integrity          : {result.splitting_integrity_passed}",
        f"CV Integrity                 : {result.cv_integrity_passed}",
        f"TestSetLock Active           : {result.test_lock_active}",
        f"Reproducibility Verified     : {result.reproducibility_verified}",
        f"Dataset Version Fingerprint  : {result.dataset_version_fingerprint}",
        f"Split Fingerprint            : {result.split_fingerprint}",
        f"CV Fingerprint               : {result.cv_fingerprint}",
        f"Foundation Fingerprint       : {result.foundation_fingerprint}",
        f"Artifacts Written            : {len(result.generated_artifacts)} in {result.output_dir}",
        f"Runtime / Peak Memory        : {result.runtime_seconds:.2f}s / {result.peak_memory_mb:.2f} MB",
        "=" * 72,
    ])
