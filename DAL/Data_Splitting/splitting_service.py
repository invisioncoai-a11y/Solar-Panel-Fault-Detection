"""Orchestration service and CLI summary formatter for Phase 4.8 Dataset Splitting."""

from pathlib import Path
import time
import tracemalloc
from typing import Callable, Dict, List, Optional

from Contracts.dataset_contracts import (
    CrossValidationIntegrityReport,
    DatasetSplittingConfig,
    DatasetSplittingResult,
    SplitLeakageValidationResult,
    TestSetLock,
)
from DAL.Data_Splitting.cross_validation_splitter import build_training_only_cv_folds
from DAL.Data_Splitting.group_assignment_loader import load_clean_version_for_splitting
from DAL.Data_Splitting.split_assignment_builder import build_sample_split_manifests
from DAL.Data_Splitting.split_distribution_analyzer import (
    SplitDistributionSummary,
    analyze_split_distributions,
)
from DAL.Data_Splitting.split_fingerprint import compute_split_fingerprint
from DAL.Data_Splitting.split_leakage_validator import (
    validate_split_leakage_and_diagnostics,
)
from DAL.Data_Splitting.split_repository import persist_split_artifacts
from DAL.Data_Splitting.stratified_group_splitter import assign_groups_stratified
from DAL.Data_Splitting.test_set_guard import create_test_set_lock
from Visualization.visualization_core import VisualizationCore


def _build_split_report_md(
    split_config: DatasetSplittingConfig,
    dist_summary: SplitDistributionSummary,
    cv_counts: Dict[int, Dict[str, int]],
    residual_rows: List[Dict[str, object]],
    split_fingerprint: str,
    cv_fingerprint: str,
    dataset_version_fingerprint: str,
) -> str:
    pc = dist_summary.partition_counts
    tot = sum(pc.values())
    lines = [
        f"# Leakage-Aware Dataset Splitting Report — `{split_config.split_version}`",
        "",
        "## 1. Partitioning & Fingerprint Summary",
        "",
        f"- **Source Version:** `{split_config.source_dataset_version}` (`{dataset_version_fingerprint}`)",
        f"- **Approved Similarity Policy:** `{split_config.approved_grouping_policy_name}`",
        f"- **Random Seed:** `{split_config.random_seed}`",
        f"- **Split Proportions:** Train=`{pc['train']}` (`{pc['train']/tot*100:.2f}%`), "
        f"Validation=`{pc['validation']}` (`{pc['validation']/tot*100:.2f}%`), "
        f"Test=`{pc['test']}` (`{pc['test']/tot*100:.2f}%`), Total=`{tot}`",
        f"- **Max Class Proportion Deviation:** `{dist_summary.max_class_proportion_deviation:.6f}`",
        f"- **Split Fingerprint (SHA-256):** `{split_fingerprint}`",
        f"- **Training CV Fingerprint (SHA-256):** `{cv_fingerprint}`",
        "",
        "## 2. Per-Class Allocation",
        "",
        "| ID | Class Name | Total | Train (Target) | Val (Target) | Test (Target) |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in dist_summary.class_distribution_rows:
        lines.append(
            f"| {r['class_id']} | {r['original_class_name']} | {r['total']} | "
            f"{r['train_actual']} ({r['train_target']}) | "
            f"{r['validation_actual']} ({r['validation_target']}) | "
            f"{r['test_actual']} ({r['test_target']}) |"
        )
    lines.extend([
        "",
        "## 3. Training-Only 5-Fold Cross-Validation Counts",
        "",
        "| Fold | Fold Train | Fold Val |",
        "| ---: | ---: | ---: |",
    ])
    for fid in sorted(cv_counts.keys()):
        lines.append(f"| {fid:02d} | {cv_counts[fid]['fold_train']} | {cv_counts[fid]['fold_val']} |")
    lines.extend([
        "",
        "## 4. Residual Similarity Diagnostics Across Partitions",
        "",
        "| Diagnostic Policy | Candidates | Same Partition | Cross Partition | Note |",
        "| --- | ---: | ---: | ---: | --- |",
    ])
    for rr in residual_rows:
        lines.append(
            f"| `{rr['diagnostic_policy']}` | {rr['total_candidate_pairs']} | "
            f"{rr['same_partition_pairs']} | {rr['cross_partition_pairs']} | {rr['interpretation']} |"
        )
    lines.append("")
    return "\n".join(lines)


class DatasetSplittingService:
    """Executes Phase 4.8 group-aware 70/15/15 split and training-only 5-fold CV."""

    def execute(
        self,
        split_config: DatasetSplittingConfig,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> DatasetSplittingResult:
        t0 = time.perf_counter()
        tracemalloc.start()
        try:
            errors: List[str] = []
            warnings: List[str] = []
            if not split_config.enabled:
                return self._failed(split_config, ["Dataset splitting disabled."], warnings, time.perf_counter() - t0)

            if progress_callback:
                progress_callback("Validating clean_19972 manifest and similarity group invariants...")

            bundle = load_clean_version_for_splitting(split_config)
            if not bundle.valid:
                return self._failed(split_config, list(bundle.errors), warnings, time.perf_counter() - t0)

            if progress_callback:
                progress_callback("Running constrained stratified group allocation (70/15/15, seed=42)...")

            group_split = assign_groups_stratified(bundle.clean_rows, split_config)
            combined_rows, by_partition = build_sample_split_manifests(
                clean_rows=bundle.clean_rows,
                group_split=group_split,
                split_version=split_config.split_version,
            )
            dist_summary = analyze_split_distributions(by_partition=by_partition, group_split=group_split)
            audit = validate_split_leakage_and_diagnostics(
                split_config=split_config,
                bundle=bundle,
                combined_rows=combined_rows,
                by_partition=by_partition,
                dist_summary=dist_summary,
            )
            if not audit.validation.passed:
                return self._failed(
                    split_config, list(audit.validation.violations), warnings, time.perf_counter() - t0,
                    leakage_val=audit.validation,
                )

            if progress_callback:
                progress_callback("Constructing training-only 5-fold StratifiedGroupKFold CV splits...")

            val_sids = {r["original_sample_id"].strip() for r in by_partition["validation"]}
            test_sids = {r["original_sample_id"].strip() for r in by_partition["test"]}
            cv_res = build_training_only_cv_folds(
                train_rows=by_partition["train"],
                outer_validation_sample_ids=val_sids,
                outer_test_sample_ids=test_sids,
                split_config=split_config,
            )
            if not cv_res.integrity_report.passed:
                return self._failed(
                    split_config, list(cv_res.integrity_report.violations), warnings,
                    time.perf_counter() - t0, leakage_val=audit.validation, cv_val=cv_res.integrity_report,
                )

            split_fp = compute_split_fingerprint(
                split_version=split_config.split_version,
                source_dataset_version=split_config.source_dataset_version,
                dataset_version_fingerprint=bundle.dataset_version_fingerprint,
                approved_grouping_policy_name=split_config.approved_grouping_policy_name,
                algorithm_name=group_split.algorithm_name,
                random_seed=split_config.random_seed,
                combined_split_rows=combined_rows,
            )
            test_lock = create_test_set_lock(
                split_version=split_config.split_version,
                split_fingerprint=split_fp,
                dataset_version_fingerprint=bundle.dataset_version_fingerprint,
                test_rows=by_partition["test"],
            )

            split_md = _build_split_report_md(
                split_config=split_config,
                dist_summary=dist_summary,
                cv_counts=cv_res.integrity_report.fold_counts,
                residual_rows=audit.residual_diagnostics_rows,
                split_fingerprint=split_fp,
                cv_fingerprint=cv_res.cv_fingerprint,
                dataset_version_fingerprint=bundle.dataset_version_fingerprint,
            )

            viz_paths: List[str] = []
            if split_config.generate_visualizations:
                if progress_callback:
                    progress_callback("Generating 10 decoupled Phase 4.8 split & CV visualizations...")
                viz_dir = Path(split_config.output_split_dir).resolve() / "visualizations"
                viz_core = VisualizationCore()
                viz_paths = viz_core.render_phase4_8_splitting_visualizations(
                    out_dir=viz_dir,
                    partition_counts=dist_summary.partition_counts,
                    targets=group_split.overall_targets,
                    class_rows=dist_summary.class_distribution_rows,
                    binary_rows=dist_summary.binary_distribution_rows,
                    group_rows=dist_summary.group_distribution_rows,
                    cv_dist_rows=cv_res.fold_distribution_rows,
                    residual_rows=audit.residual_diagnostics_rows,
                    dpi=int(split_config.visualization_settings.get("figure_dpi", 150)),
                    style=str(split_config.visualization_settings.get("figure_style", "seaborn-v0_8-whitegrid")),
                )

            if progress_callback:
                progress_callback("Persisting split manifests, CV folds, and held-out test lock...")

            artifacts = persist_split_artifacts(
                split_config=split_config,
                dataset_version_fingerprint=bundle.dataset_version_fingerprint,
                source_grouping_fingerprint=bundle.source_grouping_fingerprint,
                group_split=group_split,
                combined_rows=combined_rows,
                by_partition=by_partition,
                dist_summary=dist_summary,
                audit=audit,
                cv_res=cv_res,
                test_lock=test_lock,
                split_fingerprint=split_fp,
                split_report_md=split_md,
                visualizations=viz_paths,
            )

            _, peak_bytes = tracemalloc.get_traced_memory()
            return DatasetSplittingResult(
                split_version=split_config.split_version,
                source_dataset_version=split_config.source_dataset_version,
                algorithm_name=group_split.algorithm_name,
                random_seed=split_config.random_seed,
                train_count=len(by_partition["train"]),
                validation_count=len(by_partition["validation"]),
                test_count=len(by_partition["test"]),
                class_distribution_by_split=dist_summary.class_distribution_by_split,
                binary_distribution_by_split=dist_summary.binary_distribution_by_split,
                cv_fold_counts=cv_res.integrity_report.fold_counts,
                leakage_validation=audit.validation,
                cv_validation=cv_res.integrity_report,
                test_set_lock=test_lock,
                split_fingerprint=split_fp,
                cv_fingerprint=cv_res.cv_fingerprint,
                config_fingerprint=split_config.config_fingerprint,
                residual_diagnostics_count=len(audit.residual_diagnostics_rows),
                generated_visualizations=viz_paths,
                generated_artifacts=artifacts,
                output_dir=str(Path(split_config.output_split_dir).resolve()),
                runtime_seconds=round(time.perf_counter() - t0, 4),
                peak_memory_mb=round(peak_bytes / (1024 * 1024), 4),
                memory_measurement_method="tracemalloc.get_traced_memory",
                status="COMPLETED",
                errors=errors,
                warnings=warnings,
            )
        finally:
            tracemalloc.stop()

    def _failed(
        self,
        split_config: DatasetSplittingConfig,
        errors: List[str],
        warnings: List[str],
        runtime_sec: float,
        leakage_val: Optional[SplitLeakageValidationResult] = None,
        cv_val: Optional[CrossValidationIntegrityReport] = None,
    ) -> DatasetSplittingResult:
        _, peak_bytes = tracemalloc.get_traced_memory()
        if leakage_val is None:
            leakage_val = SplitLeakageValidationResult(
                split_config.split_version, 0, 0, 0, 0, 0, 0,
                False, False, False, False, False, False, False, False, False, False, False, False, False,
                1.0, False, errors,
            )
        if cv_val is None:
            cv_val = CrossValidationIntegrityReport(
                split_config.cv_n_splits, split_config.cv_random_seed, 0, 0,
                False, False, False, False, False, False, "", {}, {}, False, errors,
            )
        dummy_lock = TestSetLock(
            split_config.split_version, "", "", 0, "", False, [], "10", ""
        )
        return DatasetSplittingResult(
            split_version=split_config.split_version,
            source_dataset_version=split_config.source_dataset_version,
            algorithm_name="failed",
            random_seed=split_config.random_seed,
            train_count=0,
            validation_count=0,
            test_count=0,
            class_distribution_by_split={},
            binary_distribution_by_split={},
            cv_fold_counts={},
            leakage_validation=leakage_val,
            cv_validation=cv_val,
            test_set_lock=dummy_lock,
            split_fingerprint="",
            cv_fingerprint="",
            config_fingerprint=split_config.config_fingerprint,
            residual_diagnostics_count=0,
            generated_visualizations=[],
            generated_artifacts=[],
            output_dir=str(Path(split_config.output_split_dir).resolve()),
            runtime_seconds=round(runtime_sec, 4),
            peak_memory_mb=round(peak_bytes / (1024 * 1024), 4),
            memory_measurement_method="tracemalloc.get_traced_memory",
            status="FAILED",
            errors=errors,
            warnings=warnings,
        )


def format_splitting_summary_console(result: DatasetSplittingResult) -> str:
    """Format detailed CLI summary for Phase 4.8 dataset splitting & CV folds."""
    lines = [
        f"Phase 4.8 Dataset Splitting Status : {result.status}",
        f"Split Version / Source Version     : {result.split_version} <- {result.source_dataset_version}",
        f"Algorithm / Seed                   : {result.algorithm_name} (seed={result.random_seed})",
        f"Train / Validation / Test Counts   : {result.train_count} / {result.validation_count} / {result.test_count}",
        f"Leakage Validation Passed          : {result.leakage_validation.passed}",
        f"CV Validation Passed (5-Fold Train): {result.cv_validation.passed}",
        f"Held-Out Test Set Locked           : {result.test_set_lock.locked} ({result.test_set_lock.test_sample_count} samples)",
        f"Split Fingerprint (SHA-256)        : {result.split_fingerprint}",
        f"CV Fingerprint (SHA-256)           : {result.cv_fingerprint}",
        f"Output Directory                   : {result.output_dir}",
        f"Artifacts / Visualizations         : {len(result.generated_artifacts)} artifacts, {len(result.generated_visualizations)} plots",
        f"Runtime / Peak Traced Memory       : {result.runtime_seconds:.4f}s / {result.peak_memory_mb:.4f} MB",
    ]
    if result.errors:
        lines.append("Errors:")
        lines.extend(f"  - {e}" for e in result.errors)
    return "\n".join(lines)
