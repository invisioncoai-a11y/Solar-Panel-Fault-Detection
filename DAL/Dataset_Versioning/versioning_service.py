"""Orchestration service and CLI summary formatter for Phase 4.7 Dataset Versioning."""

from pathlib import Path
import time
import tracemalloc
from typing import Callable, Dict, List, Optional

from Contracts.dataset_contracts import (
    DatasetAcquisitionConfig,
    DatasetAcquisitionResult,
    DatasetInspectionConfig,
    DatasetVersioningConfig,
    DatasetVersionResult,
    DatasetVersionValidationResult,
)
from DAL.Dataset_Versioning.clean_manifest_builder import build_clean_manifest
from DAL.Dataset_Versioning.dataset_version_registry import register_dataset_version
from DAL.Dataset_Versioning.dataset_version_repository import (
    persist_dataset_version_artifacts,
)
from DAL.Dataset_Versioning.dataset_version_validator import validate_dataset_version
from DAL.Dataset_Versioning.eligibility_resolver import resolve_eligibility
from DAL.Dataset_Versioning.exclusion_lineage_builder import build_exclusion_lineage
from DAL.Dataset_Versioning.similarity_group_integrator import integrate_similarity_groups
from DAL.Dataset_Versioning.source_artifact_validator import (
    validate_and_load_versioning_sources,
)
from DAL.Dataset_Versioning.version_fingerprint import compute_dataset_version_fingerprint


def _build_version_report_md(
    ver_config: DatasetVersioningConfig,
    comparison_rows: List[Dict[str, object]],
    clean_bin_counts: Dict[str, int],
    groups_summary: Dict[str, int],
    source_fps: Dict[str, str],
    version_fingerprint: str,
) -> str:
    lines = [
        f"# Immutable Dataset Version Report — `{ver_config.target_dataset_version}`",
        "",
        "## 1. Version & Lineage Summary",
        "",
        f"- **Target Dataset Version:** `{ver_config.target_dataset_version}`",
        f"- **Source Dataset Version:** `{ver_config.source_dataset_version}`",
        f"- **Materialization Mode:** Logical manifest only (zero physical JPEG copies; relative pointers to original images)",
        f"- **Approved Similarity Policy:** `{ver_config.approved_grouping_policy_name}` (`{ver_config.grouping_policy_version}`)",
        f"- **Dataset Version Fingerprint (SHA-256):** `{version_fingerprint}`",
        f"- **Source Manifest Fingerprint:** `{source_fps['manifest_fingerprint']}`",
        f"- **Source Exact Audit Fingerprint:** `{source_fps['exact_audit_fingerprint']}`",
        f"- **Source Cleaning Policy Fingerprint:** `{source_fps['cleaning_policy_fingerprint']}`",
        f"- **Source Near Audit Fingerprint:** `{source_fps['near_audit_fingerprint']}`",
        f"- **Source Candidate Grouping Fingerprint:** `{source_fps['candidate_grouping_fingerprint']}`",
        "",
        "## 2. Similarity Group Integration",
        "",
        f"- **Total Groups:** `{groups_summary['total_groups']}`",
        f"- **Singleton Groups:** `{groups_summary['singleton_groups']}`",
        f"- **Multi-Member Groups:** `{groups_summary['multi_member_groups']}` (`{groups_summary['mixed_label_groups']}` mixed-label)",
        f"- **Accepted Similarity Edges:** `{groups_summary['accepted_edges']}`",
        "",
        "## 3. Binary & Multiclass Distribution",
        "",
        f"- **Normal (0):** `{clean_bin_counts['Normal']}` | **Anomaly (1):** `{clean_bin_counts['Anomaly']}`",
        "",
        "| ID | Class Name | Original | Excluded | Clean Retained | Retention % | Clean Share % |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in comparison_rows:
        lines.append(
            f"| {r['class_id']} | {r['original_class_name']} | {r['original_count']} | "
            f"{r['excluded_count']} | {r['clean_count']} | {r['retention_percentage']:.4f}% | "
            f"{r['clean_share_percentage']:.4f}% |"
        )
    lines.append("")
    return "\n".join(lines)


class DatasetVersioningService:
    """Executes Phase 4.7 immutable logical dataset version materialization (`clean_19972`)."""

    def execute(
        self,
        acq_config: DatasetAcquisitionConfig,
        insp_config: DatasetInspectionConfig,
        ver_config: DatasetVersioningConfig,
        acq_result: DatasetAcquisitionResult,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> DatasetVersionResult:
        t0 = time.perf_counter()
        tracemalloc.start()
        try:
            errors: List[str] = []
            warnings: List[str] = list(acq_result.warnings)
            if not ver_config.enabled:
                return self._failed(acq_config, ver_config, ["Dataset versioning disabled."], warnings, time.perf_counter() - t0)

            if progress_callback:
                progress_callback("Validating Phase 4.1-4.6 source manifests, audits, and fingerprints...")

            sources = validate_and_load_versioning_sources(
                acq_config=acq_config,
                insp_config=insp_config,
                ver_config=ver_config,
                acq_result=acq_result,
            )
            warnings.extend(sources.warnings)
            if not sources.valid:
                return self._failed(acq_config, ver_config, list(sources.errors), warnings, time.perf_counter() - t0)

            if progress_callback:
                progress_callback("Resolving retention/exclusion lineage and integrating similarity groups...")

            eligibility = resolve_eligibility(
                samples_by_id=sources.samples_by_id,
                eligible_manifest_rows=sources.eligible_manifest_rows,
                excluded_manifest_rows=sources.excluded_manifest_rows,
                ver_config=ver_config,
            )
            groups = integrate_similarity_groups(
                retained_set=eligibility.retained_set,
                similarity_assignment_rows=sources.similarity_assignment_rows,
                similarity_group_rows=sources.similarity_group_rows,
                similarity_group_member_rows=sources.similarity_group_member_rows,
                accepted_edge_rows=sources.accepted_edge_rows,
                ver_config=ver_config,
            )
            clean_records, clean_cls_counts, clean_bin_counts, comparison_rows = build_clean_manifest(
                samples_by_id=sources.samples_by_id,
                eligibility=eligibility,
                groups=groups,
                ver_config=ver_config,
                manifest_fingerprint=sources.manifest_fingerprint,
                cleaning_policy_fingerprint=sources.cleaning_policy_fingerprint,
                grouping_fingerprint=sources.candidate_grouping_fingerprint,
            )
            exclusion_lineage = build_exclusion_lineage(
                eligibility=eligibility,
                target_dataset_version=ver_config.target_dataset_version,
            )

            validation = validate_dataset_version(
                acq_config=acq_config,
                ver_config=ver_config,
                samples_by_id=sources.samples_by_id,
                eligibility=eligibility,
                groups=groups,
                clean_records=clean_records,
                ssim_math_verified=sources.ssim_math_verified,
            )
            if not validation.passed:
                return self._failed(
                    acq_config, ver_config, list(validation.violations), warnings,
                    time.perf_counter() - t0, validation=validation,
                )

            source_fps = {
                "manifest_fingerprint": sources.manifest_fingerprint,
                "exact_audit_fingerprint": sources.exact_audit_fingerprint,
                "cleaning_policy_fingerprint": sources.cleaning_policy_fingerprint,
                "near_audit_fingerprint": sources.near_audit_fingerprint,
                "candidate_grouping_fingerprint": sources.candidate_grouping_fingerprint,
            }
            version_fp = compute_dataset_version_fingerprint(
                target_dataset_version=ver_config.target_dataset_version,
                source_dataset_version=ver_config.source_dataset_version,
                approved_grouping_policy_name=ver_config.approved_grouping_policy_name,
                manifest_fingerprint=sources.manifest_fingerprint,
                exact_audit_fingerprint=sources.exact_audit_fingerprint,
                cleaning_policy_fingerprint=sources.cleaning_policy_fingerprint,
                near_audit_fingerprint=sources.near_audit_fingerprint,
                candidate_grouping_fingerprint=sources.candidate_grouping_fingerprint,
                clean_records=clean_records,
                exclusion_lineage=exclusion_lineage,
                accepted_edge_rows=groups.accepted_edge_rows,
            )

            report_md = _build_version_report_md(
                ver_config=ver_config,
                comparison_rows=comparison_rows,
                clean_bin_counts=clean_bin_counts,
                groups_summary={
                    "total_groups": groups.total_groups,
                    "singleton_groups": groups.singleton_groups,
                    "multi_member_groups": groups.multi_member_groups,
                    "mixed_label_groups": groups.mixed_label_groups,
                    "accepted_edges": len(groups.accepted_edge_rows),
                },
                source_fps=source_fps,
                version_fingerprint=version_fp,
            )

            if progress_callback:
                progress_callback("Persisting clean_19972 artifacts and updating dataset version registry...")

            artifacts = persist_dataset_version_artifacts(
                ver_config=ver_config,
                clean_records=clean_records,
                clean_cls_counts=clean_cls_counts,
                clean_bin_counts=clean_bin_counts,
                comparison_rows=comparison_rows,
                exclusion_lineage=exclusion_lineage,
                groups=groups,
                validation=validation,
                source_fingerprints=source_fps,
                version_fingerprint=version_fp,
                version_report_md=report_md,
            )
            reg_path = register_dataset_version(
                ver_config=ver_config,
                version_fingerprint=version_fp,
                retained_count=len(clean_records),
                excluded_count=len(exclusion_lineage),
                total_original_count=len(sources.samples_original),
                similarity_groups_count=groups.total_groups,
                accepted_edges_count=len(groups.accepted_edge_rows),
                source_fingerprints=source_fps,
            )
            artifacts.append(reg_path)

            _, peak_bytes = tracemalloc.get_traced_memory()
            return DatasetVersionResult(
                dataset_name=acq_config.dataset_name,
                source_dataset_version=ver_config.source_dataset_version,
                target_dataset_version=ver_config.target_dataset_version,
                approved_grouping_policy_name=ver_config.approved_grouping_policy_name,
                total_original_samples=len(sources.samples_original),
                retained_samples=len(clean_records),
                excluded_samples=len(exclusion_lineage),
                similarity_groups_count=groups.total_groups,
                singleton_groups_count=groups.singleton_groups,
                multi_member_groups_count=groups.multi_member_groups,
                mixed_label_groups_count=groups.mixed_label_groups,
                accepted_edges_count=len(groups.accepted_edge_rows),
                class_distribution=clean_cls_counts,
                binary_distribution=clean_bin_counts,
                dataset_version_fingerprint=version_fp,
                config_fingerprint=ver_config.config_fingerprint,
                validation=validation,
                generated_artifacts=artifacts,
                output_dir=str(Path(ver_config.output_version_dir).resolve()),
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
        acq_config: DatasetAcquisitionConfig,
        ver_config: DatasetVersioningConfig,
        errors: List[str],
        warnings: List[str],
        runtime_sec: float,
        validation: Optional[DatasetVersionValidationResult] = None,
    ) -> DatasetVersionResult:
        _, peak_bytes = tracemalloc.get_traced_memory()
        if validation is None:
            validation = DatasetVersionValidationResult(
                ver_config.target_dataset_version, 0, 0, 0,
                False, False, False, False, False, False, False, False, False, False, False, False,
                False, errors,
            )
        return DatasetVersionResult(
            dataset_name=acq_config.dataset_name,
            source_dataset_version=ver_config.source_dataset_version,
            target_dataset_version=ver_config.target_dataset_version,
            approved_grouping_policy_name=ver_config.approved_grouping_policy_name,
            total_original_samples=0,
            retained_samples=0,
            excluded_samples=0,
            similarity_groups_count=0,
            singleton_groups_count=0,
            multi_member_groups_count=0,
            mixed_label_groups_count=0,
            accepted_edges_count=0,
            class_distribution={},
            binary_distribution={},
            dataset_version_fingerprint="",
            config_fingerprint=ver_config.config_fingerprint,
            validation=validation,
            generated_artifacts=[],
            output_dir=str(Path(ver_config.output_version_dir).resolve()),
            runtime_seconds=round(runtime_sec, 4),
            peak_memory_mb=round(peak_bytes / (1024 * 1024), 4),
            memory_measurement_method="tracemalloc.get_traced_memory",
            status="FAILED",
            errors=errors,
            warnings=warnings,
        )


def format_versioning_summary_console(result: DatasetVersionResult) -> str:
    """Format human-readable console summary for Phase 4.7 dataset versioning."""
    lines = [
        f"Phase 4.7 Dataset Versioning Status : {result.status}",
        f"Target / Source Version             : {result.target_dataset_version} <- {result.source_dataset_version}",
        f"Approved Grouping Policy            : {result.approved_grouping_policy_name}",
        f"Original / Retained / Excluded      : {result.total_original_samples} / {result.retained_samples} / {result.excluded_samples}",
        f"Similarity Groups (Sing / >1 / Mix) : {result.similarity_groups_count} ({result.singleton_groups_count} / {result.multi_member_groups_count} / {result.mixed_label_groups_count})",
        f"Accepted Similarity Edges           : {result.accepted_edges_count}",
        f"Validation Passed                   : {result.validation.passed}",
        f"Version Fingerprint (SHA-256)       : {result.dataset_version_fingerprint}",
        f"Output Directory                    : {result.output_dir}",
        f"Artifacts Written                   : {len(result.generated_artifacts)}",
        f"Runtime / Peak Traced Memory        : {result.runtime_seconds:.4f}s / {result.peak_memory_mb:.4f} MB",
    ]
    if result.errors:
        lines.append("Errors:")
        lines.extend(f"  - {e}" for e in result.errors)
    if result.warnings:
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in result.warnings)
    return "\n".join(lines)
