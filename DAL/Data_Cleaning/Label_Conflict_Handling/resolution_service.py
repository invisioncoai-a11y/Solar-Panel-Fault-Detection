"""Orchestration service and console formatter for Phase 4.5 Exact Duplicate Resolution."""

from dataclasses import asdict
from pathlib import Path
import time
import tracemalloc
from typing import Callable, Dict, List, Optional

from Contracts.dataset_contracts import (
    DatasetAcquisitionConfig,
    DatasetAcquisitionResult,
    DatasetInspectionConfig,
    DuplicateResolutionSummary,
    ExactDuplicateResolutionConfig,
    ExactDuplicateResolutionResult,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.ambiguity_registry import (
    build_ambiguous_annotations_registry,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.class_distribution_reconciler import (
    reconcile_class_distributions,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.cleaning_policy_validator import (
    validate_cleaning_policy,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.cross_binary_conflict_handler import (
    resolve_cross_binary_conflicts,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.cross_class_conflict_handler import (
    resolve_cross_class_conflicts,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.duplicate_audit_validator import (
    validate_and_load_exact_audit,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.exclusion_manifest_builder import (
    build_exclusions_summary_markdown,
    collect_exclusion_decisions,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.resolution_reporter import (
    persist_exact_resolution_artifacts,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.retention_decision_builder import (
    build_complete_retention_decisions,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.same_class_duplicate_resolver import (
    resolve_same_class_duplicates,
)
from Utilities.hashing import compute_canonical_json_sha256
from Visualization.visualization_core import VisualizationCore


class ExactDuplicateResolutionService:
    """Executes Phase 4.5 deterministic exact duplicate resolution and conflict quarantine."""

    def execute(
        self,
        acq_config: DatasetAcquisitionConfig,
        insp_config: DatasetInspectionConfig,
        res_config: ExactDuplicateResolutionConfig,
        acq_result: DatasetAcquisitionResult,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> ExactDuplicateResolutionResult:
        t0 = time.perf_counter()
        tracemalloc.start()
        try:
            errors: List[str] = []
            warnings: List[str] = list(acq_result.warnings)

            if not res_config.enabled:
                errors.append("Exact duplicate resolution is disabled in configuration.")
                return self._failed(acq_config, res_config, errors, warnings, time.perf_counter() - t0)

            if progress_callback:
                progress_callback("Validating Phase 4.2 manifest and Phase 4.4 exact duplicate audit...")

            audit_bundle = validate_and_load_exact_audit(
                acq_config=acq_config,
                insp_config=insp_config,
                res_config=res_config,
                acq_result=acq_result,
            )
            warnings.extend(audit_bundle.warnings)
            if not audit_bundle.valid:
                errors.extend(audit_bundle.errors)
                return self._failed(acq_config, res_config, errors, warnings, time.perf_counter() - t0)

            if progress_callback:
                progress_callback("Resolving Category A same-class groups and quarantining conflicts...")

            same_class_out = resolve_same_class_duplicates(
                unified_groups=audit_bundle.unified_groups,
                samples_by_id=audit_bundle.samples_by_id,
                res_config=res_config,
                verification_evidence_by_group=audit_bundle.verification_evidence_by_group,
            )
            cross_class_out = resolve_cross_class_conflicts(
                unified_groups=audit_bundle.unified_groups,
                samples_by_id=audit_bundle.samples_by_id,
                res_config=res_config,
                verification_evidence_by_group=audit_bundle.verification_evidence_by_group,
            )
            cross_binary_out = resolve_cross_binary_conflicts(
                unified_groups=audit_bundle.unified_groups,
                samples_by_id=audit_bundle.samples_by_id,
                res_config=res_config,
                verification_evidence_by_group=audit_bundle.verification_evidence_by_group,
            )

            ambiguous_records = build_ambiguous_annotations_registry(
                cross_class_groups=cross_class_out.conflict_groups,
                cross_binary_groups=cross_binary_out.conflict_groups,
                samples_by_id=audit_bundle.samples_by_id,
                verification_evidence_by_group=audit_bundle.verification_evidence_by_group,
            )

            manifest_fp = audit_bundle.manifest_validation.computed_manifest_fingerprint
            all_decisions, retained_decisions, excluded_decisions = build_complete_retention_decisions(
                samples=audit_bundle.samples,
                same_class_out=same_class_out,
                cross_class_out=cross_class_out,
                cross_binary_out=cross_binary_out,
                res_config=res_config,
                manifest_fingerprint=manifest_fp,
            )
            exclusion_decisions = collect_exclusion_decisions(
                same_class_out=same_class_out,
                cross_class_out=cross_class_out,
                cross_binary_out=cross_binary_out,
            )

            class_reconciliation, dist_summary = reconcile_class_distributions(
                all_decisions=all_decisions,
                unified_groups=audit_bundle.unified_groups,
                res_config=res_config,
            )

            policy_validation = validate_cleaning_policy(
                samples=audit_bundle.samples,
                samples_by_id=audit_bundle.samples_by_id,
                unified_groups=audit_bundle.unified_groups,
                selections=same_class_out.selections,
                all_decisions=all_decisions,
                retained_decisions=retained_decisions,
                excluded_decisions=excluded_decisions,
                ambiguous_records=ambiguous_records,
                class_reconciliation=class_reconciliation,
                summary=dist_summary,
            )

            if not policy_validation.passed:
                errors.extend(policy_validation.violations)
                return self._failed(
                    acq_config, res_config, errors, warnings, time.perf_counter() - t0,
                    summary=dist_summary,
                    class_reconciliation=class_reconciliation,
                    policy_validation=policy_validation,
                )

            # Deterministic timestamp-free canonical policy fingerprint
            policy_fingerprint = compute_canonical_json_sha256({
                "dataset_version": res_config.expected_dataset_version,
                "policy_version": res_config.policy_version,
                "original_manifest_fingerprint": manifest_fp,
                "duplicate_audit_fingerprint": audit_bundle.audit_fingerprint,
                "config_fingerprint": res_config.config_fingerprint,
                "retained_sample_ids": [d.original_sample_id for d in retained_decisions],
                "excluded_sample_ids_and_reasons": [
                    [e.original_sample_id, e.reason_code] for e in exclusion_decisions
                ],
                "ambiguous_sample_ids": [r.original_sample_id for r in ambiguous_records],
            })

            exclusions_md = build_exclusions_summary_markdown(
                res_config=res_config,
                summary=dist_summary,
                selections=same_class_out.selections,
                ambiguous_records=ambiguous_records,
                class_reconciliation=class_reconciliation,
                manifest_fingerprint=manifest_fp,
                audit_fingerprint=audit_bundle.audit_fingerprint,
                policy_fingerprint=policy_fingerprint,
            )

            viz_paths: List[str] = []
            if res_config.generate_visualizations:
                if progress_callback:
                    progress_callback("Generating decoupled Phase 4.5 resolution visualizations...")
                viz_dir = Path(res_config.output_decision_dir).resolve() / "visualizations"
                viz_core = VisualizationCore()
                viz_paths = viz_core.render_phase4_5_resolution_visualizations(
                    summary_dict=asdict(dist_summary),
                    class_reconciliation_rows=[asdict(c) for c in class_reconciliation],
                    selection_rows=[asdict(s) for s in same_class_out.selections],
                    ambiguous_rows=[asdict(a) for a in ambiguous_records],
                    out_dir=viz_dir,
                    dpi=int(res_config.visualization_settings.get("dpi", 150)),
                    style=str(res_config.visualization_settings.get("figure_style", "seaborn-v0_8-whitegrid")),
                )

            summary_payload = {
                "dataset_name": acq_config.dataset_name,
                "dataset_version": dist_summary.dataset_version,
                "policy_version": dist_summary.policy_version,
                "shared_benchmark_policy": res_config.shared_benchmark_policy,
                "original_manifest_fingerprint": manifest_fp,
                "duplicate_audit_fingerprint": audit_bundle.audit_fingerprint,
                "config_fingerprint": res_config.config_fingerprint,
                "policy_fingerprint": policy_fingerprint,
                "original_samples": dist_summary.original_samples,
                "exact_duplicate_groups_processed": dist_summary.exact_duplicate_groups_processed,
                "same_class_groups_resolved": dist_summary.same_class_groups_resolved,
                "cross_class_same_binary_quarantined": dist_summary.cross_class_same_binary_quarantined,
                "cross_class_cross_binary_quarantined": dist_summary.cross_class_cross_binary_quarantined,
                "unaffected_retained": dist_summary.unaffected_retained,
                "same_class_representatives_retained": dist_summary.same_class_representatives_retained,
                "redundant_exact_copies_excluded": dist_summary.redundant_exact_copies_excluded,
                "multiclass_conflict_samples_quarantined": dist_summary.multiclass_conflict_samples_quarantined,
                "binary_conflict_samples_quarantined": dist_summary.binary_conflict_samples_quarantined,
                "total_eligible_retained": dist_summary.total_eligible_retained,
                "total_excluded": dist_summary.total_excluded,
                "dataset_retention_percentage": dist_summary.dataset_retention_percentage,
                "remaining_verified_exact_duplicates": policy_validation.remaining_exact_duplicates_in_eligible,
                "policy_validation_passed": policy_validation.passed,
                "original_binary_distribution": dist_summary.original_binary_distribution,
                "eligible_binary_distribution": dist_summary.eligible_binary_distribution,
                "original_multiclass_imbalance_ratio": dist_summary.original_multiclass_imbalance_ratio,
                "eligible_multiclass_imbalance_ratio": dist_summary.eligible_multiclass_imbalance_ratio,
                "affected_classes_count": dist_summary.affected_classes_count,
            }

            if progress_callback:
                progress_callback("Persisting Phase 4.5 manifests and audit reports...")

            artifacts = persist_exact_resolution_artifacts(
                res_config=res_config,
                summary_payload=summary_payload,
                summary=dist_summary,
                selections=same_class_out.selections,
                all_decisions=all_decisions,
                retained_decisions=retained_decisions,
                exclusion_decisions=exclusion_decisions,
                ambiguous_records=ambiguous_records,
                class_reconciliation=class_reconciliation,
                policy_validation=policy_validation,
                unified_groups=audit_bundle.unified_groups,
                exclusions_md=exclusions_md,
                manifest_fingerprint=manifest_fp,
                audit_fingerprint=audit_bundle.audit_fingerprint,
                policy_fingerprint=policy_fingerprint,
                visualizations=viz_paths,
            )

            _, peak_bytes = tracemalloc.get_traced_memory()
            runtime_sec = round(time.perf_counter() - t0, 4)

            return ExactDuplicateResolutionResult(
                dataset_name=acq_config.dataset_name,
                dataset_version=res_config.expected_dataset_version,
                policy_version=res_config.policy_version,
                original_samples=dist_summary.original_samples,
                exact_duplicate_groups_processed=dist_summary.exact_duplicate_groups_processed,
                unaffected_retained=dist_summary.unaffected_retained,
                same_class_representatives_retained=dist_summary.same_class_representatives_retained,
                redundant_exact_copies_excluded=dist_summary.redundant_exact_copies_excluded,
                cross_class_conflict_quarantined=dist_summary.multiclass_conflict_samples_quarantined,
                cross_binary_conflict_quarantined=dist_summary.binary_conflict_samples_quarantined,
                total_eligible_retained=dist_summary.total_eligible_retained,
                total_excluded=dist_summary.total_excluded,
                remaining_verified_exact_duplicates=policy_validation.remaining_exact_duplicates_in_eligible,
                resolution_summary=dist_summary,
                class_reconciliation=class_reconciliation,
                policy_validation=policy_validation,
                generated_visualizations=viz_paths,
                generated_artifacts=artifacts,
                output_dir=str(Path(res_config.output_decision_dir).resolve()),
                policy_fingerprint=policy_fingerprint,
                config_fingerprint=res_config.config_fingerprint,
                runtime_seconds=runtime_sec,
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
        res_config: ExactDuplicateResolutionConfig,
        errors: List[str],
        warnings: List[str],
        runtime_sec: float,
        summary: Optional[DuplicateResolutionSummary] = None,
        class_reconciliation: Optional[List] = None,
        policy_validation=None,
    ) -> ExactDuplicateResolutionResult:
        _, peak_bytes = tracemalloc.get_traced_memory()
        return ExactDuplicateResolutionResult(
            dataset_name=acq_config.dataset_name,
            dataset_version=res_config.expected_dataset_version,
            policy_version=res_config.policy_version,
            original_samples=summary.original_samples if summary else 0,
            exact_duplicate_groups_processed=summary.exact_duplicate_groups_processed if summary else 0,
            unaffected_retained=summary.unaffected_retained if summary else 0,
            same_class_representatives_retained=summary.same_class_representatives_retained if summary else 0,
            redundant_exact_copies_excluded=summary.redundant_exact_copies_excluded if summary else 0,
            cross_class_conflict_quarantined=summary.multiclass_conflict_samples_quarantined if summary else 0,
            cross_binary_conflict_quarantined=summary.binary_conflict_samples_quarantined if summary else 0,
            total_eligible_retained=summary.total_eligible_retained if summary else 0,
            total_excluded=summary.total_excluded if summary else 0,
            remaining_verified_exact_duplicates=(
                policy_validation.remaining_exact_duplicates_in_eligible if policy_validation else -1
            ),
            resolution_summary=summary,
            class_reconciliation=class_reconciliation or [],
            policy_validation=policy_validation,
            generated_visualizations=[],
            generated_artifacts=[],
            output_dir=str(Path(res_config.output_decision_dir).resolve()),
            policy_fingerprint="",
            config_fingerprint=res_config.config_fingerprint,
            runtime_seconds=round(runtime_sec, 4),
            peak_memory_mb=round(peak_bytes / (1024 * 1024), 4),
            memory_measurement_method="tracemalloc.get_traced_memory",
            status="FAILED",
            errors=errors,
            warnings=warnings,
        )


def format_resolution_summary_console(result: ExactDuplicateResolutionResult) -> str:
    """Format concise human-readable console report for Phase 4.5 exact duplicate resolution."""
    lines = [
        f"Phase 4.5 Exact Duplicate Resolution Status : {result.status}",
        f"Dataset Version                             : {result.dataset_version}",
        f"Policy Version                              : {result.policy_version}",
        f"Original Samples                            : {result.original_samples}",
        f"Exact Duplicate Groups Processed            : {result.exact_duplicate_groups_processed}",
        f"Unaffected Retained                         : {result.unaffected_retained}",
        f"Same-Class Representatives Retained         : {result.same_class_representatives_retained}",
        f"Redundant Exact Copies Excluded             : {result.redundant_exact_copies_excluded}",
        f"Multiclass Conflict Samples Quarantined     : {result.cross_class_conflict_quarantined}",
        f"Binary Conflict Samples Quarantined         : {result.cross_binary_conflict_quarantined}",
        f"Total Eligible Samples Retained             : {result.total_eligible_retained}",
        f"Total Excluded                              : {result.total_excluded}",
        f"Remaining Verified Exact Duplicates         : {result.remaining_verified_exact_duplicates}",
        f"Policy Fingerprint (SHA-256)                : {result.policy_fingerprint}",
        f"Output Directory                            : {result.output_dir}",
        f"Artifacts Written                           : {len(result.generated_artifacts)}",
        f"Visualizations Generated                    : {len(result.generated_visualizations)}",
        f"Runtime / Peak Traced Memory                : {result.runtime_seconds:.4f}s / {result.peak_memory_mb:.4f} MB",
    ]
    if result.errors:
        lines.append("Errors:")
        lines.extend(f"  - {e}" for e in result.errors)
    if result.warnings:
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in result.warnings)
    return "\n".join(lines)
