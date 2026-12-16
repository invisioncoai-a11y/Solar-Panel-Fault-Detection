"""Orchestration service and console summary formatter for Phase 4.4 Exact Duplicate Detection."""

from dataclasses import replace
from pathlib import Path
import time
import tracemalloc
from typing import Callable, Dict, List, Optional

from Contracts.dataset_contracts import (
    DatasetAcquisitionConfig,
    DatasetAcquisitionResult,
    DatasetInspectionConfig,
    DuplicateDistributionSummary,
    ExactDuplicateAuditResult,
    ExactDuplicateDetectionConfig,
)
from DAL.Data_Cleaning.Exact_Duplicate_Detection.binary_duplicate_detector import (
    detect_binary_duplicate_candidates,
)
from DAL.Data_Cleaning.Exact_Duplicate_Detection.duplicate_group_builder import (
    build_unified_duplicate_groups,
)
from DAL.Data_Cleaning.Exact_Duplicate_Detection.duplicate_label_analyzer import (
    analyze_labels_and_distributions,
)
from DAL.Data_Cleaning.Exact_Duplicate_Detection.duplicate_policy_preview import (
    build_policy_preview,
)
from DAL.Data_Cleaning.Exact_Duplicate_Detection.duplicate_reporter import (
    persist_exact_duplicate_artifacts,
)
from DAL.Data_Cleaning.Exact_Duplicate_Detection.duplicate_risk_analyzer import (
    build_duplicate_leakage_risk_markdown,
)
from DAL.Data_Cleaning.Exact_Duplicate_Detection.exact_match_verifier import (
    verify_all_candidate_groups,
)
from DAL.Data_Cleaning.Exact_Duplicate_Detection.pixel_duplicate_detector import (
    detect_pixel_duplicate_candidates,
)
from DAL.Dataset_Inspection_and_Validation.manifest_validator import (
    validate_and_load_manifest,
)
from Utilities.hashing import compute_canonical_json_sha256
from Visualization.visualization_core import VisualizationCore


class ExactDuplicateAuditService:
    """Executes Phase 4.4 non-destructive exact duplicate detection and auditing."""

    def execute(
        self,
        acq_config: DatasetAcquisitionConfig,
        insp_config: DatasetInspectionConfig,
        dup_config: ExactDuplicateDetectionConfig,
        acq_result: DatasetAcquisitionResult,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> ExactDuplicateAuditResult:
        t0 = time.perf_counter()
        tracemalloc.start()
        try:
            errors: List[str] = []
            warnings: List[str] = list(acq_result.warnings)

            if not dup_config.enabled:
                errors.append("Exact duplicate detection is disabled in configuration.")
                return self._failed(acq_config, dup_config, errors, warnings, time.perf_counter() - t0)

            if acq_result.dataset_availability_status != "AVAILABLE_AND_VERIFIED":
                errors.extend(acq_result.errors or ["Phase 4.1 acquisition prerequisite failed."])
                return self._failed(acq_config, dup_config, errors, warnings, time.perf_counter() - t0)

            # Reuse Phase 4.3 manifest validator without regenerating manifest
            manifest_insp_cfg = replace(insp_config, manifest_dir=dup_config.input_manifest_dir)
            bundle = validate_and_load_manifest(acq_config=acq_config, insp_config=manifest_insp_cfg)
            manifest_val = bundle.validation
            warnings.extend(manifest_val.warnings)
            if dup_config.strict_integrity_verification and not manifest_val.valid:
                errors.extend(manifest_val.errors)
                return self._failed(acq_config, dup_config, errors, warnings, time.perf_counter() - t0)

            samples = bundle.samples
            samples_by_id = {s.sample_id: s for s in samples}
            ext_root = Path(acq_config.extracted_dataset_path).resolve()

            # Verify valid hashes exist on all loaded records
            bad_hashes = [s.sample_id for s in samples if len(s.file_sha256) != 64 or len(s.pixel_sha256) != 64]
            if bad_hashes:
                errors.append(f"{len(bad_hashes)} manifest samples have missing or malformed SHA-256 hashes.")
                return self._failed(acq_config, dup_config, errors, warnings, time.perf_counter() - t0)

            if progress_callback:
                progress_callback("Detecting binary and decoded pixel duplicate candidates...")

            binary_groups, bin_members, unique_file_hashes = (
                detect_binary_duplicate_candidates(samples)
                if dup_config.enable_binary_hash_grouping
                else ([], {}, len({s.file_sha256 for s in samples}))
            )
            pixel_groups, pix_members, unique_pixel_hashes = (
                detect_pixel_duplicate_candidates(samples)
                if dup_config.enable_pixel_hash_grouping
                else ([], {}, len({s.pixel_sha256 for s in samples}))
            )

            if progress_callback:
                progress_callback(
                    f"Verifying {len(binary_groups)} binary & {len(pixel_groups)} pixel candidate groups byte-for-byte..."
                )

            ver_results, ver_by_gid = verify_all_candidate_groups(
                binary_members=bin_members,
                pixel_members=pix_members,
                extracted_root=ext_root,
                verify_bytes=dup_config.verify_exact_bytes,
                verify_pixels=dup_config.verify_exact_pixels,
            )

            failed_verifications = [v for v in ver_results if not v.passed]
            if failed_verifications:
                for fv in failed_verifications:
                    errors.append(
                        f"CRITICAL: Candidate group {fv.candidate_group_id} ({fv.candidate_type}) "
                        f"failed exact match verification: {fv.failure_reason}"
                    )
                return self._failed(
                    acq_config, dup_config, errors, warnings, time.perf_counter() - t0,
                    ver_failures=len(failed_verifications),
                    unique_f=unique_file_hashes,
                    unique_p=unique_pixel_hashes,
                )

            # Stamp VERIFIED status onto candidate groups
            verified_bin_groups = [
                replace(bg, verification_status="VERIFIED" if bg.group_id in ver_by_gid else "HASH_ONLY")
                for bg in binary_groups
            ]
            verified_pix_groups = [
                replace(pg, verification_status="VERIFIED" if pg.group_id in ver_by_gid else "HASH_ONLY")
                for pg in pixel_groups
            ]

            unified_groups, duplicate_pairs = build_unified_duplicate_groups(
                samples_by_id=samples_by_id,
                binary_groups=verified_bin_groups,
                pixel_groups=verified_pix_groups,
                verification_by_gid=ver_by_gid,
            )

            multiclass_conflicts, binary_conflicts, dist_summary = analyze_labels_and_distributions(
                samples=samples,
                binary_groups=verified_bin_groups,
                pixel_groups=verified_pix_groups,
                unified_groups=unified_groups,
                duplicate_pairs=duplicate_pairs,
                unique_file_hashes=unique_file_hashes,
                unique_pixel_hashes=unique_pixel_hashes,
            )

            leakage_md = build_duplicate_leakage_risk_markdown(
                dataset_version=dup_config.expected_dataset_version,
                summary=dist_summary,
                multiclass_conflicts=multiclass_conflicts,
                binary_conflicts=binary_conflicts,
            )
            policy_previews, policy_summary = build_policy_preview(
                total_samples=len(samples),
                unified_groups=unified_groups,
                samples_by_id=samples_by_id,
            )

            hyp_shared = int(policy_summary["shared_multiclass_binary_policy"]["hypothetical_remaining_count"])
            hyp_bin_alt = int(policy_summary["binary_specific_alternative_policy"]["hypothetical_remaining_count"])

            audit_fp = compute_canonical_json_sha256({
                "dataset_version": dup_config.expected_dataset_version,
                "manifest_fingerprint": manifest_val.computed_manifest_fingerprint,
                "config_fingerprint": dup_config.config_fingerprint,
                "unified_group_ids": [u.unified_group_id for u in unified_groups],
                "exact_pairs": dist_summary.exact_duplicate_pairs_count,
                "hypothetical_shared": hyp_shared,
            })

            summary_payload = {
                "dataset_name": acq_config.dataset_name,
                "dataset_version": dup_config.expected_dataset_version,
                "manifest_fingerprint": manifest_val.computed_manifest_fingerprint,
                "audit_fingerprint": audit_fp,
                "config_fingerprint": dup_config.config_fingerprint,
                "total_samples": dist_summary.total_samples,
                "unique_file_hashes": dist_summary.unique_file_hashes,
                "unique_pixel_hashes": dist_summary.unique_pixel_hashes,
                "binary_duplicate_groups": dist_summary.binary_duplicate_group_count,
                "pixel_duplicate_groups": dist_summary.pixel_duplicate_group_count,
                "unified_exact_duplicate_groups": dist_summary.unified_exact_duplicate_group_count,
                "images_involved_in_duplicates": dist_summary.images_involved_in_duplicates,
                "exact_duplicate_pairs": dist_summary.exact_duplicate_pairs_count,
                "excess_duplicate_copies": dist_summary.excess_duplicate_copies_count,
                "hypothetical_unique_after_dedup": dist_summary.hypothetical_unique_after_dedup,
                "same_class_groups": dist_summary.same_class_group_count,
                "cross_class_same_binary_groups": dist_summary.cross_class_same_binary_group_count,
                "cross_class_cross_binary_groups": dist_summary.cross_class_cross_binary_group_count,
                "cross_class_total_groups": dist_summary.cross_class_total_group_count,
                "affected_classes_count": dist_summary.affected_classes_count,
                "group_size_distribution": dist_summary.group_size_distribution,
                "largest_group_size": dist_summary.largest_group_size,
                "verification_failures": 0,
                "hypothetical_cleaned_count_shared": hyp_shared,
                "hypothetical_cleaned_count_binary_alt": hyp_bin_alt,
            }

            artifacts = persist_exact_duplicate_artifacts(
                dup_config=dup_config,
                binary_groups=verified_bin_groups,
                pixel_groups=verified_pix_groups,
                unified_groups=unified_groups,
                duplicate_pairs=duplicate_pairs,
                samples_by_id=samples_by_id,
                multiclass_conflicts=multiclass_conflicts,
                binary_conflicts=binary_conflicts,
                verification_results=ver_results,
                distribution_summary=dist_summary,
                policy_previews=policy_previews,
                policy_summary=policy_summary,
                leakage_risk_md=leakage_md,
                summary_json_payload=summary_payload,
                audit_fingerprint=audit_fp,
                visualizations=[],
            )

            viz_files: List[str] = []
            if dup_config.generate_visualizations:
                viz_files = VisualizationCore().render_phase4_4_duplicate_visualizations(
                    audit_dir=Path(dup_config.output_report_dir),
                    extracted_root=ext_root,
                    viz_settings=dup_config.visualization_settings,
                )
                summary_payload["generated_visualizations_count"] = len(viz_files)
                artifacts = persist_exact_duplicate_artifacts(
                    dup_config=dup_config,
                    binary_groups=verified_bin_groups,
                    pixel_groups=verified_pix_groups,
                    unified_groups=unified_groups,
                    duplicate_pairs=duplicate_pairs,
                    samples_by_id=samples_by_id,
                    multiclass_conflicts=multiclass_conflicts,
                    binary_conflicts=binary_conflicts,
                    verification_results=ver_results,
                    distribution_summary=dist_summary,
                    policy_previews=policy_previews,
                    policy_summary=policy_summary,
                    leakage_risk_md=leakage_md,
                    summary_json_payload=summary_payload,
                    audit_fingerprint=audit_fp,
                    visualizations=viz_files,
                )

            elapsed = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            return ExactDuplicateAuditResult(
                dataset_name=acq_config.dataset_name,
                dataset_version=dup_config.expected_dataset_version,
                total_samples=dist_summary.total_samples,
                unique_file_hashes=dist_summary.unique_file_hashes,
                unique_pixel_hashes=dist_summary.unique_pixel_hashes,
                binary_duplicate_groups=dist_summary.binary_duplicate_group_count,
                pixel_duplicate_groups=dist_summary.pixel_duplicate_group_count,
                unified_duplicate_groups=dist_summary.unified_exact_duplicate_group_count,
                images_involved=dist_summary.images_involved_in_duplicates,
                exact_duplicate_pairs=dist_summary.exact_duplicate_pairs_count,
                excess_copies=dist_summary.excess_duplicate_copies_count,
                same_class_groups=dist_summary.same_class_group_count,
                cross_class_groups=dist_summary.cross_class_total_group_count,
                cross_binary_groups=dist_summary.cross_class_cross_binary_group_count,
                verification_failures=0,
                hypothetical_cleaned_count_shared=hyp_shared,
                hypothetical_cleaned_count_binary_alt=hyp_bin_alt,
                distribution_summary=dist_summary,
                generated_visualizations=viz_files,
                generated_artifacts=artifacts,
                output_dir=dup_config.output_report_dir,
                audit_fingerprint=audit_fp,
                config_fingerprint=dup_config.config_fingerprint,
                runtime_seconds=round(elapsed, 4),
                peak_memory_mb=round(peak / (1024.0 * 1024.0), 4),
                memory_measurement_method="tracemalloc.get_traced_memory()[1]",
                status="COMPLETED_AND_VERIFIED",
                errors=errors,
                warnings=warnings,
            )
        finally:
            tracemalloc.stop()

    @staticmethod
    def _failed(
        acq_config: DatasetAcquisitionConfig,
        dup_config: ExactDuplicateDetectionConfig,
        errors: List[str],
        warnings: List[str],
        elapsed: float,
        ver_failures: int = 0,
        unique_f: int = 0,
        unique_p: int = 0,
    ) -> ExactDuplicateAuditResult:
        _, peak = tracemalloc.get_traced_memory()
        empty_dist = DuplicateDistributionSummary(
            0, unique_f, unique_p, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, {}, 0, 0, 0, [], []
        )
        return ExactDuplicateAuditResult(
            dataset_name=acq_config.dataset_name,
            dataset_version=dup_config.expected_dataset_version,
            total_samples=0,
            unique_file_hashes=unique_f,
            unique_pixel_hashes=unique_p,
            binary_duplicate_groups=0,
            pixel_duplicate_groups=0,
            unified_duplicate_groups=0,
            images_involved=0,
            exact_duplicate_pairs=0,
            excess_copies=0,
            same_class_groups=0,
            cross_class_groups=0,
            cross_binary_groups=0,
            verification_failures=ver_failures,
            hypothetical_cleaned_count_shared=0,
            hypothetical_cleaned_count_binary_alt=0,
            distribution_summary=empty_dist,
            generated_visualizations=[],
            generated_artifacts=[],
            output_dir=dup_config.output_report_dir,
            audit_fingerprint="",
            config_fingerprint=dup_config.config_fingerprint,
            runtime_seconds=round(elapsed, 4),
            peak_memory_mb=round(peak / (1024.0 * 1024.0), 4),
            memory_measurement_method="tracemalloc.get_traced_memory()[1]",
            status="FAILED",
            errors=errors,
            warnings=warnings,
        )


def format_exact_duplicate_summary(result: ExactDuplicateAuditResult) -> str:
    """Format ExactDuplicateAuditResult into a clean CLI report."""
    lines = [
        "=== Phase 4.4 Exact Duplicate Detection & Audit Summary ===",
        f"Dataset Version                : {result.dataset_version}",
        f"Status                         : {result.status}",
        f"Verified Sample Count          : {result.total_samples}",
        f"Unique Hashes (File / Pixel)   : {result.unique_file_hashes} / {result.unique_pixel_hashes}",
        f"Binary / Pixel / Unified Groups: {result.binary_duplicate_groups} / {result.pixel_duplicate_groups} / {result.unified_duplicate_groups}",
        f"Images / Pairs / Excess Copies : {result.images_involved} / {result.exact_duplicate_pairs} / {result.excess_copies}",
        f"Same / Cross-Class / Cross-Bin : {result.same_class_groups} / {result.cross_class_groups} / {result.cross_binary_groups}",
        f"Verification Failures          : {result.verification_failures}",
        f"Proposed Clean Count (Shared)  : {result.hypothetical_cleaned_count_shared} (Binary Alt: {result.hypothetical_cleaned_count_binary_alt})",
        f"Output Directory               : {result.output_dir}",
        f"Artifacts / Visualizations     : {len(result.generated_artifacts)} artifacts, {len(result.generated_visualizations)} plots",
        f"Audit Fingerprint              : {result.audit_fingerprint}",
        f"Runtime / Peak Memory          : {result.runtime_seconds:.3f} s / {result.peak_memory_mb:.2f} MB ({result.memory_measurement_method})",
        f"Warnings ({len(result.warnings)})                 : {result.warnings or 'None'}",
        f"Errors ({len(result.errors)})                   : {result.errors or 'None'}",
    ]
    return "\n".join(lines)
