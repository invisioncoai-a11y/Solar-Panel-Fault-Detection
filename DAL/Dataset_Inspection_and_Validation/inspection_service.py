"""Phase 4.3 Dataset Inspection, Statistical Quality Assessment & EDA orchestrator."""

from pathlib import Path
import time
import tracemalloc
from typing import Callable, Dict, List, Optional

from Contracts.dataset_contracts import (
    DatasetAcquisitionConfig,
    DatasetAcquisitionResult,
    DatasetInspectionConfig,
    DatasetInspectionResult,
    ImageQualityRecord,
    ImageStatisticsRecord,
)
from DAL.Dataset_Inspection_and_Validation.annotation_quality_inspector import (
    inspect_annotation_quality,
)
from DAL.Dataset_Inspection_and_Validation.class_distribution_analyzer import (
    analyze_class_distribution,
)
from DAL.Dataset_Inspection_and_Validation.class_imbalance_analyzer import (
    analyze_class_imbalance,
)
from DAL.Dataset_Inspection_and_Validation.dataset_ordering_inspector import (
    inspect_dataset_ordering,
)
from DAL.Dataset_Inspection_and_Validation.dataset_quality_reporter import (
    persist_inspection_artifacts,
)
from DAL.Dataset_Inspection_and_Validation.dataset_structure_inspector import (
    inspect_dataset_structure,
)
from DAL.Dataset_Inspection_and_Validation.image_quality_inspector import (
    assess_image_quality,
)
from DAL.Dataset_Inspection_and_Validation.manifest_validator import (
    validate_and_load_manifest,
)
from DAL.Dataset_Inspection_and_Validation.pixel_statistics_inspector import (
    PixelStatisticsAccumulator,
    compute_image_pixel_statistics,
)
from DAL.Dataset_Inspection_and_Validation.quality_issue_registry import (
    build_quality_issue_registry,
)
from DAL.Dataset_Inspection_and_Validation.spatial_intensity_analyzer import (
    SpatialIntensityAccumulator,
)
from DAL.Dataset_Loading.image_loader import load_native_image
from Utilities.hashing import compute_canonical_json_sha256
from Visualization.visualization_core import VisualizationCore


class DatasetInspectionOrchestrationService:
    """Executes Phase 4.3 non-destructive dataset validation, EDA statistics, and plots."""

    def execute(
        self,
        acq_config: DatasetAcquisitionConfig,
        insp_config: DatasetInspectionConfig,
        acq_result: DatasetAcquisitionResult,
        expected_class_counts: Dict[str, int],
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> DatasetInspectionResult:
        t0 = time.perf_counter()
        tracemalloc.start()
        try:
            errors: List[str] = []
            warnings: List[str] = list(acq_result.warnings)

            if not insp_config.enabled:
                errors.append("Dataset inspection is disabled in configuration.")
                return self._failed(acq_config, insp_config, errors, warnings, time.perf_counter() - t0)

            if acq_result.dataset_availability_status != "AVAILABLE_AND_VERIFIED":
                errors.extend(acq_result.errors or ["Phase 4.1 acquisition prerequisite failed."])
                return self._failed(acq_config, insp_config, errors, warnings, time.perf_counter() - t0)

            bundle = validate_and_load_manifest(acq_config=acq_config, insp_config=insp_config)
            manifest_val = bundle.validation
            warnings.extend(manifest_val.warnings)
            if insp_config.strict_integrity_verification and not manifest_val.valid:
                errors.extend(manifest_val.errors)
                return self._failed(acq_config, insp_config, errors, warnings, time.perf_counter() - t0)

            samples = bundle.samples
            structure_summary = inspect_dataset_structure(samples)
            annotation_audit = inspect_annotation_quality(samples, acq_config)
            class_dist = analyze_class_distribution(samples, expected_class_counts)
            imbalance_analysis = analyze_class_imbalance(class_dist)
            ordering_analysis = (
                inspect_dataset_ordering(samples) if insp_config.compute_ordering_analysis else {}
            )

            ext_root = Path(acq_config.extracted_dataset_path).resolve()
            pix_accum = PixelStatisticsAccumulator(insp_config.percentiles)
            spatial_accum = (
                SpatialIntensityAccumulator(acq_config.expected_height, acq_config.expected_width)
                if insp_config.compute_spatial_statistics
                else None
            )

            quality_records: List[ImageQualityRecord] = []
            stat_records: List[ImageStatisticsRecord] = []
            total = len(samples)
            interval = insp_config.progress_log_interval

            for idx, s in enumerate(samples, start=1):
                img_path = (ext_root / s.relative_image_path).resolve()
                load_res = load_native_image(img_path)
                stat_rec = compute_image_pixel_statistics(
                    arr=load_res.array,
                    sample_id=s.sample_id,
                    original_image_id=s.original_image_id,
                    original_class_name=s.original_class_name,
                    binary_label_id=s.binary_label_id,
                    percentiles=insp_config.percentiles,
                )
                qual_rec = assess_image_quality(
                    sample_id=s.sample_id,
                    original_image_id=s.original_image_id,
                    original_class_name=s.original_class_name,
                    file_size_bytes=s.file_size_bytes,
                    load_result=load_res,
                    stats=stat_rec,
                    thresholds=insp_config.quality_thresholds,
                )
                if load_res.decoded_ok and load_res.array is not None:
                    pix_accum.update(load_res.array, stat_rec)
                    if spatial_accum is not None:
                        spatial_accum.update(load_res.array, s.original_class_name)

                quality_records.append(qual_rec)
                stat_records.append(stat_rec)
                if progress_callback is not None and (idx % interval == 0 or idx == total):
                    progress_callback(idx, total)

            stats_summary = pix_accum.finalize()
            spatial_results = spatial_accum.finalize() if spatial_accum is not None else {}

            quality_issues = build_quality_issue_registry(
                acq_config=acq_config,
                insp_config=insp_config,
                manifest_validation=manifest_val,
                annotation_audit=annotation_audit,
                quality_records=quality_records,
                ordering_analysis=ordering_analysis,
                imbalance_analysis=imbalance_analysis,
            )

            confirmed_struct_errors = sum(
                1 for i in quality_issues if i.severity in ("critical", "error")
            )
            img_warn_cnt = sum(1 for i in quality_issues if i.issue_category == "image_quality_warning")
            stat_warn_cnt = sum(1 for i in quality_issues if i.issue_category == "statistical_outlier_candidate")

            spatial_summary_clean = {
                "global_spatial_summary": spatial_results.get("global_spatial_summary", {}),
                "per_class_spatial_summary": spatial_results.get("per_class_spatial_summary", {}),
            }

            inspection_fp = compute_canonical_json_sha256({
                "dataset_version": insp_config.expected_dataset_version,
                "manifest_fingerprint": manifest_val.computed_manifest_fingerprint,
                "config_fingerprint": insp_config.config_fingerprint,
                "pooled_dataset_pixels": stats_summary.get("pooled_dataset_pixels", {}),
                "imbalance": imbalance_analysis,
                "confirmed_structural_errors": confirmed_struct_errors,
            })

            summary_payload = {
                "dataset_name": acq_config.dataset_name,
                "dataset_version": insp_config.expected_dataset_version,
                "inspected_samples": total,
                "valid_images": structure_summary.get("image_count", 0),
                "valid_annotations": annotation_audit.get("valid_annotation_count", 0),
                "confirmed_structural_errors": confirmed_struct_errors,
                "image_quality_warning_count": img_warn_cnt,
                "statistical_warning_count": stat_warn_cnt,
                "total_quality_issues": len(quality_issues),
                "manifest_fingerprint": manifest_val.computed_manifest_fingerprint,
                "inspection_fingerprint": inspection_fp,
                "config_fingerprint": insp_config.config_fingerprint,
            }

            # Persist tabular & JSON/NPZ outputs first so VisualizationCore reads immutable artifacts
            artifacts_pre = persist_inspection_artifacts(
                insp_config=insp_config,
                manifest_validation=manifest_val,
                structure_summary=structure_summary,
                annotation_audit=annotation_audit,
                quality_records=quality_records,
                stat_records=stat_records,
                stats_summary=stats_summary,
                class_distribution=class_dist,
                imbalance_analysis=imbalance_analysis,
                spatial_results=spatial_results,
                ordering_analysis=ordering_analysis,
                quality_issues=quality_issues,
                inspection_fingerprint=inspection_fp,
                visualizations=[],
                inspection_summary_payload=summary_payload,
            )

            viz_files: List[str] = []
            if insp_config.generate_eda_visualizations:
                viz_files = VisualizationCore().render_phase4_3_eda_visualizations(
                    inspection_dir=Path(insp_config.inspection_output_dir),
                    manifest_csv=Path(insp_config.manifest_dir) / "dataset_manifest.csv",
                    extracted_root=ext_root,
                    random_seed=insp_config.random_seed,
                    viz_settings=insp_config.visualization_settings,
                )
                # Update consolidated MD report & summary with visualization count cleanly
                summary_payload["generated_visualizations_count"] = len(viz_files)
                persist_inspection_artifacts(
                    insp_config=insp_config,
                    manifest_validation=manifest_val,
                    structure_summary=structure_summary,
                    annotation_audit=annotation_audit,
                    quality_records=quality_records,
                    stat_records=stat_records,
                    stats_summary=stats_summary,
                    class_distribution=class_dist,
                    imbalance_analysis=imbalance_analysis,
                    spatial_results=spatial_results,
                    ordering_analysis=ordering_analysis,
                    quality_issues=quality_issues,
                    inspection_fingerprint=inspection_fp,
                    visualizations=viz_files,
                    inspection_summary_payload=summary_payload,
                )

            elapsed = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            status = "COMPLETED_AND_VERIFIED" if (not errors and confirmed_struct_errors == 0) else "COMPLETED_WITH_ERRORS"

            return DatasetInspectionResult(
                dataset_name=acq_config.dataset_name,
                dataset_version=insp_config.expected_dataset_version,
                inspected_samples=total,
                valid_images=int(structure_summary.get("image_count", 0)),
                valid_annotations=int(annotation_audit.get("valid_annotation_count", 0)),
                confirmed_structural_errors=confirmed_struct_errors,
                image_quality_warning_count=img_warn_cnt,
                statistical_warning_count=stat_warn_cnt,
                total_quality_issues=len(quality_issues),
                dataset_level_statistics={
                    "structure": structure_summary,
                    "pooled_pixels": stats_summary.get("pooled_dataset_pixels", {}),
                    "per_image": stats_summary.get("per_image_distributions", {}),
                    "normal_vs_anomaly": stats_summary.get("normal_vs_anomaly", {}),
                },
                class_distribution=class_dist,
                imbalance_analysis=imbalance_analysis,
                ordering_analysis=ordering_analysis,
                spatial_summary=spatial_summary_clean,
                generated_visualizations=viz_files,
                generated_artifacts=artifacts_pre,
                inspection_output_dir=insp_config.inspection_output_dir,
                inspection_fingerprint=inspection_fp,
                config_fingerprint=insp_config.config_fingerprint,
                runtime_seconds=round(elapsed, 4),
                peak_memory_mb=round(peak / (1024.0 * 1024.0), 4),
                memory_measurement_method="tracemalloc.get_traced_memory()[1]",
                status=status,
                errors=errors,
                warnings=warnings,
            )
        finally:
            tracemalloc.stop()

    @staticmethod
    def _failed(
        acq_config: DatasetAcquisitionConfig,
        insp_config: DatasetInspectionConfig,
        errors: List[str],
        warnings: List[str],
        elapsed: float,
    ) -> DatasetInspectionResult:
        _, peak = tracemalloc.get_traced_memory()
        return DatasetInspectionResult(
            dataset_name=acq_config.dataset_name,
            dataset_version=insp_config.expected_dataset_version,
            inspected_samples=0,
            valid_images=0,
            valid_annotations=0,
            confirmed_structural_errors=len(errors),
            image_quality_warning_count=0,
            statistical_warning_count=0,
            total_quality_issues=len(errors),
            dataset_level_statistics={},
            class_distribution=[],
            imbalance_analysis={},
            ordering_analysis={},
            spatial_summary={},
            generated_visualizations=[],
            generated_artifacts=[],
            inspection_output_dir=insp_config.inspection_output_dir,
            inspection_fingerprint="",
            config_fingerprint=insp_config.config_fingerprint,
            runtime_seconds=round(elapsed, 4),
            peak_memory_mb=round(peak / (1024.0 * 1024.0), 4),
            memory_measurement_method="tracemalloc.get_traced_memory()[1]",
            status="FAILED",
            errors=errors,
            warnings=warnings,
        )


def format_inspection_summary(result: DatasetInspectionResult) -> str:
    """Format DatasetInspectionResult into a concise CLI summary."""
    pooled = result.dataset_level_statistics.get("pooled_pixels", {})
    lines = [
        "=== Phase 4.3 Dataset Inspection & EDA Summary ===",
        f"Dataset Name               : {result.dataset_name} ({result.dataset_version})",
        f"Status                     : {result.status}",
        f"Inspected Samples          : {result.inspected_samples}",
        f"Valid Images / Annotations : {result.valid_images} / {result.valid_annotations}",
        f"Structural Errors          : {result.confirmed_structural_errors}",
        f"Quality Warnings / Issues  : {result.image_quality_warning_count} qual / {result.statistical_warning_count} stat / {result.total_quality_issues} total",
        f"Pooled Intensity (DN 0-255): mean={pooled.get('mean', 0)} std={pooled.get('std', 0)} entropy={pooled.get('entropy_bits', 0)} bits",
        f"Multiclass Imbalance Ratio : {result.imbalance_analysis.get('multiclass_imbalance_ratio', 0)}:1",
        f"ID Block Leakage Risk      : {result.ordering_analysis.get('sequential_order_label_leakage_risk', False)}",
        f"Output Directory           : {result.inspection_output_dir}",
        f"Artifacts / Visualizations : {len(result.generated_artifacts)} artifacts, {len(result.generated_visualizations)} plots",
        f"Inspection Fingerprint     : {result.inspection_fingerprint}",
        f"Runtime / Peak Memory      : {result.runtime_seconds:.3f} s / {result.peak_memory_mb:.2f} MB ({result.memory_measurement_method})",
        f"Errors ({len(result.errors)})                 : {result.errors or 'None'}",
    ]
    return "\n".join(lines)
