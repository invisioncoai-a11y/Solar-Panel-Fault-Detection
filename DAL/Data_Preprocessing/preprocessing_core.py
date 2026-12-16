"""PreprocessingCore orchestrator and CLI summary formatter for Phase 5.1."""

from pathlib import Path
import time
import tracemalloc
from typing import Callable, List, Optional

from Contracts.dataset_contracts import DatasetAcquisitionConfig
from Contracts.feature_contracts import (
    NormalizationComparisonResult,
    NormalizationConfig,
    PreprocessingConfig,
    PreprocessingResult,
)
from DAL.Data_Preprocessing.Normalization.normalization_service import NormalizationService
from DAL.Data_Preprocessing.Pipeline_Management.fit_scope_guard import FitScopeGuard
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import PartitionAwareLoader
from DAL.Data_Preprocessing.Pipeline_Management.pipeline_builder import build_authorized_pipeline
from DAL.Data_Preprocessing.Pipeline_Management.pipeline_executor import execute_baseline_pipeline
from DAL.Data_Preprocessing.Pipeline_Management.preprocessing_artifact_repository import (
    persist_preprocessing_artifacts,
)
from DAL.Data_Preprocessing.Preprocessing_Validation.preprocessing_integrity_validator import (
    validate_preprocessing_run_integrity,
)
from Utilities.hashing import compute_canonical_json_sha256
from Utilities.phase_guard import assert_phase_approved
from Visualization.visualization_core import VisualizationCore


class PreprocessingCore:
    """Core orchestrator for DAL preprocessing (Phase 5.1 P0 authorized; 5.2+ locked)."""

    TARGET_PHASE = "5.1"

    def execute_resolution(self,acq_config,config,target_pipelines=None,progress_callback=None):
        from .Resolution_Transformation.resolution_service import ResolutionService
        return ResolutionService().execute(acq_config,config,target_pipelines,progress_callback)

    def execute_pipeline_integration(
        self,
        acq_config: DatasetAcquisitionConfig,
        res_config,
        integration_section: dict,
        target_pipelines: Optional[List[str]] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ):
        assert_phase_approved("5.8")
        from .Pipeline_Integration.integration_service import PipelineIntegrationService
        return PipelineIntegrationService().execute(
            acq_config=acq_config,
            res_config=res_config,
            integration_section=integration_section,
            target_pipelines=target_pipelines,
            progress_callback=progress_callback,
        )

    def execute_final_verification(
        self,
        acq_config: DatasetAcquisitionConfig,
        res_config,
        integration_section: dict,
        verification_section: dict,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> dict:
        assert_phase_approved("5.9")
        from .Final_Verification.final_verification_service import FinalPreprocessingVerificationService
        return FinalPreprocessingVerificationService().execute(
            acq_config=acq_config,
            res_config=res_config,
            integration_section=integration_section,
            verification_section=verification_section,
            progress_callback=progress_callback,
        )

    def execute_candidates(self,acq_config,config,target_pipelines=None,progress_callback=None):
        """Execute native candidate representations through this single Core."""
        from .Anomaly_Region_Extraction.candidate_service import CandidateService
        return CandidateService().execute(acq_config,config,target_pipelines,progress_callback)

    def execute_background(self,acq_config,config,target_pipelines=None,progress_callback=None):
        """Execute independent background alternatives inside the existing DAL layer."""
        from .Background_Correction.background_service import BackgroundService
        return BackgroundService().execute(acq_config,config,target_pipelines,progress_callback)

    def execute_noise_reduction(self,acq_config,noise_config,target_pipelines=None,progress_callback=None):
        """Execute Phase 5.4 through the existing preprocessing core."""
        assert_phase_approved('5.4')
        from DAL.Data_Preprocessing.Noise_Reduction.noise_reduction_service import NoiseReductionService
        return NoiseReductionService().execute(acq_config,noise_config,target_pipelines,progress_callback)

    def execute_contrast(self,acq_config,contrast_config,target_pipelines=None,progress_callback=None):
        """Execute independent Phase 5.3 operations with existing source and partition guards."""
        assert_phase_approved('5.3')
        from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_service import ContrastService
        return ContrastService().execute(acq_config,contrast_config,target_pipelines,progress_callback)

    def execute_baseline(
        self,
        acq_config: DatasetAcquisitionConfig,
        pre_config: PreprocessingConfig,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> PreprocessingResult:
        """Execute strictly Phase 5.1 P0 native raw-pixel baseline on train and validation splits."""
        assert_phase_approved(self.TARGET_PHASE)
        t0 = time.perf_counter()
        tracemalloc.start()
        cb = progress_callback or (lambda _m: None)
        errors: List[str] = []
        warnings: List[str] = []

        try:
            cb("Validating Phase 4.7-4.9 source fingerprints and authorized split manifests...")
            pipeline, pipe_entry, pipe_reg = build_authorized_pipeline(pre_config)
            loader = PartitionAwareLoader(acq_config=acq_config, pre_config=pre_config)
            bundle = loader.validate_and_load_manifests()

            cb("Verifying training-only fit scope & TestSetLock protection...")
            fit_guard = FitScopeGuard(
                train_sample_ids=[r.original_sample_id for r in bundle.train_refs],
                validation_sample_ids=[r.original_sample_id for r in bundle.validation_refs],
                test_sample_ids=bundle.test_sample_ids,
                cv_fold_train_ids=bundle.cv_fold_train_ids,
                cv_fold_val_ids=bundle.cv_fold_val_ids,
            )
            fit_scope_report = fit_guard.run_self_verification_checks()

            exec_stats = execute_baseline_pipeline(
                pre_config=pre_config,
                pipeline=pipeline,
                loader=loader,
                fit_guard=fit_guard,
                progress_callback=cb,
            )

            expected_train = len(bundle.train_refs) if pre_config.train_partition_enabled else 0
            expected_val = len(bundle.validation_refs) if pre_config.validation_partition_enabled else 0
            test_lock_ok = bool(bundle.test_access_audit.get("passed", False))
            fit_scope_ok = bool(fit_scope_report.get("passed", False))

            passed, violations, checks = validate_preprocessing_run_integrity(
                train_count=exec_stats.train_processed_count,
                val_count=exec_stats.validation_processed_count,
                test_accessed_count=exec_stats.test_images_accessed,
                expected_train_count=expected_train,
                expected_val_count=expected_val,
                invalid_samples_count=exec_stats.invalid_samples_count,
                max_observed_abs_diff=exec_stats.max_observed_abs_diff,
                min_equality_ratio=exec_stats.min_pixel_equality_ratio,
                fit_scope_verified=fit_scope_ok,
                test_lock_verified=test_lock_ok,
            )
            errors.extend(violations)

            preprocessing_fp = compute_canonical_json_sha256(
                {
                    "dataset_version": pre_config.dataset_version,
                    "split_version": pre_config.split_version,
                    "pipeline_id": pipe_entry.pipeline_id,
                    "pipeline_fingerprint": pipe_entry.pipeline_fingerprint,
                    "source_fingerprints": bundle.source_fingerprints,
                    "output_dtype": pre_config.output_dtype,
                    "records": [
                        [
                            r.partition,
                            r.original_sample_id,
                            r.mae,
                            r.rmse,
                            r.max_abs_diff,
                            r.exact_pixel_equality_ratio,
                            r.passed,
                        ]
                        for r in exec_stats.numerical_records
                    ],
                }
            )

            viz_paths: List[str] = []
            if pre_config.generate_visualizations:
                cb("Generating 5 decoupled training-only Phase 5.1 baseline visualizations...")
                out_viz = Path(pre_config.output_pipeline_dir).resolve() / "visualizations"
                viz_core = VisualizationCore()
                viz_paths = viz_core.render_phase5_1_baseline_visualizations(
                    out_dir=out_viz,
                    representative_train_samples=exec_stats.representative_train_samples,
                    train_histogram_256=exec_stats.train_histogram_256,
                    train_stats=exec_stats.train_intensity_stats,
                    shape_distribution=exec_stats.output_shape_distribution,
                    channel_distribution=exec_stats.output_channel_distribution,
                    dpi=int(pre_config.visualization_settings.get("figure_dpi", 150)),
                    style=str(pre_config.visualization_settings.get("figure_style", "seaborn-v0_8-whitegrid")),
                )

            cb("Persisting Phase 5.1 preprocessing manifests and audit artifacts...")
            artifacts = persist_preprocessing_artifacts(
                pre_config=pre_config,
                entry=pipe_entry,
                registry_entries=pipe_reg.list_all(),
                exec_stats=exec_stats,
                source_fingerprints=bundle.source_fingerprints,
                fit_scope_report=fit_scope_report,
                test_access_report=bundle.test_access_audit,
                integrity_checks=checks,
                preprocessing_fingerprint=preprocessing_fp,
                visualizations=viz_paths,
            )

            _, peak_bytes = tracemalloc.get_traced_memory()
            return PreprocessingResult(
                dataset_version=pre_config.dataset_version,
                split_version=pre_config.split_version,
                pipeline_id=pipe_entry.pipeline_id,
                authorized_partitions=[
                    p
                    for p, ok in (
                        ("train", pre_config.train_partition_enabled),
                        ("validation", pre_config.validation_partition_enabled),
                    )
                    if ok
                ],
                train_processed_count=exec_stats.train_processed_count,
                validation_processed_count=exec_stats.validation_processed_count,
                total_authorized_processed=(
                    exec_stats.train_processed_count + exec_stats.validation_processed_count
                ),
                test_images_accessed_for_preprocessing=exec_stats.test_images_accessed,
                input_shape_distribution=exec_stats.input_shape_distribution,
                output_shape_distribution=exec_stats.output_shape_distribution,
                input_channel_distribution=exec_stats.input_channel_distribution,
                output_channel_distribution=exec_stats.output_channel_distribution,
                input_dtype=pre_config.input_dtype,
                output_dtype=pre_config.output_dtype,
                max_observed_mae=exec_stats.max_observed_mae,
                max_observed_rmse=exec_stats.max_observed_rmse,
                max_observed_abs_diff=exec_stats.max_observed_abs_diff,
                min_pixel_equality_ratio=exec_stats.min_pixel_equality_ratio,
                invalid_samples_count=exec_stats.invalid_samples_count,
                train_intensity_stats=exec_stats.train_intensity_stats,
                validation_intensity_stats=exec_stats.validation_intensity_stats,
                test_lock_verified=test_lock_ok,
                fit_scope_verified=fit_scope_ok,
                pipeline_fingerprint=pipe_entry.pipeline_fingerprint,
                preprocessing_fingerprint=preprocessing_fp,
                config_fingerprint=pre_config.config_fingerprint,
                generated_visualizations=viz_paths,
                generated_artifacts=artifacts,
                output_dir=str(Path(pre_config.output_pipeline_dir).resolve()),
                runtime_seconds=round(time.perf_counter() - t0, 4),
                peak_memory_mb=round(peak_bytes / (1024 * 1024), 4),
                memory_measurement_method="python_tracemalloc_peak",
                status="COMPLETED_AND_VERIFIED" if (passed and not errors) else "FAILED",
                errors=errors,
                warnings=warnings,
            )
        finally:
            tracemalloc.stop()

    def execute_normalization(
        self,
        acq_config: DatasetAcquisitionConfig,
        nrm_config: NormalizationConfig,
        target_pipelines: Optional[List[str]] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> NormalizationComparisonResult:
        """Execute Phase 5.2 independent normalization pipelines N1-N7 strictly on train/val splits."""
        assert_phase_approved("5.2")
        return NormalizationService().execute(
            acq_config=acq_config,
            nrm_config=nrm_config,
            target_pipelines=target_pipelines,
            progress_callback=progress_callback,
        )


def format_preprocessing_summary_console(result: PreprocessingResult) -> str:
    """Format detailed CLI summary for `--mode preprocess-baseline`."""
    return "\n".join([
        "=" * 72,
        "PHASE 5.1 - P0 NATIVE RAW-PIXEL BASELINE SUMMARY",
        "=" * 72,
        f"Status                       : {result.status}",
        f"Dataset / Split Version      : {result.dataset_version} / {result.split_version}",
        f"Pipeline ID / Auth Partitions: {result.pipeline_id} / {result.authorized_partitions}",
        f"Processed (Train / Val / Tot): {result.train_processed_count:,} / {result.validation_processed_count:,} / {result.total_authorized_processed:,}",
        f"Test Images Accessed         : {result.test_images_accessed_for_preprocessing} (TestLockVerified={result.test_lock_verified})",
        f"Fit Scope Verified           : {result.fit_scope_verified}",
        f"Shapes (In -> Out)           : {result.input_shape_distribution} -> {result.output_shape_distribution}",
        f"Channels (In -> Out)         : {result.input_channel_distribution} -> {result.output_channel_distribution}",
        f"Dtype (In -> Out)            : {result.input_dtype} -> {result.output_dtype}",
        f"Max MAE / RMSE / AbsDiff     : {result.max_observed_mae} / {result.max_observed_rmse} / {result.max_observed_abs_diff}",
        f"Min Pixel Equality Ratio     : {result.min_pixel_equality_ratio}",
        f"Invalid Samples              : {result.invalid_samples_count}",
        f"Pipeline Fingerprint         : {result.pipeline_fingerprint}",
        f"Preprocessing Fingerprint    : {result.preprocessing_fingerprint}",
        f"Artifacts / Visualizations   : {len(result.generated_artifacts)} files, {len(result.generated_visualizations)} plots",
        f"Output Directory             : {result.output_dir}",
        f"Runtime / Peak Memory        : {result.runtime_seconds:.4f}s / {result.peak_memory_mb:.4f} MB ({result.memory_measurement_method})",
        f"Warnings ({len(result.warnings)}) / Errors ({len(result.errors)})",
        "=" * 72,
    ])
