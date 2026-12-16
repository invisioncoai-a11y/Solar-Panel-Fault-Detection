"""Phase 5.2 Orchestration Service executing independent N1-N7 normalization pipelines cleanly."""

from dataclasses import asdict
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from Contracts.dataset_contracts import DatasetAcquisitionConfig
from Contracts.feature_contracts import (
    NormalizationComparisonResult,
    NormalizationConfig,
    NormalizationPipelineResult,
)
from DAL.Data_Preprocessing.Normalization.fixed_range_scaling import (
    FixedRangeScalingOperation,
)
from DAL.Data_Preprocessing.Normalization.global_percentile_normalization import (
    GlobalPercentileNormalizationOperation,
)
from DAL.Data_Preprocessing.Normalization.global_robust_scaling import (
    GlobalRobustScalingOperation,
)
from DAL.Data_Preprocessing.Normalization.global_zscore import GlobalZScoreOperation
from DAL.Data_Preprocessing.Normalization.normalization_reporter import (
    persist_normalization_comparison_artifacts,
    persist_pipeline_normalization_artifacts,
)
from DAL.Data_Preprocessing.Normalization.normalization_state import (
    build_fitted_normalization_state,
)
from DAL.Data_Preprocessing.Normalization.normalization_state_repository import (
    persist_fitted_state,
)
from DAL.Data_Preprocessing.Normalization.normalization_integrity import verify_normalization_sources
from DAL.Data_Preprocessing.Normalization.normalization_artifact_reuse import load_verified_bundle, persist_completed_bundle
from DAL.Data_Preprocessing.Normalization.normalization_statistics import (
    compute_domain_information_preservation,
    compute_float_array_statistics,
)
from DAL.Data_Preprocessing.Normalization.normalization_validator import (
    NormalizationSampleValidation,
    validate_normalized_sample,
)
from DAL.Data_Preprocessing.Normalization.per_image_minmax import (
    PerImageMinMaxOperation,
)
from DAL.Data_Preprocessing.Normalization.per_image_percentile_normalization import (
    PerImagePercentileNormalizationOperation,
)
from DAL.Data_Preprocessing.Normalization.per_image_zscore import (
    PerImageZScoreOperation,
)
from DAL.Data_Preprocessing.Pipeline_Management.fit_scope_guard import FitScopeGuard
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import (
    OperationRegistry,
    PipelineRegistry,
)
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import (
    PartitionAwareLoader,
)
from DAL.Data_Preprocessing.Raw_Baseline.raw_baseline_pipeline import RawBaselinePipeline
from Utilities.hashing import compute_canonical_json_sha256, compute_bytes_sha256
from Utilities.io_utils import atomic_write_json
from Utilities.phase_guard import assert_phase_approved
from Visualization.visualization_core import VisualizationCore


def _read_sha256_token(path: Path) -> str:
    txt = path.read_text(encoding="utf-8").strip()
    return txt.split()[0].lower() if txt else ""


class NormalizationService:
    """Orchestrates independent stateless & stateful N1-N7 pipelines plus P0 comparison."""

    def execute(
        self,
        acq_config: DatasetAcquisitionConfig,
        nrm_config: NormalizationConfig,
        target_pipelines: Optional[List[str]] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> NormalizationComparisonResult:
        assert_phase_approved("5.2")
        t_start = time.perf_counter()
        tracemalloc.start()
        cb = progress_callback or (lambda _m: None)
        errors: List[str] = []
        warnings: List[str] = []

        try:
            selected = list(target_pipelines) if target_pipelines else list(nrm_config.active_pipelines)
            for pid in selected:
                if pid not in nrm_config.active_pipelines:
                    raise ValueError(
                        f"Pipeline '{pid}' is not active/authorized in Phase 5.2 ({nrm_config.active_pipelines})."
                    )

            op_reg = OperationRegistry()
            pipe_reg = PipelineRegistry(Path(nrm_config.pipelines_config_path), op_registry=op_reg)
            for pid in selected:
                entry = pipe_reg.get(pid)
                assert_phase_approved(entry.authorized_phase)
                if not entry.authorized or not entry.enabled:
                    raise PermissionError(f"Pipeline '{pid}' is not authorized/enabled in Phase 5.2.")

            cb("Verifying Phase 4.7-4.9 & P0 baseline immutable fingerprints...")
            source_integrity = verify_normalization_sources(acq_config, nrm_config, pipe_reg)
            bdir = Path(nrm_config.source_baseline_dir).resolve()
            p0_meta_p = bdir / "preprocessing_metadata.json"
            p0_fp_p = bdir / "preprocessing_fingerprint.sha256"
            if not p0_meta_p.is_file() or not p0_fp_p.is_file():
                raise RuntimeError(
                    f"Missing Phase 5.1 P0 baseline artifacts at '{bdir}'. Run '--mode preprocess-baseline' first."
                )
            p0_meta = json.loads(p0_meta_p.read_text(encoding="utf-8"))
            actual_p0_pipe_fp = str(p0_meta.get("pipeline_fingerprint", "")).lower()
            actual_p0_pre_fp = _read_sha256_token(p0_fp_p)
            if actual_p0_pipe_fp != nrm_config.expected_p0_pipeline_fingerprint:
                raise RuntimeError(
                    f"P0 pipeline fingerprint mismatch: {actual_p0_pipe_fp} != {nrm_config.expected_p0_pipeline_fingerprint}"
                )
            if actual_p0_pre_fp != nrm_config.expected_p0_preprocessing_fingerprint:
                raise RuntimeError(
                    f"P0 preprocessing fingerprint mismatch: {actual_p0_pre_fp} != {nrm_config.expected_p0_preprocessing_fingerprint}"
                )

            loader = PartitionAwareLoader(acq_config=acq_config, pre_config=self._to_loader_proxy(nrm_config))
            bundle = loader.validate_and_load_manifests()
            src_fps = dict(bundle.source_fingerprints)
            src_fps["p0_pipeline_fingerprint"] = actual_p0_pipe_fp
            src_fps["p0_preprocessing_fingerprint"] = actual_p0_pre_fp

            fit_guard = FitScopeGuard(
                train_sample_ids=[r.original_sample_id for r in bundle.train_refs],
                validation_sample_ids=[r.original_sample_id for r in bundle.validation_refs],
                test_sample_ids=bundle.test_sample_ids,
                cv_fold_train_ids=bundle.cv_fold_train_ids,
                cv_fold_val_ids=bundle.cv_fold_val_ids,
            )
            fit_scope_report = fit_guard.run_self_verification_checks()
            if not fit_scope_report['passed'] or not bundle.test_access_audit['passed']:
                raise RuntimeError('Fit scope or TestSetLock verification failed before image loading.')

            cb(f"Loading authorized train ({len(bundle.train_refs):,}) & validation ({len(bundle.validation_refs):,}) images once into uint8 cache (0 test images)...")
            train_arrs_list: List[np.ndarray] = []
            for _ref, arr in loader.iter_partition_samples("train"):
                train_arrs_list.append(arr)
            val_arrs_list: List[np.ndarray] = []
            for _ref, arr in loader.iter_partition_samples("validation"):
                val_arrs_list.append(arr)

            train_batch_u8 = np.stack(train_arrs_list, axis=0) if train_arrs_list else np.zeros((0, 40, 24), dtype=np.uint8)
            val_batch_u8 = np.stack(val_arrs_list, axis=0) if val_arrs_list else np.zeros((0, 40, 24), dtype=np.uint8)
            del train_arrs_list, val_arrs_list
            train_batch_u8.setflags(write=False)
            val_batch_u8.setflags(write=False)

            train_sid_to_idx = {r.original_sample_id: i for i, r in enumerate(bundle.train_refs)}

            pipeline_results: List[NormalizationPipelineResult] = []
            algo_rows: List[Dict[str, Any]] = []
            part_stats_rows: List[Dict[str, Any]] = []
            per_class_rows: List[Dict[str, Any]] = []
            fitted_param_rows: List[Dict[str, Any]] = []
            cv_stability_rows: List[Dict[str, Any]] = []
            info_pres_rows: List[Dict[str, Any]] = []
            clipping_rows: List[Dict[str, Any]] = []

            # Precompute P0 reference row & sample batch for visualizations and comparison baseline
            p0_pipe = RawBaselinePipeline(output_dtype="float32")
            p0_train_f32 = train_batch_u8.astype(np.float32)
            p0_val_f32 = val_batch_u8.astype(np.float32)
            p0_tr_stats = compute_float_array_statistics(p0_train_f32, interpolation=nrm_config.quantile_interpolation)
            p0_va_stats = compute_float_array_statistics(p0_val_f32, interpolation=nrm_config.quantile_interpolation)
            algo_rows.append({
                "pipeline_id": "P0_raw_baseline",
                "operation_id": "OP-01",
                "requires_fitting": False,
                "expected_output_range": "[0.0, 255.0]",
                "train_mean": p0_tr_stats["mean"],
                "train_std": p0_tr_stats["std"],
                "validation_mean": p0_va_stats["mean"],
                "validation_std": p0_va_stats["std"],
                "clipped_pixels_total": 0,
                "constant_fallback_count": 0,
                "invertible": True,
                "max_inverse_error": 0.0,
                "runtime_seconds": 0.0,
                "status": "REFERENCE_BASELINE",
            })
            info_pres_rows.append(
                compute_domain_information_preservation("P0_raw_baseline", train_batch_u8, p0_train_f32)
            )
            del p0_train_f32, p0_val_f32

            # Representative training index per 12 classes & low/high contrast samples for plots
            rep_idx_by_class: Dict[str, int] = {}
            for i, ref in enumerate(bundle.train_refs):
                if ref.original_class_name not in rep_idx_by_class:
                    rep_idx_by_class[ref.original_class_name] = i
            train_stds_u8 = np.std(train_batch_u8.astype(np.float64), axis=(1, 2))
            train_means_u8 = np.mean(train_batch_u8.astype(np.float64), axis=(1, 2))
            low_contrast_idx = int(np.argmin(train_stds_u8))
            high_intensity_idx = int(np.argmax(train_means_u8))
            visual_sample_arrays: Dict[str, Dict[str, np.ndarray]] = {
                "P0_raw_baseline": {
                    "rep_12": {c: p0_pipe.transform(train_batch_u8[idx]) for c, idx in rep_idx_by_class.items()},
                    "low_contrast": p0_pipe.transform(train_batch_u8[low_contrast_idx]),
                    "high_intensity": p0_pipe.transform(train_batch_u8[high_intensity_idx]),
                }
            }
            visual_histograms: Dict[str, np.ndarray] = {}
            train_binary_labels = np.asarray([r.binary_label_id for r in bundle.train_refs], dtype=np.int8)
            normal_vs_anom_samples: Dict[str, Dict[str, Tuple[float, float]]] = {}
            total_stateful_artifacts = 0

            for pid in selected:
                pt0 = time.perf_counter()
                cb(f"Executing independent normalization pipeline '{pid}'...")
                entry = pipe_reg.get(pid)
                out_dir = Path(nrm_config.output_preprocessing_root).resolve() / nrm_config.dataset_version / pid

                res_bundle = self._run_single_pipeline(
                    pid=pid,
                    entry=entry,
                    nrm_config=nrm_config,
                    train_refs=bundle.train_refs,
                    val_refs=bundle.validation_refs,
                    train_batch_u8=train_batch_u8,
                    val_batch_u8=val_batch_u8,
                    train_sid_to_idx=train_sid_to_idx,
                    cv_fold_train_ids=bundle.cv_fold_train_ids,
                    fit_guard=fit_guard,
                    source_fingerprints=src_fps,
                    fit_scope_report=fit_scope_report,
                    test_access_report=bundle.test_access_audit,
                    out_dir=out_dir,
                    rep_idx_by_class=rep_idx_by_class,
                    low_contrast_idx=low_contrast_idx,
                    high_intensity_idx=high_intensity_idx,
                    train_binary_labels=train_binary_labels,
                    pt0=pt0,
                )

                pres = res_bundle["result"]
                pipeline_results.append(pres)
                total_stateful_artifacts += pres.fitted_states_count

                tr_s = pres.train_stats
                va_s = pres.validation_stats
                algo_rows.append({
                    "pipeline_id": pid,
                    "operation_id": pres.operation_id,
                    "requires_fitting": pres.requires_fitting,
                    "expected_output_range": pres.expected_output_range,
                    "train_mean": tr_s["mean"],
                    "train_std": tr_s["std"],
                    "validation_mean": va_s["mean"],
                    "validation_std": va_s["std"],
                    "clipped_pixels_total": pres.clipped_pixels_total,
                    "constant_fallback_count": pres.constant_fallback_count,
                    "invertible": pres.invertible,
                    "max_inverse_error": pres.max_inverse_reconstruction_error,
                    "runtime_seconds": pres.runtime_seconds,
                    "status": pres.status,
                })
                for pname, pstats in (("train", tr_s), ("validation", va_s)):
                    part_stats_rows.append({"pipeline_id": pid, "partition": pname, **pstats})
                per_class_rows.extend(res_bundle["per_class_rows"])
                fitted_param_rows.extend(res_bundle["fitted_param_rows"])
                cv_stability_rows.extend(res_bundle["cv_stability_rows"])
                info_pres_rows.append(res_bundle["info_preservation"])
                clipping_rows.extend(res_bundle["clipping_rows"])
                visual_sample_arrays[pid] = res_bundle["visual_samples"]
                visual_histograms[pid] = res_bundle["train_hist_sample"]
                normal_vs_anom_samples[pid] = res_bundle["normal_vs_anom_summary"]

            viz_paths: List[str] = []
            # Independent CLI requests get their own comparison folder, preserving
            # the consolidated seven-pipeline comparison.
            comparison_dir = Path(nrm_config.comparison_output_dir).resolve()
            if len(selected) != len(nrm_config.active_pipelines):
                comparison_dir = comparison_dir / 'selected' / '__'.join(selected)
            if nrm_config.generate_visualizations:
                cb("Generating 12 training-only Phase 5.2 normalization comparison visualizations...")
                viz_dir = comparison_dir / "visualizations"
                viz_paths = VisualizationCore().render_phase5_2_normalization_visualizations(
                    out_dir=viz_dir,
                    rep_idx_by_class=rep_idx_by_class,
                    visual_sample_arrays=visual_sample_arrays,
                    raw_hist_u8=np.bincount(train_batch_u8.ravel(), minlength=256),
                    norm_hist_samples=visual_histograms,
                    normal_vs_anom_samples=normal_vs_anom_samples,
                    fitted_param_rows=fitted_param_rows,
                    clipping_rows=clipping_rows,
                    info_rows=info_pres_rows,
                    rep_image_ids={c: bundle.train_refs[idx].original_image_id for c, idx in rep_idx_by_class.items()},
                    low_contrast_id=bundle.train_refs[low_contrast_idx].original_image_id,
                    high_intensity_id=bundle.train_refs[high_intensity_idx].original_image_id,
                    dpi=int(nrm_config.visualization_settings.get("figure_dpi", 150)),
                    style=str(nrm_config.visualization_settings.get("figure_style", "seaborn-v0_8-whitegrid")),
                )

            cb("Persisting Phase 5.2 comparison tables and report...")
            cmp_artifacts = persist_normalization_comparison_artifacts(
                cmp_dir=comparison_dir,
                algo_rows=algo_rows,
                part_stats_rows=part_stats_rows,
                per_class_rows=per_class_rows,
                fitted_param_rows=fitted_param_rows,
                cv_stability_rows=cv_stability_rows,
                info_pres_rows=info_pres_rows,
                clipping_rows=clipping_rows,
                pipeline_results=pipeline_results,
                visualizations=viz_paths,
            )

            cmp_fp = compute_canonical_json_sha256({
                "dataset_version": nrm_config.dataset_version,
                "split_version": nrm_config.split_version,
                "executed_pipelines": selected,
                "pipeline_fingerprints": {r.pipeline_id: r.preprocessing_fingerprint for r in pipeline_results},
            })

            all_ok = all(r.status == "COMPLETED_AND_VERIFIED" for r in pipeline_results)
            coverage = sum(r.total_authorized_processed for r in pipeline_results)
            total_transforms = sum(r.total_authorized_processed for r in pipeline_results if not r.reused_verified_artifacts)
            _, peak_bytes = tracemalloc.get_traced_memory()
            result = NormalizationComparisonResult(
                dataset_version=nrm_config.dataset_version,
                split_version=nrm_config.split_version,
                executed_pipelines=selected,
                total_image_transformations=total_transforms,
                total_stateful_artifacts=total_stateful_artifacts,
                test_images_accessed=0,
                pipeline_results=pipeline_results,
                comparison_artifacts=cmp_artifacts,
                generated_visualizations=viz_paths,
                comparison_dir=str(comparison_dir),
                comparison_fingerprint=cmp_fp,
                runtime_seconds=round(time.perf_counter() - t_start, 4),
                peak_memory_mb=round(peak_bytes / (1024 * 1024), 4),
                memory_measurement_method="python_tracemalloc_peak",
                status="COMPLETED_AND_VERIFIED" if all_ok else "FAILED",
                errors=errors,
                warnings=warnings,
                total_transformation_coverage=coverage,
                reused_pipeline_count=sum(r.reused_verified_artifacts for r in pipeline_results),
            )
            atomic_write_json(comparison_dir / 'execution_summary.json', asdict(result))
            atomic_write_json(comparison_dir / 'source_integrity_validation.json', source_integrity)
            return result
        finally:
            tracemalloc.stop()

    @staticmethod
    def _to_loader_proxy(nrm: NormalizationConfig):
        from Contracts.feature_contracts import PreprocessingConfig

        return PreprocessingConfig(
            project_root=nrm.project_root,
            enabled=nrm.enabled,
            active_pipeline="P0",
            dataset_version=nrm.dataset_version,
            split_version=nrm.split_version,
            source_version_dir=nrm.source_version_dir,
            source_split_dir=nrm.source_split_dir,
            source_cv_dir=nrm.source_cv_dir,
            output_preprocessing_root=nrm.output_preprocessing_root,
            output_pipeline_dir=nrm.source_baseline_dir,
            pipelines_config_path=nrm.pipelines_config_path,
            expected_dataset_version_fingerprint=nrm.expected_dataset_version_fingerprint,
            expected_split_fingerprint=nrm.expected_split_fingerprint,
            expected_cv_fingerprint=nrm.expected_cv_fingerprint,
            expected_foundation_fingerprint=nrm.expected_foundation_fingerprint,
            input_width=nrm.input_width,
            input_height=nrm.input_height,
            input_channels=nrm.input_channels,
            input_dtype=nrm.input_dtype,
            raw_baseline_enabled=True,
            output_dtype=nrm.output_dtype,
            preserve_pixel_values=True,
            preserve_resolution=True,
            preserve_channels=True,
            train_partition_enabled=nrm.train_partition_enabled,
            validation_partition_enabled=nrm.validation_partition_enabled,
            test_partition_enabled=False,
            enforce_test_set_lock=nrm.enforce_test_set_lock,
            generate_visualizations=nrm.generate_visualizations,
            strict_integrity_verification=nrm.strict_integrity_verification,
            allow_incompatible_overwrite=nrm.allow_incompatible_overwrite,
            visualization_settings=nrm.visualization_settings,
            config_fingerprint=nrm.config_fingerprint,
        )

    def _build_operation(self, pid: str, nrm_config: NormalizationConfig):
        """Build the one registered native operation; per-pipeline settings are authoritative."""
        entry = PipelineRegistry(Path(nrm_config.pipelines_config_path)).get(pid)
        steps = entry.configuration.get('steps', [])
        expected_ids = {'N1_fixed_scale': 'OP-01B', 'N2_image_minmax': 'OP-02B', 'N3_image_zscore': 'OP-02',
                        'N4_global_zscore': 'OP-04', 'N5_global_robust': 'OP-05G',
                        'N6_global_percentile': 'OP-06G', 'N7_image_percentile': 'OP-06I'}
        if len(steps) != 1 or steps[0].get('op_id') != expected_ids.get(pid):
            raise ValueError(f'{pid} must contain exactly its independent native normalization operation.')
        params = {'eps': nrm_config.epsilon, 'ddof': nrm_config.std_ddof,
                  'divisor': nrm_config.fixed_scale_divisor, 'p_low': nrm_config.percentile_low,
                  'p_high': nrm_config.percentile_high, 'interpolation': nrm_config.quantile_interpolation}
        # Include only parameters applicable to the selected operation.
        allowed = {'N1_fixed_scale': ('divisor',), 'N2_image_minmax': ('eps',),
                   'N3_image_zscore': ('eps','ddof'), 'N4_global_zscore': ('eps','ddof'),
                   'N5_global_robust': ('eps','interpolation'),
                   'N6_global_percentile': ('eps','p_low','p_high','interpolation'),
                   'N7_image_percentile': ('eps','p_low','p_high','interpolation')}
        params = {k:v for k,v in params.items() if k in allowed[pid]}
        params.update({k:v for k,v in steps[0].items() if k not in ('op','op_id','op_version')})
        op = OperationRegistry().instantiate(steps[0]['op'], params=params)
        if op.operation_id != expected_ids[pid] or op.operation_version != steps[0]['op_version']:
            raise ValueError('Registered operation identity/version differs from pipeline configuration.')
        if entry.output_representation['shape'] != [40,24] or entry.output_representation['channel_mode'] != 'gray_1ch':
            raise ValueError('Normalization must preserve native grayscale geometry.')
        bounded = pid in ('N1_fixed_scale','N2_image_minmax','N6_global_percentile','N7_image_percentile')
        return op, bounded, pid not in ('N6_global_percentile','N7_image_percentile'), '[0.0, 1.0]' if bounded else '(-inf, +inf)'


    def _run_single_pipeline(
        self,
        pid: str,
        entry,
        nrm_config: NormalizationConfig,
        train_refs,
        val_refs,
        train_batch_u8: np.ndarray,
        val_batch_u8: np.ndarray,
        train_sid_to_idx: Dict[str, int],
        cv_fold_train_ids: Dict[int, set],
        fit_guard: FitScopeGuard,
        source_fingerprints: Dict[str, str],
        fit_scope_report: Dict[str, Any],
        test_access_report: Dict[str, Any],
        out_dir: Path,
        rep_idx_by_class: Dict[str, int],
        low_contrast_idx: int,
        high_intensity_idx: int,
        train_binary_labels: np.ndarray,
        pt0: float,
    ) -> Dict[str, Any]:
        reused = load_verified_bundle(out_dir, nrm_config, entry, train_refs, val_refs, fit_guard, source_fingerprints)
        if reused is not None:
            return reused
        op, bounded_0_1, invertible, out_range = self._build_operation(pid, nrm_config)
        fitted_files: List[str] = []
        fitted_param_rows: List[Dict[str, Any]] = []
        cv_stability_rows: List[Dict[str, Any]] = []

        # Stateful fitting: outer train + 5 independent CV fold states (no CV reuse of outer state)
        if op.requires_fitting:
            outer_tok = fit_guard.authorize_outer_train_fit([r.original_sample_id for r in train_refs])
            op.fit(train_batch_u8, fit_scope_token=outer_tok)
            outer_params = {
                k: float(v) for k, v in op._fitted_state.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            outer_state = build_fitted_normalization_state(
                pipeline_id=pid,
                operation_id=op.operation_id,
                operation_version=op.operation_version,
                fit_scope_token=outer_tok,
                dataset_version=nrm_config.dataset_version,
                split_version=nrm_config.split_version,
                source_fingerprints=source_fingerprints,
                fit_pixel_count=int(train_batch_u8.size),
                fitted_parameters=outer_params,
                numerical_conventions={
                    **op.params,
                },
                config_fingerprint=nrm_config.config_fingerprint,
            )
            p_outer = persist_fitted_state(
                out_dir, "outer_train.json", outer_state,
                allow_incompatible_overwrite=nrm_config.allow_incompatible_overwrite,
            )
            fitted_files.append(str(p_outer))
            fitted_param_rows.append({
                "pipeline_id": pid,
                "operation_id": op.operation_id,
                "fit_scope": "outer_train_only",
                "cv_fold_id": "outer",
                "samples_used": outer_state.fit_sample_count,
                "pixels_used": outer_state.fit_pixel_count,
                "fitted_state_fingerprint": outer_state.fitted_state_fingerprint,
                "leakage_check": "PASS (outer_train_only)",
                **{k: round(float(v), 6) for k, v in outer_params.items()},
            })

            if nrm_config.fit_cv_fold_states:
                fold_param_history: Dict[str, List[float]] = {}
                for fid in sorted(cv_fold_train_ids.keys()):
                    f_sids = sorted(cv_fold_train_ids[fid])
                    f_idx = [train_sid_to_idx[s] for s in f_sids]
                    f_tok = fit_guard.authorize_cv_fold_fit(fid, f_sids)
                    cv_op, _, _, _ = self._build_operation(pid, nrm_config)
                    f_batch = train_batch_u8[f_idx]
                    cv_op.fit(f_batch, fit_scope_token=f_tok)
                    f_params = {
                        k: float(v) for k, v in cv_op._fitted_state.items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool)
                    }
                    f_state = build_fitted_normalization_state(
                        pipeline_id=pid,
                        operation_id=cv_op.operation_id,
                        operation_version=cv_op.operation_version,
                        fit_scope_token=f_tok,
                        dataset_version=nrm_config.dataset_version,
                        split_version=nrm_config.split_version,
                        source_fingerprints=source_fingerprints,
                        fit_pixel_count=int(f_batch.size),
                        fitted_parameters=f_params,
                        numerical_conventions={
                            **cv_op.params,
                        },
                        config_fingerprint=nrm_config.config_fingerprint,
                    )
                    p_fold = persist_fitted_state(
                        out_dir, f"fold_{fid:02d}.json", f_state,
                        allow_incompatible_overwrite=nrm_config.allow_incompatible_overwrite,
                    )
                    fitted_files.append(str(p_fold))
                    fitted_param_rows.append({
                        "pipeline_id": pid,
                        "operation_id": cv_op.operation_id,
                        "fit_scope": "cv_fold_train_only",
                        "cv_fold_id": f"fold_{fid:02d}",
                        "samples_used": f_state.fit_sample_count,
                        "pixels_used": f_state.fit_pixel_count,
                        "fitted_state_fingerprint": f_state.fitted_state_fingerprint,
                        "leakage_check": f"PASS (fold_{fid:02d}_train_only)",
                        **{k: round(float(v), 6) for k, v in f_params.items()},
                    })
                    for pk, pv in f_params.items():
                        fold_param_history.setdefault(pk, []).append(float(pv))

                for pk, vals in fold_param_history.items():
                    if pk in ("fit_pixel_count", "ddof", "eps", "p_low_percentile", "p_high_percentile"):
                        continue
                    arr_v = np.asarray(vals, dtype=np.float64)
                    cv_stability_rows.append({
                        "pipeline_id": pid,
                        "parameter_name": pk,
                        "outer_train_value": round(float(outer_params[pk]), 6),
                        "cv_mean": round(float(np.mean(arr_v)), 6),
                        "cv_std": round(float(np.std(arr_v, ddof=0)), 6),
                        "cv_min": round(float(np.min(arr_v)), 6),
                        "cv_max": round(float(np.max(arr_v)), 6),
                        "cv_range": round(float(np.max(arr_v) - np.min(arr_v)), 6),
                    })

        # Transform authorized Train and Validation images
        manifest_rows: List[Dict[str, Any]] = []
        train_rows: List[Dict[str, Any]] = []
        val_rows: List[Dict[str, Any]] = []
        val_records: List[NormalizationSampleValidation] = []
        clipping_rows: List[Dict[str, Any]] = []

        part_outputs: Dict[str, np.ndarray] = {}
        clipped_totals = {"train": 0, "validation": 0}
        low_clipped_totals = {"train": 0, "validation": 0}
        high_clipped_totals = {"train": 0, "validation": 0}
        fallback_count = 0
        invalid_count = 0
        max_inv_err = 0.0

        for pname, refs, batch_u8 in (
            ("train", train_refs, train_batch_u8),
            ("validation", val_refs, val_batch_u8),
        ):
            fit_guard.assert_partition_transform_allowed(pname, for_fitting=False)
            n = int(batch_u8.shape[0])
            out_batch = np.empty_like(batch_u8, dtype=np.float32)

            for i in range(n):
                arr_u8 = batch_u8[i]
                ref = refs[i]
                meta: Dict[str, Any] = {}
                if hasattr(op, "transform_with_meta"):
                    norm_arr, meta = op.transform_with_meta(arr_u8)
                else:
                    norm_arr = op.transform(arr_u8)
                out_batch[i] = norm_arr

                fb = bool(meta.get("fallback_triggered", op._fitted_state.get("fallback_triggered", False)))
                if fb:
                    fallback_count += 1
                clip_px = int(meta.get("clipped_pixels", 0))
                clipped_totals[pname] += clip_px
                low_clipped_totals[pname] += int(meta.get("lower_clipped_pixels", 0))
                high_clipped_totals[pname] += int(meta.get("upper_clipped_pixels", 0))

                rec_u8 = None
                if invertible:
                    if hasattr(op, "inverse_transform_with_meta"):
                        rec_u8 = op.inverse_transform_with_meta(norm_arr, meta)
                    elif hasattr(op, "inverse_transform"):
                        rec_u8 = op.inverse_transform(norm_arr)

                vrec = validate_normalized_sample(
                    original_sample_id=ref.original_sample_id,
                    original_image_id=ref.original_image_id,
                    partition=pname,
                    pipeline_id=pid,
                    raw_uint8=arr_u8,
                    norm_float32=norm_arr,
                    bounded_0_1=bounded_0_1,
                    clipped_pixels=clip_px,
                    fallback_triggered=fb,
                    reconstructed_uint8_float=rec_u8,
                )
                val_records.append(vrec)
                if not vrec.passed:
                    invalid_count += 1
                if not fb and invertible:
                    max_inv_err = max(max_inv_err, vrec.inverse_max_abs_diff)

                mrow = {
                    "original_sample_id": ref.original_sample_id,
                    "original_image_id": ref.original_image_id,
                    "partition": pname,
                    "original_filepath": ref.original_filepath,
                    "original_class_name": ref.original_class_name,
                    "multiclass_label_id": ref.multiclass_label_id,
                    "binary_label_id": ref.binary_label_id,
                    "similarity_group_id": ref.similarity_group_id,
                    "pipeline_id": pid,
                    "operation_id": op.operation_id,
                    "input_shape": "40x24",
                    "output_shape": "40x24",
                    "input_channels": 1,
                    "output_channels": 1,
                    "input_dtype": "uint8",
                    "output_dtype": "float32",
                    "expected_output_range": out_range,
                    "file_sha256": ref.expected_file_sha256,
                    "pixel_sha256": ref.expected_pixel_sha256,
                    "output_sha256": compute_bytes_sha256(norm_arr.astype('<f4', copy=False).tobytes(order='C')),
                    "validation_passed": vrec.passed,
                }
                manifest_rows.append(mrow)
                if pname == "train":
                    train_rows.append(mrow)
                else:
                    val_rows.append(mrow)

            part_outputs[pname] = out_batch
            total_px = max(1, int(out_batch.size))
            clipping_rows.append({
                "pipeline_id": pid,
                "partition": pname,
                "total_pixels": int(out_batch.size),
                "lower_clipped_pixels": low_clipped_totals[pname],
                "upper_clipped_pixels": high_clipped_totals[pname],
                "total_clipped_pixels": clipped_totals[pname],
                "clipped_pixel_ratio": round(float(clipped_totals[pname] / total_px), 6),
                "clipped_pixel_pct": round(float(clipped_totals[pname] / total_px * 100.0), 4),
            })

        tr_stats = compute_float_array_statistics(part_outputs["train"], interpolation=nrm_config.quantile_interpolation)
        va_stats = compute_float_array_statistics(part_outputs["validation"], interpolation=nrm_config.quantile_interpolation)
        info_pres = compute_domain_information_preservation(pid, train_batch_u8, part_outputs["train"])

        # Per-class train & val stats
        per_class_rows: List[Dict[str, Any]] = []
        for pname, refs in (("train", train_refs), ("validation", val_refs)):
            arr_b = part_outputs[pname]
            cls_indices: Dict[str, List[int]] = {}
            for idx_r, r in enumerate(refs):
                cls_indices.setdefault(r.original_class_name, []).append(idx_r)
            for cname in sorted(cls_indices.keys()):
                sub = arr_b[cls_indices[cname]].astype(np.float64)
                per_class_rows.append({
                    "pipeline_id": pid,
                    "partition": pname,
                    "original_class_name": cname,
                    "sample_count": len(cls_indices[cname]),
                    "min": round(float(np.min(sub)), 6),
                    "max": round(float(np.max(sub)), 6),
                    "mean": round(float(np.mean(sub)), 6),
                    "std": round(float(np.std(sub, ddof=0)), 6),
                    "median": round(float(np.median(sub)), 6),
                })

        # Sample visual payloads & Normal vs Anomaly distribution stats (train ONLY)
        tr_out = part_outputs["train"]
        norm_px = tr_out[train_binary_labels == 0].astype(np.float64)
        anom_px = tr_out[train_binary_labels == 1].astype(np.float64)
        norm_vs_anom_summary = {
            "Normal": (float(np.mean(norm_px)) if norm_px.size else 0.0, float(np.std(norm_px, ddof=0)) if norm_px.size else 0.0),
            "Anomaly": (float(np.mean(anom_px)) if anom_px.size else 0.0, float(np.std(anom_px, ddof=0)) if anom_px.size else 0.0),
            "normal_sample_vals": norm_px.ravel()[::max(1, norm_px.size // 4000)][:4000],
            "anomaly_sample_vals": anom_px.ravel()[::max(1, anom_px.size // 4000)][:4000],
        }
        visual_samples = {
            "rep_12": {c: tr_out[idx].copy() for c, idx in rep_idx_by_class.items()},
            "low_contrast": tr_out[low_contrast_idx].copy(),
            "high_intensity": tr_out[high_intensity_idx].copy(),
        }
        # Stride histogram sample from Train (covers all pixels cleanly in 200k points for density curve)
        train_hist_sample = tr_out.ravel()[::max(1, tr_out.size // 200000)].copy()

        total_clipped = clipped_totals["train"] + clipped_totals["validation"]
        total_auth_px = int(part_outputs["train"].size + part_outputs["validation"].size)
        prep_fp = compute_canonical_json_sha256({
            "dataset_version": nrm_config.dataset_version,
            "split_version": nrm_config.split_version,
            "pipeline_id": pid,
            "pipeline_fingerprint": entry.pipeline_fingerprint,
            "source_fingerprints": source_fingerprints,
            "config_fingerprint": nrm_config.config_fingerprint,
            "fitted_state_fingerprints": [r['fitted_state_fingerprint'] for r in fitted_param_rows],
            "output_hashes": [[r['partition'], r['original_sample_id'], r['output_sha256']] for r in manifest_rows],
            "records": [
                [r.partition, r.original_sample_id, r.min_value, r.max_value, r.clipped_pixels, r.passed]
                for r in val_records
            ],
        })

        status = "COMPLETED_AND_VERIFIED" if (invalid_count == 0 and bool(test_access_report["passed"]) and bool(fit_scope_report["passed"])) else "FAILED"
        elapsed = round(time.perf_counter() - pt0, 4)

        summary_payload = {
            "status": status,
            "pipeline_id": pid,
            "operation_id": op.operation_id,
            "requires_fitting": op.requires_fitting,
            "dataset_version": nrm_config.dataset_version,
            "split_version": nrm_config.split_version,
            "authorized_partitions": ["train", "validation"],
            "train_processed_count": len(train_refs),
            "validation_processed_count": len(val_refs),
            "total_authorized_processed": len(train_refs) + len(val_refs),
            "test_images_accessed": 0,
            "input_shape_distribution": {"40x24": len(train_refs) + len(val_refs)},
            "output_shape_distribution": {"40x24": len(train_refs) + len(val_refs)},
            "output_channel_distribution": {"1": len(train_refs) + len(val_refs)},
            "output_dtype": "float32",
            "expected_output_range": out_range,
            "train_stats": tr_stats,
            "validation_stats": va_stats,
            "clipped_pixels_total": total_clipped,
            "clipped_pixel_ratio_total": round(float(total_clipped / max(1, total_auth_px)), 6),
            "constant_fallback_count": fallback_count,
            "invalid_outputs_count": invalid_count,
            "invertible": invertible,
            "max_inverse_reconstruction_error": round(max_inv_err, 8),
            "fitted_states_count": len(fitted_files),
            "pipeline_fingerprint": entry.pipeline_fingerprint,
            "preprocessing_fingerprint": prep_fp,
            "runtime_seconds": elapsed,
            "peak_memory_mb": round(tracemalloc.get_traced_memory()[1] / (1024 * 1024), 4),
            "memory_measurement_method": "process-wide python_tracemalloc peak so far (not isolated pipeline RSS)",
            "effective_operation_parameters": op.params,
        }

        artifacts = persist_pipeline_normalization_artifacts(
            out_dir=out_dir,
            nrm_config=nrm_config,
            entry=entry,
            manifest_rows=manifest_rows,
            train_rows=train_rows,
            val_rows=val_rows,
            validation_records=val_records,
            summary_payload=summary_payload,
            source_fingerprints=source_fingerprints,
            fit_scope_report=fit_scope_report,
            test_access_report=test_access_report,
            preprocessing_fingerprint=prep_fp,
        )

        pres = NormalizationPipelineResult(
            pipeline_id=pid,
            operation_id=op.operation_id,
            requires_fitting=op.requires_fitting,
            dataset_version=nrm_config.dataset_version,
            split_version=nrm_config.split_version,
            authorized_partitions=["train", "validation"],
            train_processed_count=len(train_refs),
            validation_processed_count=len(val_refs),
            total_authorized_processed=len(train_refs) + len(val_refs),
            test_images_accessed=0,
            input_shape_distribution={"40x24": len(train_refs) + len(val_refs)},
            output_shape_distribution={"40x24": len(train_refs) + len(val_refs)},
            output_channel_distribution={"1": len(train_refs) + len(val_refs)},
            output_dtype="float32",
            expected_output_range=out_range,
            train_stats=tr_stats,
            validation_stats=va_stats,
            clipped_pixels_total=total_clipped,
            clipped_pixel_ratio_total=round(float(total_clipped / max(1, total_auth_px)), 6),
            constant_fallback_count=fallback_count,
            invalid_outputs_count=invalid_count,
            invertible=invertible,
            max_inverse_reconstruction_error=round(max_inv_err, 8),
            fitted_state_files=fitted_files,
            fitted_states_count=len(fitted_files),
            pipeline_fingerprint=entry.pipeline_fingerprint,
            preprocessing_fingerprint=prep_fp,
            generated_artifacts=artifacts,
            output_dir=str(out_dir),
            runtime_seconds=elapsed,
            peak_memory_mb=summary_payload['peak_memory_mb'],
            status=status,
            errors=[],
            warnings=[],
        )

        return persist_completed_bundle(out_dir, {
            "result": pres,
            "per_class_rows": per_class_rows,
            "fitted_param_rows": fitted_param_rows,
            "cv_stability_rows": cv_stability_rows,
            "info_preservation": info_pres,
            "clipping_rows": clipping_rows,
            "visual_samples": visual_samples,
            "train_hist_sample": train_hist_sample,
            "normal_vs_anom_summary": norm_vs_anom_summary,
        }, nrm_config)


def format_normalization_summary_console(result: NormalizationComparisonResult) -> str:
    """Format console summary for `--mode preprocess-normalization`."""
    lines = [
        "=" * 76,
        "PHASE 5.2 - INDEPENDENT NORMALIZATION & STANDARDIZATION SUMMARY",
        "=" * 76,
        f"Status                      : {result.status}",
        f"Dataset / Split Version     : {result.dataset_version} / {result.split_version}",
        f"Executed Pipelines ({len(result.executed_pipelines)})      : {result.executed_pipelines}",
        f"Total Transformations       : {result.total_image_transformations:,} ({result.test_images_accessed} test images accessed)",
        f"Verified Coverage / Reused  : {result.total_transformation_coverage:,} / {result.reused_pipeline_count} pipelines",
        f"Stateful Fitted Artifacts   : {result.total_stateful_artifacts}",
        f"Comparison Directory        : {result.comparison_dir}",
        f"Comparison Fingerprint      : {result.comparison_fingerprint}",
        f"Visualizations Generated    : {len(result.generated_visualizations)}",
        f"Total Runtime / Peak Memory : {result.runtime_seconds:.4f}s / {result.peak_memory_mb:.4f} MB ({result.memory_measurement_method})",
        "-" * 76,
    ]
    for r in result.pipeline_results:
        lines.append(
            f"  {r.pipeline_id:20s} | tr_mean={r.train_stats['mean']:9.4f} tr_std={r.train_stats['std']:7.4f} | "
            f"clip={r.clipped_pixels_total:7d} | fb={r.constant_fallback_count} | {r.status}"
        )
    lines.append("=" * 76)
    return "\n".join(lines)
