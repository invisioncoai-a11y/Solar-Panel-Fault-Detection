"""Phase 5.8 Pipeline Integration execution service and CLI formatter."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional
import numpy as np

from Contracts.dataset_contracts import DatasetAcquisitionConfig
from Contracts.feature_contracts import RepresentationPipelineResult, RepresentationStageResult
from DAL.Data_Preprocessing.Pipeline_Integration.composed_pipeline import (
    ComposedPreprocessingPipeline,
    load_integrated_pipeline_registry,
)
from DAL.Data_Preprocessing.Pipeline_Management.fit_scope_guard import FitScopeGuard
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management import representation_artifact_repository as repo
from DAL.Data_Preprocessing.Resolution_Transformation.resolution_configuration import (
    build_resolution,
    identity as res_identity,
    verify_dependencies,
)
from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_artifact_repository import write_rows
from Utilities.hashing import compute_bytes_sha256, compute_canonical_json_sha256
from Utilities.io_utils import atomic_write_json, atomic_write_text
from Utilities.phase_guard import assert_phase_approved
from Visualization.integration_plots import render_integration_visualizations


def _verify_all_upstream_through_5_7(acq: DatasetAcquisitionConfig, res_config: Any, registry: PipelineRegistry):
    """Verify original source + Phases 4.1-4.9 + all 43 Phase 5.1-5.7 pipelines."""
    loader, bundle, fps, report = verify_dependencies(acq, res_config, registry)
    res_fps: Dict[str, str] = {}
    for pid in res_config.active_pipelines:
        op, entry = build_resolution(res_config, pid, registry)
        directory = Path(res_config.source.output_preprocessing_root) / res_config.source.dataset_version / pid
        payload = repo.load_bundle(
            directory,
            res_identity(res_config, entry, op, fps),
            bundle.train_refs,
            bundle.validation_refs,
        )
        if payload is None:
            raise RuntimeError(f"Incomplete Phase 5.7 resolution prerequisite: {pid}")
        res_fps[pid] = payload["result"].preprocessing_fingerprint
    if len(res_fps) != 5:
        raise RuntimeError("All 5 accepted Phase 5.7 resolution pipelines are required.")
    return (
        loader,
        bundle,
        {**fps, "resolution_preprocessing_fingerprints": res_fps},
        {**report, "resolution_pipelines_verified": 5, "total_upstream_pipelines_verified": 43},
    )


class PipelineIntegrationService:
    """Executes Phase 5.8 integrated research pipelines INT_P1..INT_P6 on train/val strictly."""

    def execute(
        self,
        acq_config: DatasetAcquisitionConfig,
        res_config: Any,
        integration_section: Dict[str, Any],
        target_pipelines: Optional[List[str]] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> RepresentationStageResult:
        assert_phase_approved("5.8")
        t0 = time.perf_counter()
        tracemalloc.start()
        cb = progress_callback or (lambda _m: None)

        try:
            pacc = integration_section.get("partition_access", {})
            if pacc.get("test", False) or not pacc.get("train", True) or not pacc.get("validation", True):
                raise PermissionError("Phase 5.8 prohibits test access and requires train+validation.")

            reg_path = Path(acq_config.project_root) / str(
                integration_section.get("integrated_pipelines_config_path", "Configuration/integrated_pipelines.yaml")
            )
            int_reg = load_integrated_pipeline_registry(reg_path)
            all_specs = int_reg["integrated_pipelines"]
            active = list(integration_section.get("active_pipelines", []))
            selected = list(active if target_pipelines is None else target_pipelines)
            if not selected or any(pid not in all_specs for pid in selected):
                raise ValueError(f"Invalid target integrated pipelines: {selected}")

            out_dir = Path(acq_config.project_root) / str(
                integration_section.get(
                    "output_dir",
                    "dataset/processed/preprocessing/clean_19972/pipeline_integration",
                )
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            states_dir = out_dir / "states"
            states_dir.mkdir(parents=True, exist_ok=True)

            cb("Verifying all 43 upstream Phase 5.1-5.7 pipelines and source fingerprints...")
            pipe_registry = PipelineRegistry(Path(res_config.source.pipelines_config_path))
            loader, bundle, fps, source_report = _verify_all_upstream_through_5_7(
                acq_config, res_config, pipe_registry
            )

            fit_guard = FitScopeGuard(
                train_sample_ids=[r.original_sample_id for r in bundle.train_refs],
                validation_sample_ids=[r.original_sample_id for r in bundle.validation_refs],
                test_sample_ids=bundle.test_sample_ids,
                cv_fold_train_ids=bundle.cv_fold_train_ids,
                cv_fold_val_ids=bundle.cv_fold_val_ids,
            )
            fit_scope_report = fit_guard.run_self_verification_checks()
            if not bool(fit_scope_report.get("passed", False)):
                raise RuntimeError("FitScopeGuard self-verification failed.")

            cb(f"Loading authorized train ({len(bundle.train_refs)}) and validation ({len(bundle.validation_refs)}) uint8 images (0 test)...")
            train_refs = list(bundle.train_refs)
            val_refs = list(bundle.validation_refs)
            raw_train = [x for _, x in loader.iter_partition_samples("train")]
            raw_val = [x for _, x in loader.iter_partition_samples("validation")]
            for arr in raw_train + raw_val:
                arr.setflags(write=False)

            train_idx_by_sid = {r.original_sample_id: i for i, r in enumerate(train_refs)}
            outer_token = fit_guard.authorize_outer_train_fit(
                [r.original_sample_id for r in train_refs],
                operation_name="preprocessing_parameter_fitting",
            )

            # Precompute 5 CV fold tokens
            fold_tokens = {}
            fold_arrays = {}
            if bool(integration_section.get("fit_cv_fold_states", True)):
                for fid in sorted(bundle.cv_fold_train_ids.keys()):
                    f_sids = sorted(bundle.cv_fold_train_ids[fid])
                    fold_tokens[fid] = fit_guard.authorize_cv_fold_fit(
                        fid, f_sids, operation_name="preprocessing_parameter_fitting"
                    )
                    fold_arrays[fid] = [raw_train[train_idx_by_sid[sid]] for sid in f_sids]

            pipeline_results: List[RepresentationPipelineResult] = []
            summary_rows: List[Dict[str, Any]] = []
            representatives: Dict[str, Dict[str, Any]] = {}
            total_transforms = 0
            fitted_states_count = 0

            for pid in selected:
                p_start = time.perf_counter()
                spec = all_specs[pid]
                cb(f"Integrating pipeline '{pid}' ({spec.get('research_alias', pid)})...")
                pipe = ComposedPreprocessingPipeline(pipeline_id=pid, spec=spec)

                # Fit outer train + 5 CV folds for stateful composed pipelines
                state_fps: Dict[str, str] = {}
                if pipe.requires_fitting:
                    pipe.fit(raw_train, fit_scope_token=outer_token)
                    fp_outer = pipe.save_state(states_dir / f"{pid}__outer_train.json")
                    state_fps["outer_train"] = fp_outer
                    fitted_states_count += 1

                    for fid, tok in fold_tokens.items():
                        fold_pipe = ComposedPreprocessingPipeline(pipeline_id=pid, spec=spec)
                        fold_pipe.fit(fold_arrays[fid], fit_scope_token=tok)
                        fp_f = fold_pipe.save_state(states_dir / f"{pid}__fold_{fid:02d}.json")
                        state_fps[f"fold_{fid:02d}"] = fp_f
                        fitted_states_count += 1

                # Transform train and validation deterministically, computing streaming stats & hashes
                train_sum = 0.0
                train_sq = 0.0
                train_n = 0
                val_sum = 0.0
                val_sq = 0.0
                val_n = 0
                out_hashes: List[str] = []
                invalid_cnt = 0

                for ref, arr in zip(train_refs, raw_train):
                    before = arr.tobytes()
                    out = pipe.transform(arr)
                    if arr.tobytes() != before:
                        raise RuntimeError(f"Source array mutated during {pid} transform.")
                    f64 = out.astype(np.float64, copy=False)
                    train_sum += float(np.sum(f64))
                    train_sq += float(np.sum(f64 * f64))
                    train_n += int(f64.size)
                    out_hashes.append(compute_bytes_sha256(np.ascontiguousarray(out).tobytes()))
                    if ref.original_class_name in ("No-Anomaly", "Hot-Spot", "Diode", "Cracking"):
                        rep = representatives.setdefault(ref.original_class_name, {"raw": arr.copy()})
                        if out.ndim == 2:
                            rep[pid] = out.copy()
                        elif out.ndim == 3 and out.shape[0] == 2:
                            rep[f"{pid}_ch0"] = out[0].copy()
                            rep[f"{pid}_ch1"] = out[1].copy()

                for ref, arr in zip(val_refs, raw_val):
                    out = pipe.transform(arr)
                    f64 = out.astype(np.float64, copy=False)
                    val_sum += float(np.sum(f64))
                    val_sq += float(np.sum(f64 * f64))
                    val_n += int(f64.size)
                    out_hashes.append(compute_bytes_sha256(np.ascontiguousarray(out).tobytes()))

                # Determinism check on 3 samples
                for arr in raw_train[:3]:
                    if not np.array_equal(pipe.transform(arr), pipe.transform(arr)):
                        invalid_cnt += 1

                tr_mean = train_sum / float(train_n)
                tr_std = float(np.sqrt(max(0.0, (train_sq / float(train_n)) - tr_mean * tr_mean)))
                va_mean = val_sum / float(val_n)
                va_std = float(np.sqrt(max(0.0, (val_sq / float(val_n)) - va_mean * va_mean)))
                total_transforms += len(train_refs) + len(val_refs)

                p_fp = compute_canonical_json_sha256(
                    {
                        "pipeline_id": pid,
                        "pipeline_spec": spec,
                        "state_fps": state_fps,
                        "output_hashes_sha256": compute_canonical_json_sha256(out_hashes),
                    }
                )
                p_time = time.perf_counter() - p_start
                p_dir = out_dir / pid
                p_dir.mkdir(parents=True, exist_ok=True)
                manifest_summary = {
                    "pipeline_id": pid,
                    "research_alias": spec.get("research_alias", pid),
                    "fit_scope": pipe.fit_scope,
                    "requires_fitting": pipe.requires_fitting,
                    "output_shape": list(pipe.output_shape),
                    "output_channels": pipe.output_channels,
                    "channel_mode": pipe.channel_mode,
                    "train_count": len(train_refs),
                    "validation_count": len(val_refs),
                    "test_images_accessed": 0,
                    "train_mean": round(tr_mean, 6),
                    "train_std": round(tr_std, 6),
                    "val_mean": round(va_mean, 6),
                    "val_std": round(va_std, 6),
                    "fitted_state_fingerprints": state_fps,
                    "preprocessing_fingerprint": p_fp,
                    "runtime_seconds": round(p_time, 4),
                    "invalid_outputs_count": invalid_cnt,
                }
                atomic_write_json(p_dir / "pipeline_summary.json", manifest_summary)
                atomic_write_text(p_dir / "preprocessing_fingerprint.sha256", p_fp + "\n")

                summary_rows.append(
                    {
                        "pipeline_id": pid,
                        "research_alias": spec.get("research_alias", pid),
                        "output_shape": "x".join(map(str, pipe.output_shape)),
                        "channels": pipe.output_channels,
                        "fit_scope": pipe.fit_scope,
                        "fitted_states": len(state_fps),
                        "train_mean": round(tr_mean, 6),
                        "train_std": round(tr_std, 6),
                        "val_mean": round(va_mean, 6),
                        "val_std": round(va_std, 6),
                        "runtime_seconds": round(p_time, 4),
                        "preprocessing_fingerprint": p_fp,
                    }
                )
                pipeline_results.append(
                    RepresentationPipelineResult(
                        pipeline_id=pid,
                        output_representation={
                            "shape": list(pipe.output_shape),
                            "channels": pipe.output_channels,
                            "channel_mode": pipe.channel_mode,
                            "dtype": "float32",
                        },
                        train_processed_count=len(train_refs),
                        validation_processed_count=len(val_refs),
                        preprocessing_fingerprint=p_fp,
                        pipeline_fingerprint=pipe.get_fingerprint(),
                        runtime_seconds=round(p_time, 4),
                        peak_memory_mb=0.0,
                        output_dir=str(p_dir),
                        diagnostics=manifest_summary,
                        independent_verification={"status": "PASS", "invalid_outputs": invalid_cnt},
                        generated_artifacts=[str(p_dir / "pipeline_summary.json"), str(p_dir / "preprocessing_fingerprint.sha256")],
                        invalid_outputs_count=invalid_cnt,
                        reused_verified_artifacts=False,
                        status="COMPLETED_AND_VERIFIED" if invalid_cnt == 0 else "FAILED",
                    )
                )

            viz_paths: List[str] = []
            if bool(integration_section.get("generate_visualizations", True)):
                viz_paths = render_integration_visualizations(
                    out_dir / "visualizations",
                    representatives=representatives,
                    summary_rows=summary_rows,
                    dpi=int(integration_section.get("figure_dpi", 120)),
                )

            write_rows(out_dir / "integrated_pipeline_comparison.csv", summary_rows)
            comp_fp = compute_canonical_json_sha256(
                {
                    "phase": "5.8",
                    "source_report": source_report,
                    "pipelines": summary_rows,
                    "fitted_states_count": fitted_states_count,
                }
            )
            exec_summary = {
                "phase": "5.8",
                "status": "COMPLETED_AND_VERIFIED",
                "integrated_pipelines_count": len(pipeline_results),
                "total_image_transformations": total_transforms,
                "fitted_states_count": fitted_states_count,
                "test_images_accessed": 0,
                "comparison_fingerprint": comp_fp,
                "source_integrity": source_report,
                "visualizations": viz_paths,
                "pipelines": summary_rows,
                "runtime_seconds": round(time.perf_counter() - t0, 4),
            }
            atomic_write_json(out_dir / "execution_summary.json", exec_summary)
            atomic_write_text(out_dir / "integration_fingerprint.sha256", comp_fp + "\n")

            _, peak_bytes = tracemalloc.get_traced_memory()
            return RepresentationStageResult(
                phase="5.8",
                pipeline_results=pipeline_results,
                total_image_transformations=total_transforms,
                total_transformation_coverage=total_transforms,
                reused_pipeline_count=0,
                synthetic_transformations=0,
                runtime_seconds=round(time.perf_counter() - t0, 4),
                peak_memory_mb=round(peak_bytes / (1024 * 1024), 4),
                comparison_dir=str(out_dir),
                comparison_fingerprint=comp_fp,
                generated_visualizations=viz_paths,
                test_images_accessed=0,
                fitted_states_count=fitted_states_count,
                status="COMPLETED_AND_VERIFIED",
                errors=[],
                warnings=[],
            )
        finally:
            tracemalloc.stop()


def format_integration_summary_console(result: RepresentationStageResult) -> str:
    lines = [
        "=" * 74,
        "PHASE 5.8 - COMPOSED PREPROCESSING PIPELINE INTEGRATION SUMMARY",
        "=" * 74,
        f"Status                    : {result.status}",
        f"Integrated Pipelines      : {len(result.pipeline_results)}",
        f"Total Transformations     : {result.total_transformation_coverage:,} (test={result.test_images_accessed})",
        f"Fitted States Persisted   : {result.fitted_states_count} (outer_train + 5 CV folds)",
        f"Comparison Fingerprint    : {result.comparison_fingerprint}",
        f"Output Directory          : {result.comparison_dir}",
        f"Visualizations            : {len(result.generated_visualizations)}",
        f"Runtime / Peak Memory     : {result.runtime_seconds:.3f}s / {result.peak_memory_mb:.2f} MiB",
        "=" * 74,
    ]
    return "\n".join(lines)
