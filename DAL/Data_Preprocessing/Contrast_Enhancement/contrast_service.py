"""Phase 5.3 service invoked exclusively through the existing preprocessing/DAL cores."""
from dataclasses import asdict
from pathlib import Path
import time
import tracemalloc
import cv2
import numpy as np
from Contracts.feature_contracts import ContrastComparisonResult,ContrastPipelineResult
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management.pipeline_builder import build_contrast_pipeline
from DAL.Data_Preprocessing.Pipeline_Management.pipeline_executor import execute_contrast_partition
from DAL.Data_Preprocessing.Normalization.normalization_statistics import compute_float_array_statistics
from Utilities.hashing import compute_canonical_json_sha256
from Utilities.io_utils import atomic_write_json
from Utilities.phase_guard import assert_phase_approved
from .contrast_artifact_repository import (
    verify_dependencies,bundle_identity,load_contrast_bundle,persist_contrast_bundle,preprocessing_fingerprint,
)
from .contrast_information_analysis import analyze_training


def plot_samples(outputs,representatives,low_index):
    return {'rep_12':{name:outputs[i].copy() for name,i in representatives.items()},
            'low_contrast':outputs[low_index].copy(),
            'histogram_samples':outputs.ravel()[::max(1,outputs.size//25000)].copy()}


class ContrastService:
    def execute(self,acq_config,config,target_pipelines=None,progress_callback=None):
        assert_phase_approved('5.3')
        start=time.perf_counter();cb=progress_callback or (lambda message:None)
        tracemalloc.start();threads=cv2.getNumThreads();cv2.setNumThreads(1)
        try:
            selected=list(config.active_pipelines if target_pipelines is None else target_pipelines)
            if not selected or len(selected)!=len(set(selected)):
                raise ValueError('Contrast selection must be nonempty and unique.')
            registry=PipelineRegistry(Path(config.source.pipelines_config_path))
            operations={pid:build_contrast_pipeline(config,pid,registry) for pid in selected}
            cb('Verifying original sources, P0, seven normalization bundles and eighteen fitted states...')
            loader,bundle,source_fps,source_report=verify_dependencies(acq_config,config,registry)
            base=Path(config.source.output_preprocessing_root)/config.source.dataset_version
            cached={};identities={}
            for pid,(op,entry) in operations.items():
                identity=bundle_identity(config,entry,op,source_fps);identities[pid]=identity
                cached[pid]=load_contrast_bundle(base/pid,identity,bundle.train_refs,bundle.validation_refs)
            cb('Loading verified training and validation uint8 images once; test decoding remains blocked...')
            raw={part:np.stack([array for _,array in loader.iter_partition_samples(part)])
                 for part in ('train','validation')}
            for batch in raw.values():batch.setflags(write=False)
            reps={}
            for i,ref in enumerate(bundle.train_refs):reps.setdefault(ref.original_class_name,i)
            raw_std=raw['train'].std(axis=(1,2),dtype=np.float64)
            low_index=int(np.argmin(raw_std));low_ids=set(np.flatnonzero(raw_std<=np.percentile(raw_std,10)).tolist())
            p0=(raw['train'].astype(np.float64)/255).astype(np.float32)
            reference=analyze_training('P0_raw_baseline',raw['train'],p0,bundle.train_refs,config,low_ids)
            reference['visual_samples']=plot_samples(p0,reps,low_index)
            reference['display_label']='P0 display /255; stored P0 remains raw DN'
            del p0
            results=[];payloads={}
            for pid,(op,entry) in operations.items():
                if cached[pid] is not None and config.reuse_verified_artifacts:
                    cb(f'{pid}: reusing verified output manifests and diagnostics (zero new transformations).')
                    payload=cached[pid]
                else:
                    cb(f'{pid}: transforming {len(bundle.train_refs)} train + {len(bundle.validation_refs)} validation images independently...')
                    tick=time.perf_counter();manifest=[];numerical=[];statistics={};training_payload=None
                    for partition,refs in (('train',bundle.train_refs),('validation',bundle.validation_refs)):
                        outputs,rows,checks=execute_contrast_partition(op,pid,refs,raw[partition])
                        manifest.extend(rows);numerical.extend(checks)
                        statistics[partition]=compute_float_array_statistics(outputs)
                        if partition=='train':
                            training_payload=analyze_training(pid,raw[partition],outputs,refs,config,low_ids,op)
                            training_payload['visual_samples']=plot_samples(outputs,reps,low_index)
                        del outputs
                    fp=preprocessing_fingerprint(identities[pid],manifest)
                    runtime=time.perf_counter()-tick
                    result=ContrastPipelineResult(pid,op.operation_id,dict(op.params),len(bundle.train_refs),len(bundle.validation_refs),
                        [min(statistics[p]['min'] for p in statistics),max(statistics[p]['max'] for p in statistics)],
                        statistics['train'],statistics['validation'],training_payload['diagnostics'],0,len(manifest),
                        entry.pipeline_fingerprint,fp,round(runtime,6),tracemalloc.get_traced_memory()[1]/1024**2,
                        str(base/pid),[])
                    payload=persist_contrast_bundle(base/pid,identities[pid],op,entry,manifest,numerical,
                        {**training_payload,'result':result},bundle.test_access_audit)
                    del manifest,numerical
                results.append(payload['result']);payloads[pid]=payload
            comparison=base/'contrast_enhancement_comparison'
            if set(selected)!=set(config.active_pipelines):
                comparison=comparison/'selected'/('__'.join(selected))
            from .contrast_reporter import report_comparison
            artifacts=report_comparison(comparison,results,payloads,reference,source_report)
            plots=[]
            if config.generate_visualizations:
                cb('Rendering fourteen deterministic training-only contrast comparisons...')
                from Visualization.visualization_core import VisualizationCore
                plots=VisualizationCore().render_phase5_3_contrast_visualizations(
                    comparison/'visualizations',payloads,reference,
                    {name:bundle.train_refs[i].original_image_id for name,i in reps.items()},
                    config.visualization_settings)
            fingerprint=compute_canonical_json_sha256({r.pipeline_id:r.preprocessing_fingerprint for r in results})
            result=ContrastComparisonResult(results,
                sum(r.train_processed_count+r.validation_processed_count for r in results if not r.reused_verified_artifacts),
                sum(r.train_processed_count+r.validation_processed_count for r in results),
                sum(r.reused_verified_artifacts for r in results),0,0,fingerprint,str(comparison),artifacts,plots,
                round(time.perf_counter()-start,6),tracemalloc.get_traced_memory()[1]/1024**2)
            atomic_write_json(comparison/'execution_summary.json',asdict(result))
            return result
        finally:
            cv2.setNumThreads(threads);tracemalloc.stop()


def format_contrast_summary_console(result):
    rows=['PHASE 5.3 INDEPENDENT CONTRAST ENHANCEMENT',f'Status: {result.status}',
          f'Configurations: {len(result.pipeline_results)}; new transformations: {result.total_image_transformations:,}; '
          f'coverage: {result.total_transformation_coverage:,}; reused: {result.reused_pipeline_count}',
          f'Test accesses: {result.test_images_accessed}; fitted states: {result.fitted_states_count}']
    rows.extend(f'{r.pipeline_id}: train={r.train_processed_count}, validation={r.validation_processed_count}, '
                f'range={r.output_range}, invalid={r.invalid_outputs_count}, reused={r.reused_verified_artifacts}' for r in result.pipeline_results)
    rows.extend([f'Comparison fingerprint: {result.comparison_fingerprint}',
                 f'Runtime: {result.runtime_seconds:.3f}s; process peak traced memory: {result.peak_memory_mb:.3f} MiB',
                 f'Artifacts: {result.comparison_dir}'])
    return '\n'.join(rows)
