"""Phase 5.4 service inside DALCore/PreprocessingCore; no additional application entry."""
from dataclasses import asdict
from pathlib import Path
import time
import tracemalloc
import cv2
import numpy as np
from Contracts.feature_contracts import NoiseReductionPipelineResult,NoiseReductionComparisonResult
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management.noise_pipeline_builder import build_noise_pipeline
from DAL.Data_Preprocessing.Pipeline_Management.pipeline_executor import execute_contrast_partition
from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_service import plot_samples
from DAL.Data_Preprocessing.Normalization.normalization_statistics import compute_float_array_statistics
from Utilities.hashing import compute_canonical_json_sha256
from Utilities.io_utils import atomic_write_json
from Utilities.phase_guard import assert_phase_approved
from .noise_reduction_artifact_repository import verify_dependencies,bundle_identity,load_noise_bundle,persist_noise_bundle,preprocessing_fingerprint
from .noise_reduction_metrics import analyze_training
from .synthetic_validation import run_synthetic

class NoiseReductionService:
    def execute(self,acq,config,target_pipelines=None,progress_callback=None):
        assert_phase_approved('5.4');start=time.perf_counter();cb=progress_callback or (lambda message:None)
        tracemalloc.start();threads=cv2.getNumThreads();cv2.setNumThreads(1)
        try:
            selected=list(config.active_pipelines if target_pipelines is None else target_pipelines)
            if not selected or len(selected)!=len(set(selected)):raise ValueError('Select nonempty unique denoising pipelines.')
            registry=PipelineRegistry(Path(config.source.pipelines_config_path))
            operations={pid:build_noise_pipeline(config,pid,registry) for pid in selected}
            cb('Verifying original sources, P0, seven normalization bundles, eighteen states and nine contrast bundles...')
            loader,bundle,fps,source_report=verify_dependencies(acq,config,registry)
            base=Path(config.source.output_preprocessing_root)/config.source.dataset_version;identities={};cached={}
            for pid,(op,entry) in operations.items():
                identities[pid]=bundle_identity(config,entry,op,fps)
                cached[pid]=load_noise_bundle(base/pid,identities[pid],bundle.train_refs,bundle.validation_refs)
            cb('Loading authorized native uint8 images; test decoding remains blocked...')
            raw={part:np.stack([image for _,image in loader.iter_partition_samples(part)]) for part in ('train','validation')}
            for batch in raw.values():batch.setflags(write=False)
            representatives={}
            for i,ref in enumerate(bundle.train_refs):representatives.setdefault(ref.original_class_name,i)
            low_index=int(np.argmin(raw['train'].std(axis=(1,2),dtype=np.float64)))
            p0=raw['train'].astype(np.float32)
            reference=analyze_training('P0_raw_baseline',raw['train'],p0,bundle.train_refs,config)
            reference['visual_samples']=plot_samples(p0,representatives,low_index);del p0
            reference['synthetic']=run_synthetic('P0_raw_baseline',None,config.synthetic_validation)
            payloads={};results=[];synthetic_count=0
            for pid,(op,entry) in operations.items():
                if cached[pid] is not None and config.reuse_verified_artifacts:
                    cb(pid+': verified bundle reuse; zero new real or denoising synthetic transformations.')
                    payload=cached[pid]
                else:
                    cb(f'{pid}: independently transforming {len(bundle.train_refs)} train + {len(bundle.validation_refs)} validation images...')
                    tick=time.perf_counter();manifest=[];numerical=[];statistics={}
                    for partition,refs in (('train',bundle.train_refs),('validation',bundle.validation_refs)):
                        # The shared executor is operation-polymorphic despite its historical name.
                        outputs,rows,checks=execute_contrast_partition(op,pid,refs,raw[partition])
                        manifest.extend(rows);numerical.extend(checks);statistics[partition]=compute_float_array_statistics(outputs)
                        if partition=='train':
                            training=analyze_training(pid,raw[partition],outputs,refs,config)
                            training['visual_samples']=plot_samples(outputs,representatives,low_index)
                        del outputs
                    synthetic=run_synthetic(pid,op,config.synthetic_validation);synthetic_count+=len(synthetic['restoration'])
                    fp=preprocessing_fingerprint(identities[pid],manifest)
                    result=NoiseReductionPipelineResult(pid,op.operation_id,dict(op.params),len(bundle.train_refs),len(bundle.validation_refs),
                        [min(s['min'] for s in statistics.values()),max(s['max'] for s in statistics.values())],
                        statistics['train'],statistics['validation'],training['diagnostics'],0,len(manifest),entry.pipeline_fingerprint,fp,
                        round(time.perf_counter()-tick,6),tracemalloc.get_traced_memory()[1]/1024**2,str(base/pid),[])
                    payload=persist_noise_bundle(base/pid,identities[pid],op,entry,manifest,numerical,
                        {**training,'synthetic':synthetic,'result':result},bundle.test_access_audit)
                    del manifest,numerical
                results.append(payload['result']);payloads[pid]=payload
            comparison=base/'noise_reduction_comparison'
            if set(selected)!=set(config.active_pipelines):comparison=comparison/'selected'/('__'.join(selected))
            from .noise_reduction_reporter import report_comparison
            artifacts=report_comparison(comparison,results,payloads,reference,source_report);plots=[]
            if config.generate_visualizations:
                cb('Rendering sixteen figures, separating training examples from synthetic references...')
                from Visualization.visualization_core import VisualizationCore
                plots=VisualizationCore().render_phase5_4_noise_visualizations(comparison/'visualizations',payloads,reference,
                    {name:bundle.train_refs[i].original_image_id for name,i in representatives.items()},config.visualization_settings)
            result=NoiseReductionComparisonResult(results,
                sum(r.train_processed_count+r.validation_processed_count for r in results if not r.reused_verified_artifacts),
                sum(r.train_processed_count+r.validation_processed_count for r in results),sum(r.reused_verified_artifacts for r in results),
                0,0,compute_canonical_json_sha256({r.pipeline_id:r.preprocessing_fingerprint for r in results}),str(comparison),artifacts,plots,
                round(time.perf_counter()-start,6),tracemalloc.get_traced_memory()[1]/1024**2,synthetic_transformations=synthetic_count)
            atomic_write_json(comparison/'execution_summary.json',asdict(result));return result
        finally:cv2.setNumThreads(threads);tracemalloc.stop()

def format_noise_summary(result):
    lines=['PHASE 5.4 INDEPENDENT NOISE REDUCTION',f'Status: {result.status}',
           f'Configurations: {len(result.pipeline_results)}; new real transformations: {result.total_image_transformations:,}; '
           f'coverage: {result.total_transformation_coverage:,}; reused: {result.reused_pipeline_count}',
           f'New isolated synthetic outputs: {result.synthetic_transformations}; test accesses: {result.test_images_accessed}; dataset fits: {result.fitted_states_count}']
    lines.extend(f'{r.pipeline_id}: train={r.train_processed_count}, validation={r.validation_processed_count}, '
                 f'range={r.output_range}, invalid={r.invalid_outputs_count}, reused={r.reused_verified_artifacts}' for r in result.pipeline_results)
    lines.extend([f'Fingerprint: {result.comparison_fingerprint}',f'Runtime: {result.runtime_seconds:.3f}s; peak traced: {result.peak_memory_mb:.3f} MiB',
                  f'Artifacts: {result.comparison_dir}'])
    return '\n'.join(lines)
