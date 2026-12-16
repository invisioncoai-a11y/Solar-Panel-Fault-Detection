"""Independent Phase 5.5 execution through existing Core, loader, executor and repositories."""
from dataclasses import asdict
from pathlib import Path
import time,tracemalloc
import cv2,numpy as np
from Contracts.feature_contracts import BackgroundPipelineResult,BackgroundComparisonResult
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management.background_pipeline_builder import build_background_pipeline
from DAL.Data_Preprocessing.Pipeline_Management.pipeline_executor import execute_contrast_partition
from DAL.Data_Preprocessing.Normalization.normalization_statistics import compute_float_array_statistics
from Utilities.hashing import compute_canonical_json_sha256
from Utilities.io_utils import atomic_write_json
from Utilities.phase_guard import assert_phase_approved
from .background_artifact_repository import verify_dependencies,bundle_identity,load_background_bundle,persist_background_bundle,preprocessing_fingerprint
from .background_metrics import analyze_training
from .synthetic_validation import run_synthetic

class BackgroundService:
    def execute(self,acq,config,target_pipelines=None,progress_callback=None):
        assert_phase_approved('5.5');start=time.perf_counter();cb=progress_callback or (lambda message:None)
        tracemalloc.start();threads=cv2.getNumThreads();cv2.setNumThreads(1)
        try:
            selected=list(config.active_pipelines if target_pipelines is None else target_pipelines)
            if not selected or len(selected)!=len(set(selected)):raise ValueError('Select nonempty unique background pipelines.')
            registry=PipelineRegistry(Path(config.source.pipelines_config_path))
            operations={pid:build_background_pipeline(config,pid,registry) for pid in selected}
            cb('Verifying original sources and all 25 previous pipeline bundles...')
            loader,bundle,fps,source=verify_dependencies(acq,config,registry)
            base=Path(config.source.output_preprocessing_root)/config.source.dataset_version
            identities={pid:bundle_identity(config,entry,op,fps) for pid,(op,entry) in operations.items()}
            cached={pid:load_background_bundle(base/pid,identities[pid],bundle.train_refs,bundle.validation_refs) for pid in selected}
            raw=None;representatives={};raw_examples={}
            if any(cached[pid] is None or not config.reuse_verified_artifacts for pid in selected):
                cb('Loading authorized native training/validation inputs; test remains locked.')
                raw={part:np.stack([x for _,x in loader.iter_partition_samples(part)]) for part in ('train','validation')}
                for batch in raw.values():batch.setflags(write=False)
                for i,ref in enumerate(bundle.train_refs):representatives.setdefault(ref.original_class_name,i)
                raw_examples={name:raw['train'][i].copy() for name,i in representatives.items()}
            payloads={};results=[];synthetic_count=0
            for pid,(op,entry) in operations.items():
                if cached[pid] is not None and config.reuse_verified_artifacts:
                    payload=cached[pid];cb(pid+': verified reuse, zero new transformations.')
                else:
                    cb(f'{pid}: {len(bundle.train_refs)} train + {len(bundle.validation_refs)} validation transformations.')
                    tick=time.perf_counter();manifest=[];numerical=[];stats={}
                    for partition,refs in [('train',bundle.train_refs),('validation',bundle.validation_refs)]:
                        outputs,rows,checks=execute_contrast_partition(op,pid,refs,raw[partition])
                        manifest.extend(rows);numerical.extend(checks);stats[partition]=compute_float_array_statistics(outputs)
                        if partition=='train':
                            training=analyze_training(pid,raw[partition],outputs,refs,op)
                            training['visual_samples']={name:outputs[i].copy() for name,i in representatives.items()}
                            training['raw_samples']=raw_examples
                            training['sample_ids']={name:bundle.train_refs[i].original_image_id for name,i in representatives.items()}
                        del outputs
                    synthetic=run_synthetic(pid,op);synthetic_count+=len(synthetic['records'])
                    fp=preprocessing_fingerprint(identities[pid],manifest)
                    result=BackgroundPipelineResult(pid,op.operation_id,dict(op.params),len(bundle.train_refs),len(bundle.validation_refs),
                        [min(s['min'] for s in stats.values()),max(s['max'] for s in stats.values())],stats['train'],stats['validation'],
                        training['diagnostics'],0,len(manifest),entry.pipeline_fingerprint,fp,round(time.perf_counter()-tick,6),
                        tracemalloc.get_traced_memory()[1]/1024**2,str(base/pid),[])
                    payload=persist_background_bundle(base/pid,identities[pid],op,entry,manifest,numerical,
                        {**training,'synthetic':synthetic,'result':result,'reconstruction_sign':op.reconstruction_sign},bundle.test_access_audit)
                    del manifest,numerical
                payloads[pid]=payload;results.append(payload['result'])
            comparison=base/'background_correction_comparison'
            if set(selected)!=set(config.active_pipelines):comparison=comparison/'selected'/('__'.join(selected))
            from .background_reporter import report_comparison
            artifacts=report_comparison(comparison,results,payloads,source);plots=[]
            if config.generate_visualizations:
                from Visualization.visualization_core import VisualizationCore
                plots=VisualizationCore().render_phase5_5_background_visualizations(comparison/'visualizations',payloads,config.visualization_settings)
            result=BackgroundComparisonResult(results,sum(r.train_processed_count+r.validation_processed_count for r in results if not r.reused_verified_artifacts),
                sum(r.train_processed_count+r.validation_processed_count for r in results),sum(r.reused_verified_artifacts for r in results),0,0,
                compute_canonical_json_sha256({r.pipeline_id:r.preprocessing_fingerprint for r in results}),str(comparison),artifacts,plots,
                round(time.perf_counter()-start,6),tracemalloc.get_traced_memory()[1]/1024**2,synthetic_transformations=synthetic_count)
            atomic_write_json(comparison/'execution_summary.json',asdict(result));return result
        finally:cv2.setNumThreads(threads);tracemalloc.stop()

def format_background_summary(result):
    return '\n'.join(['PHASE 5.5 INDEPENDENT BACKGROUND CORRECTION',f'Status: {result.status}',
        f'Configurations: {len(result.pipeline_results)}; coverage: {result.total_transformation_coverage}; new: {result.total_image_transformations}; reused: {result.reused_pipeline_count}',
        f'Synthetic outputs: {result.synthetic_transformations}; test decodes: {result.test_images_accessed}; dataset fits: {result.fitted_states_count}',
        f'Runtime: {result.runtime_seconds:.3f}s; peak Python-traced memory: {result.peak_memory_mb:.3f} MiB',f'Artifacts: {result.comparison_dir}'])
