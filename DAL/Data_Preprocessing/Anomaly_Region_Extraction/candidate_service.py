"""Independent candidate extraction through the existing loader and authoritative Core."""
from dataclasses import asdict
from pathlib import Path
import time,tracemalloc
import numpy as np
from Contracts.feature_contracts import RepresentationPipelineResult,RepresentationStageResult
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management import representation_artifact_repository as repo
from Utilities.candidate_reference import candidate_reference,component_reference
from Utilities.hashing import compute_canonical_json_sha256
from Utilities.io_utils import atomic_write_json
from Utilities.phase_guard import assert_phase_approved
from .candidate_configuration import build_candidate,verify_dependencies,identity
from .components import connected_components,pack_mask
from .synthetic_validation import run_synthetic

def aggregate(rows):
    return {'samples':len(rows),'mean_coverage':float(np.mean([r['coverage'] for r in rows])),
        'empty_fraction':float(np.mean([r['candidate_pixels']==0 for r in rows])),
        'mean_components_4':float(np.mean([r['components_4'] for r in rows])),
        'mean_components_8':float(np.mean([r['components_8'] for r in rows])),
        'multiple_component_fraction':float(np.mean([r['components_8']>1 for r in rows])),
        'small_components_retained':sum(r['components_1_to_4_pixels'] for r in rows),
        'constant_inputs':sum(r['constant_input'] for r in rows)}

class CandidateService:
    def execute(self,acq,config,target_pipelines=None,progress_callback=None):
        assert_phase_approved('5.6');tick=time.perf_counter();cb=progress_callback or (lambda _:None);tracemalloc.start()
        try:
            selected=list(config.active_pipelines if target_pipelines is None else target_pipelines)
            if not selected or len(selected)!=len(set(selected)):raise ValueError('Select unique nonempty candidate pipelines.')
            registry=PipelineRegistry(Path(config.source.pipelines_config_path));ops={pid:build_candidate(config,pid,registry) for pid in selected}
            cb('Verifying original sources and all 31 earlier independent bundles before candidate extraction...')
            loader,bundle,fps,source=verify_dependencies(acq,config,registry);base=Path(config.source.output_preprocessing_root)/config.source.dataset_version
            identities={pid:identity(config,entry,op,fps) for pid,(op,entry) in ops.items()}
            cached={pid:repo.load_bundle(base/pid,identities[pid],bundle.train_refs,bundle.validation_refs) for pid in selected}
            raw=None
            if any(p is None or not config.settings['reuse_verified_artifacts'] for p in cached.values()):
                raw={part:np.stack([x for _,x in loader.iter_partition_samples(part)]) for part in ('train','validation')}
                for batch in raw.values():batch.setflags(write=False)
            payloads={};results=[];synthetic_count=0
            for pid,(op,entry) in ops.items():
                if cached[pid] is not None and config.settings['reuse_verified_artifacts']:
                    payload=cached[pid];cb(pid+': verified reuse; zero new transformations.')
                else:
                    cb(pid+': native boolean masks, independent mask references and both component connectivities.')
                    started=time.perf_counter();rows=[];numerical=[];training=[];visual={};reference_count=0
                    for part,refs in [('train',bundle.train_refs),('validation',bundle.validation_refs)]:
                        for ref,x in zip(refs,raw[part]):
                            before=x.tobytes();mask=op.transform(x);reference=candidate_reference(x,pid)
                            if mask.tobytes()!=op.transform(x).tobytes() or x.tobytes()!=before:raise RuntimeError('Candidate nondeterminism or input mutation')
                            if not np.array_equal(mask,reference):raise RuntimeError('Independent candidate disagreement: '+ref.original_sample_id)
                            row=repo.manifest_row(ref,pid,mask,op.output_representation);row['packed_mask_hex']=pack_mask(mask)
                            for connectivity in (4,8):
                                labels,count=connected_components(mask,connectivity);expected,expected_count=component_reference(reference,connectivity)
                                if count!=expected_count or not np.array_equal(labels,expected):raise RuntimeError('Independent connectivity disagreement')
                                row['components_'+str(connectivity)]=count;row['component_labels_'+str(connectivity)+'_sha256']=repo.array_hash(labels)
                            reference_count+=1;row['candidate_pixels']=int(mask.sum());rows.append(row)
                            numerical.append({'original_sample_id':ref.original_sample_id,'partition':part,'exact_reference':True,
                                'reference_sha256':repo.array_hash(reference),
                                'exact_repeatability':True,'input_immutable':True,'components_4_exact':True,'components_8_exact':True,'valid':True})
                            if part=='train':
                                sizes=np.bincount(labels.ravel())[1:]
                                training.append({'pipeline_id':pid,'original_sample_id':ref.original_sample_id,'class_name':ref.original_class_name,
                                    'candidate_pixels':row['candidate_pixels'],'coverage':float(mask.mean()),'components_4':row['components_4'],
                                    'components_8':row['components_8'],'components_1_to_4_pixels':int(np.sum((sizes>=1)&(sizes<=4))),
                                    'constant_input':bool(x.min()==x.max())})
                                visual.setdefault(ref.original_class_name,{'sample_id':ref.original_sample_id,'input':x.copy(),'mask':mask.copy()})
                    synthetic=run_synthetic(pid,op);synthetic_count+=len(synthetic['records'])
                    diagnostics={'training_only':True,'polarity':op.polarity,**aggregate(training)}
                    per_class=[{'pipeline_id':pid,'class_name':name,**aggregate([r for r in training if r['class_name']==name])} for name in sorted(visual)]
                    verification={'status':'PASS','mask_outputs':reference_count,'exact_reference_hashes':reference_count,
                        'component_label_outputs':2*reference_count,'exact_component_references':2*reference_count,
                        'exact_repeatability_checks':reference_count,'maximum_mask_error':0,'real_localization_metrics':0}
                    result=RepresentationPipelineResult(pid,op.output_representation,len(bundle.train_refs),len(bundle.validation_refs),
                        repo.fingerprint(identities[pid],rows),entry.pipeline_fingerprint,time.perf_counter()-started,
                        tracemalloc.get_traced_memory()[1]/1024**2,str(base/pid),diagnostics,verification)
                    payload=repo.persist_bundle(base/pid,identities[pid],[op],entry,rows,numerical,
                        {'result':result,'training_records':training,'per_class':per_class,'visual':visual,'synthetic':synthetic,
                         'component_convention':'4=orthogonal; 8=orthogonal+diagonal. IDs start at 1 by first raster-order member. No size/top-K filtering.',
                         'mask_reference_convention':'120 bytes, row-major native 40x24, little bit order, hex; labels reproducible from mask and connectivity.'},
                        bundle.test_access_audit,{'passed':True,'dataset_fits':0,'fit_scope':'stateless','fitted_states':0})
                payloads[pid]=payload;results.append(payload['result'])
            comparison=base/'candidate_region_comparison'
            if set(selected)!=set(config.active_pipelines):comparison=comparison/'selected'/('__'.join(selected))
            from .candidate_reporter import report_comparison
            plots=report_comparison(comparison,payloads,source,config.settings)
            result=RepresentationStageResult('5.6',results,sum(r.train_processed_count+r.validation_processed_count for r in results if not r.reused_verified_artifacts),
                sum(r.train_processed_count+r.validation_processed_count for r in results),sum(r.reused_verified_artifacts for r in results),
                synthetic_count,time.perf_counter()-tick,tracemalloc.get_traced_memory()[1]/1024**2,str(comparison),
                compute_canonical_json_sha256({r.pipeline_id:r.preprocessing_fingerprint for r in results}),plots)
            atomic_write_json(comparison/'execution_summary.json',asdict(result));return result
        finally:tracemalloc.stop()
