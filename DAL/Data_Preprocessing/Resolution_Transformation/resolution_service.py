"""Streaming output evaluation; only bounded training representatives are retained."""
from pathlib import Path
from dataclasses import asdict
import time,tracemalloc
import numpy as np
from Contracts.feature_contracts import RepresentationPipelineResult,RepresentationStageResult
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management import representation_artifact_repository as repo
from Utilities.resolution_reference import resolution_reference,ABSOLUTE_TOLERANCE_DN
from Utilities.hashing import compute_canonical_json_sha256
from Utilities.io_utils import atomic_write_json
from Utilities.phase_guard import assert_phase_approved
from .resolution_configuration import build_resolution,verify_dependencies,identity
from .resolution_operations import validity_mask
from .synthetic_validation import run_synthetic,check_output

def aggregate(records):
    return {'samples':len(records),'mean_content_intensity':float(np.mean([r['content_mean'] for r in records])),
        'mean_content_std':float(np.mean([r['content_std'] for r in records])),
        'minimum':min(r['minimum'] for r in records),'maximum':max(r['maximum'] for r in records),
        'images_with_out_of_dn_range':sum(r['out_of_dn_range_pixels']>0 for r in records),
        'out_of_dn_range_pixels':sum(r['out_of_dn_range_pixels'] for r in records)}

class ResolutionService:
    def execute(self,acq,config,target_pipelines=None,progress_callback=None):
        assert_phase_approved('5.7');tick=time.perf_counter();cb=progress_callback or (lambda _:None);tracemalloc.start()
        try:
            selected=list(config.active_pipelines if target_pipelines is None else target_pipelines)
            if not selected or len(selected)!=len(set(selected)):raise ValueError('Select unique nonempty resolution pipelines.')
            registry=PipelineRegistry(Path(config.source.pipelines_config_path));ops={pid:build_resolution(config,pid,registry) for pid in selected}
            cb('Verifying original sources and all 38 earlier pipelines before resolution processing...')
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
                    payload=cached[pid];cb(pid+': verified reuse, zero new transformations.')
                else:
                    cb(pid+': one output at a time; independent float64 interpolation reference.')
                    start=time.perf_counter();rows=[];numerical=[];training=[];visual={};valid=validity_mask(op.output_representation)
                    mask_hash=repo.array_hash(valid);exact=0;maximum_error=0.
                    for part,refs in [('train',bundle.train_refs),('validation',bundle.validation_refs)]:
                        for ref,x in zip(refs,raw[part]):
                            before=x.tobytes();output=op.transform(x);reference=resolution_reference(x,pid);check=check_output(x,output,reference,op)
                            if x.tobytes()!=before:raise RuntimeError('Resolution input mutation')
                            exact+=check['exact_reference_hash'];maximum_error=max(maximum_error,check['maximum_absolute_error_dn'])
                            row=repo.manifest_row(ref,pid,output,op.output_representation)
                            row.update({'validity_mask_sha256':mask_hash,'valid_content_pixels':int(valid.sum()),'padding_pixels':int((~valid).sum()),
                                'output_bytes':output.nbytes,'minimum':float(output.min()),'maximum':float(output.max())});rows.append(row)
                            numerical.append({'original_sample_id':ref.original_sample_id,'partition':part,**check,
                                'production_sha256':row['output_sha256'],'input_immutable':True,'validity_mask_sha256':mask_hash})
                            if part=='train':
                                content=output[valid]
                                training.append({'pipeline_id':pid,'original_sample_id':ref.original_sample_id,'class_name':ref.original_class_name,
                                    'content_mean':float(np.mean(content,dtype=np.float64)),'content_std':float(np.std(content,dtype=np.float64)),
                                    'minimum':row['minimum'],'maximum':row['maximum'],'out_of_dn_range_pixels':int(np.sum((content<0)|(content>255)))})
                                if ref.original_class_name not in visual:
                                    visual[ref.original_class_name]={'sample_id':ref.original_sample_id,'input':x.copy(),'output':output.copy()}
                    synthetic=run_synthetic(pid,op);synthetic_count+=len(synthetic['records'])
                    diagnostics={'training_only':True,**aggregate(training),'output_bytes_per_image':int(np.prod(op.shape)*4),
                        'native_float32_bytes':3840,'output_to_native_float32_ratio':float(np.prod(op.shape)/960),
                        'valid_content_pixels':int(valid.sum()),'padding_pixels':int((~valid).sum()),'full_array_collection_persisted':False,
                        'maximum_transformed_batch_size':1,'representative_training_arrays_retained':len(visual)}
                    per_class=[{'pipeline_id':pid,'class_name':name,**aggregate([r for r in training if r['class_name']==name])} for name in sorted(visual)]
                    verification={'status':'PASS','outputs_verified':len(rows),'exact_reference_hashes':exact,'tolerance_only_outputs':len(rows)-exact,
                        'maximum_absolute_error_dn':maximum_error,'absolute_tolerance_dn':ABSOLUTE_TOLERANCE_DN,'relative_tolerance':0.,'exact_repeatability_checks':len(rows)}
                    result=RepresentationPipelineResult(pid,op.output_representation,len(bundle.train_refs),len(bundle.validation_refs),
                        repo.fingerprint(identities[pid],rows),entry.pipeline_fingerprint,time.perf_counter()-start,
                        tracemalloc.get_traced_memory()[1]/1024**2,str(base/pid),diagnostics,verification)
                    payload=repo.persist_bundle(base/pid,identities[pid],[op],entry,rows,numerical,
                        {'result':result,'training_records':training,'per_class':per_class,'visual':visual,'synthetic':synthetic,
                         'validity_mask_sha256':mask_hash,'validity_convention':'True only inside the exclusive content rectangle; zero outside; reconstruct from representation metadata.'},
                        bundle.test_access_audit,{'passed':True,'dataset_fits':0,'fit_scope':'stateless','fitted_states':0})
                payloads[pid]=payload;results.append(payload['result'])
            comparison=base/'resolution_comparison'
            if set(selected)!=set(config.active_pipelines):comparison=comparison/'selected'/('__'.join(selected))
            from .resolution_reporter import report_comparison
            plots=report_comparison(comparison,payloads,source,config.settings)
            result=RepresentationStageResult('5.7',results,sum(r.train_processed_count+r.validation_processed_count for r in results if not r.reused_verified_artifacts),
                sum(r.train_processed_count+r.validation_processed_count for r in results),sum(r.reused_verified_artifacts for r in results),
                synthetic_count,time.perf_counter()-tick,tracemalloc.get_traced_memory()[1]/1024**2,str(comparison),
                compute_canonical_json_sha256({r.pipeline_id:r.preprocessing_fingerprint for r in results}),plots)
            atomic_write_json(comparison/'execution_summary.json',asdict(result));return result
        finally:tracemalloc.stop()
