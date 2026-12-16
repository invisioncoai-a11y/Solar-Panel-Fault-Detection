"""Phase 5.7 production, immutable reuse and independent all-output re-execution."""
from pathlib import Path
import hashlib,json,subprocess,sys,time,tracemalloc
import numpy as np
from Configuration.schema_validator import ConfigurationValidator
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management import representation_artifact_repository as repo
from DAL.Data_Preprocessing.Resolution_Transformation.resolution_configuration import build_resolution,identity,verify_dependencies
from DAL.Data_Preprocessing.Resolution_Transformation.resolution_operations import validity_mask
from Utilities.resolution_reference import resolution_reference,ABSOLUTE_TOLERANCE_DN
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'Results/phase5_7_implementation'
CMP=ROOT/'dataset/processed/preprocessing/clean_19972/resolution_comparison'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def snapshot(paths):return {p.relative_to(ROOT).as_posix():{'sha256':sha(p),'mtime_ns':p.stat().st_mtime_ns} for p in paths}

def audit_outputs(result):
    start=time.perf_counter();tracemalloc.start();v=ConfigurationValidator(ROOT);config=v.load_resolution_config();registry=PipelineRegistry(Path(config.source.pipelines_config_path))
    loader,bundle,fps,source=verify_dependencies(v.load_acquisition_config(),config,registry)
    raw={part:np.stack([x for _,x in loader.iter_partition_samples(part)]) for part in ('train','validation')}
    for batch in raw.values():batch.setflags(write=False)
    records=[]
    for r in result['pipeline_results']:
        directory=Path(r['output_dir']);pid=r['pipeline_id'];op,entry=build_resolution(config,pid,registry)
        payload=repo.load_bundle(directory,identity(config,entry,op,fps),bundle.train_refs,bundle.validation_refs);assert payload is not None
        rows=repo.read_rows(directory/'preprocessing_manifest.csv');checks=repo.read_rows(directory/'numerical_validation.csv');assert len(rows)==len(checks)==16970
        valid=validity_mask(op.output_representation);mask_hash=repo.array_hash(valid);count=exact=0;error=0.
        for row,check in zip(rows,checks):
            part=row['partition'];index=count if part=='train' else count-len(bundle.train_refs);x=raw[part][index]
            output=op.transform(x);reference=resolution_reference(x,pid);maximum=float(np.max(np.abs(output.astype(np.float64)-reference.astype(np.float64))))
            assert maximum<=ABSOLUTE_TOLERANCE_DN and maximum==float(check['maximum_absolute_error_dn'])
            assert repo.array_hash(output)==row['output_sha256']==check['production_sha256']
            assert repo.array_hash(reference)==check['reference_sha256']
            is_exact=repo.array_hash(output)==repo.array_hash(reference);assert str(is_exact)==check['exact_reference_hash']
            assert row['validity_mask_sha256']==check['validity_mask_sha256']==mask_hash
            assert int(row['valid_content_pixels'])==int(valid.sum()) and int(row['padding_pixels'])==int((~valid).sum())
            assert row['original_sample_id']==check['original_sample_id'] and row['partition']==check['partition']
            assert all(check[k]=='True' for k in ('exact_repeatability','input_immutable','valid'))
            count+=1;exact+=is_exact;error=max(error,maximum)
        records.append({'pipeline_id':pid,'production_hashes_recomputed':count,'independent_reference_hashes_recomputed':count,
            'exact_reference_hashes':exact,'tolerance_only_outputs':count-exact,'maximum_absolute_error_dn':error,
            'preprocessing_fingerprint':payload['result'].preprocessing_fingerprint})
        print(pid,records[-1],flush=True)
    audit={'status':'PASS','outputs_verified':sum(r['production_hashes_recomputed'] for r in records),
        'exact_reference_hashes':sum(r['exact_reference_hashes'] for r in records),'tolerance_only_outputs':sum(r['tolerance_only_outputs'] for r in records),
        'maximum_absolute_error_dn':max(r['maximum_absolute_error_dn'] for r in records),'absolute_tolerance_dn':ABSOLUTE_TOLERANCE_DN,
        'relative_tolerance':0.,'pipelines':records,'runtime_seconds':time.perf_counter()-start,'peak_traced_mib':tracemalloc.get_traced_memory()[1]/1024**2,
        'authorized_native_image_decodes':16970,'experimental_test_image_decodes':0,'source_integrity':source,
        'method':'Separate execution re-decodes authorized native images, recomputes production hashes and independent float64 interpolation references, then verifies all persisted bindings and validity-mask metadata.'}
    tracemalloc.stop();(OUT/'output_verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')

def main():
    checks=read(OUT/'stage_tests.json');assert checks['exit_code']==0 and checks['passed']==checks['tests_discovered']==26
    assert read(ROOT/'Results/phase5_6_implementation/final_acceptance.json')['status']=='PASS'
    mode=sys.argv[1];assert mode in ('initial','reuse','audit')
    if mode=='audit':audit_outputs(read(OUT/'real_initial.json'));return
    if mode=='initial':
        assert not (OUT/'real_initial.json').exists();protected=[]
        for folder in ('dataset/processed','Results/phase5_5_implementation','Results/phase5_6_implementation','Documentation/Implementation','research'):
            protected.extend(p for p in (ROOT/folder).rglob('*') if p.is_file())
        (OUT/'protected_before.json').write_text(json.dumps(snapshot(protected),indent=2),encoding='utf-8')
    tag='real_'+mode;command=[sys.executable,'-B','RUN.py','--mode','preprocess-resolution','--config','Configuration/base_config.yaml'];start=time.perf_counter()
    with (OUT/(tag+'.log')).open('w',encoding='utf-8') as stream:proc=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    cli={'command':command,'exit_code':proc.returncode,'wall_seconds':time.perf_counter()-start};(OUT/(tag+'_cli.json')).write_text(json.dumps(cli,indent=2),encoding='utf-8')
    assert proc.returncode==0,'Inspect '+tag+'.log';result=read(CMP/'execution_summary.json');assert result['total_transformation_coverage']==84850
    (OUT/(tag+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    paths=[Path(p) for r in result['pipeline_results'] for p in r['generated_artifacts']]
    if mode=='initial':
        assert result['total_image_transformations']==84850 and result['synthetic_transformations']==75
        (OUT/'bundles_before_reuse.json').write_text(json.dumps(snapshot(paths),indent=2),encoding='utf-8')
        for name in ('independent_output_verification.json','synthetic_validation.json','source_integrity.json'):(OUT/name).write_bytes((CMP/name).read_bytes())
    else:
        assert result['total_image_transformations']==result['synthetic_transformations']==0 and result['reused_pipeline_count']==5
        assert snapshot(paths)==read(OUT/'bundles_before_reuse.json') and len(paths)==60
        assert result['comparison_fingerprint']==read(OUT/'real_initial.json')['comparison_fingerprint']
        (OUT/'reuse_verification.json').write_text(json.dumps({'status':'PASS','bundle_files_checked':60,'changed_hashes_or_timestamps':[],
            'new_real_transformations':0,'new_synthetic_transformations':0,'reused_bundles':5},indent=2),encoding='utf-8')
    print(tag,cli,'coverage',result['total_transformation_coverage'],'new',result['total_image_transformations'],flush=True)

if __name__=='__main__':main()
