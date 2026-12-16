"""Actual Phase 5.6 CLI execution, immutable reuse, and persisted representation audit."""
from pathlib import Path
import hashlib,json,subprocess,sys,time
import numpy as np
from Configuration.schema_validator import ConfigurationValidator
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management import representation_artifact_repository as repo
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import PartitionAwareLoader
from DAL.Data_Preprocessing.Normalization.normalization_service import NormalizationService
from DAL.Data_Preprocessing.Anomaly_Region_Extraction.candidate_configuration import build_candidate,identity
from DAL.Data_Preprocessing.Anomaly_Region_Extraction.components import unpack_mask
from Utilities.candidate_reference import component_reference
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'Results/phase5_6_implementation'
CMP=ROOT/'dataset/processed/preprocessing/clean_19972/candidate_region_comparison'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def snapshot(paths):return {p.relative_to(ROOT).as_posix():{'sha256':sha(p),'mtime_ns':p.stat().st_mtime_ns} for p in paths}
def audit_persisted(result):
    """Recheck persisted mask bytes, original identities, exact oracle hashes and component labels.

    Every native-image mask already underwent an independent mathematical calculation
    during initial production; this second audit checks those persisted representations.
    """
    start=time.perf_counter();v=ConfigurationValidator(ROOT);config=v.load_candidate_config();registry=PipelineRegistry(Path(config.source.pipelines_config_path))
    loader=PartitionAwareLoader(v.load_acquisition_config(),NormalizationService._to_loader_proxy(config.source));bundle=loader.validate_and_load_manifests()
    total=labels=references=0;records=[]
    for r in result['pipeline_results']:
        directory=Path(r['output_dir']);op,entry=build_candidate(config,r['pipeline_id'],registry);fps=read(directory/'source_artifact_fingerprints.json')
        payload=repo.load_bundle(directory,identity(config,entry,op,fps),bundle.train_refs,bundle.validation_refs);assert payload is not None
        rows=repo.read_rows(directory/'preprocessing_manifest.csv');checks=repo.read_rows(directory/'numerical_validation.csv')
        assert len(rows)==len(checks)==16970
        for row,check in zip(rows,checks):
            assert row['original_sample_id']==check['original_sample_id'] and row['partition']==check['partition']
            mask=unpack_mask(row['packed_mask_hex']);assert repo.array_hash(mask)==row['output_sha256']==check['reference_sha256']
            assert all(check[key]=='True' for key in ('exact_reference','exact_repeatability','input_immutable','components_4_exact','components_8_exact','valid'))
            for connectivity in (4,8):
                reference,count=component_reference(mask,connectivity)
                assert repo.array_hash(reference)==row['component_labels_'+str(connectivity)+'_sha256'] and count==int(row['components_'+str(connectivity)])
                labels+=1
            total+=1;references+=1
        records.append({'pipeline_id':r['pipeline_id'],'mask_hashes_verified':len(rows),'independent_mathematical_reference_hashes_bound':len(rows),
            'independent_component_hashes_recomputed':2*len(rows),'preprocessing_fingerprint':payload['result'].preprocessing_fingerprint})
    audit={'status':'PASS','mask_hashes_verified':total,'independent_mathematical_reference_hashes_bound':references,
        'independent_component_hashes_recomputed':labels,'pipelines':records,'runtime_seconds':time.perf_counter()-start,
        'native_image_decodes_in_second_artifact_audit':0,
        'method':'Initial production independently calculates every mask from native input, compares both component connectivities and repeats each production mask. This separate audit validates persisted bytes, binds exact oracle hashes and independently recomputes component labels from each persisted mask.'}
    (OUT/'output_verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print('Persisted audit:',total,'masks;',labels,'component label arrays',flush=True)

def main():
    checks=read(OUT/'stage_tests.json');assert checks['exit_code']==0 and checks['passed']==checks['tests_discovered']==27
    assert read(ROOT/'Results/phase5_5_implementation/final_acceptance.json')['status']=='PASS'
    mode=sys.argv[1];assert mode in ('initial','reuse','audit')
    if mode=='audit':audit_persisted(read(OUT/'real_initial.json'));return
    if mode=='initial':
        assert not (OUT/'real_initial.json').exists()
        protected=[]
        for folder in ('dataset/processed','Results/phase5_5_implementation','Documentation/Implementation','research'):
            protected.extend(p for p in (ROOT/folder).rglob('*') if p.is_file())
        (OUT/'protected_before.json').write_text(json.dumps(snapshot(protected),indent=2),encoding='utf-8')
    tag='real_'+mode;command=[sys.executable,'-B','RUN.py','--mode','preprocess-anomaly-regions','--config','Configuration/base_config.yaml'];start=time.perf_counter()
    with (OUT/(tag+'.log')).open('w',encoding='utf-8') as stream:proc=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    cli={'command':command,'exit_code':proc.returncode,'wall_seconds':time.perf_counter()-start};(OUT/(tag+'_cli.json')).write_text(json.dumps(cli,indent=2),encoding='utf-8')
    assert proc.returncode==0,'Inspect '+tag+'.log';result=read(CMP/'execution_summary.json');assert result['total_transformation_coverage']==118790
    (OUT/(tag+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    paths=[Path(p) for r in result['pipeline_results'] for p in r['generated_artifacts']]
    if mode=='initial':
        assert result['total_image_transformations']==118790 and result['synthetic_transformations']==133
        (OUT/'bundles_before_reuse.json').write_text(json.dumps(snapshot(paths),indent=2),encoding='utf-8')
        for name in ('independent_output_verification.json','synthetic_validation.json','source_integrity.json'):(OUT/name).write_bytes((CMP/name).read_bytes())
    else:
        assert result['total_image_transformations']==result['synthetic_transformations']==0 and result['reused_pipeline_count']==7
        assert snapshot(paths)==read(OUT/'bundles_before_reuse.json') and len(paths)==84
        assert result['comparison_fingerprint']==read(OUT/'real_initial.json')['comparison_fingerprint']
        (OUT/'reuse_verification.json').write_text(json.dumps({'status':'PASS','bundle_files_checked':84,'changed_hashes_or_timestamps':[],
            'new_real_transformations':0,'new_synthetic_transformations':0,'reused_bundles':7},indent=2),encoding='utf-8')
    print(tag,cli,'coverage',result['total_transformation_coverage'],'new',result['total_image_transformations'],flush=True)

if __name__=='__main__':main()
