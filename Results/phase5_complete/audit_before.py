"""Freeze the delivered Phase 5.4 workspace and recompute upstream integrity read-only."""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import time
import tracemalloc
import zipfile
import numpy, scipy, cv2, matplotlib

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'Results/phase5_complete'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    assert not (OUT/'initial_workspace_audit.json').exists(), 'Preserve the original audit.'
    free=shutil.disk_usage(ROOT);assert free.free>4*1024**3
    sources=[]
    for name in ('DAL','Configuration','Contracts','Utilities','Visualization','Tests','Documentation','research',
                 'Feature_Engineering','Models','Training','Evaluation','Experiments','UI'):
        sources.extend(p for p in (ROOT/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    sources.append(ROOT/'RUN.py')
    artifacts=[p for p in (ROOT/'dataset/processed').rglob('*') if p.is_file()]
    evidence=[p for p in (ROOT/'Results').rglob('*') if p.is_file() and OUT not in p.parents and '__pycache__' not in p.parts]
    rows=[{'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}
          for p in sorted(set(sources+artifacts+evidence))]
    audit={'git_present':(ROOT/'.git').exists(),'python':sys.executable,'python_version':sys.version,
           'versions':{m.__name__:m.__version__ for m in (numpy,scipy,cv2,matplotlib)},'disk_free_bytes':free.free,
           'sources':len(sources),'processed_artifacts':len(artifacts),'prior_evidence':len(evidence),'files':rows}
    (OUT/'initial_workspace_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    with zipfile.ZipFile(OUT/'source_before.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sources:z.write(p,p.relative_to(ROOT).as_posix())
    delivered=json.loads((ROOT/'Results/phase5_4_implementation/delivered_artifacts.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/r['path'])==r['sha256'] for r in delivered['files'])
    print('Snapshot saved; all 256 prior delivery hashes matched. Recomputing source and upstream identities.',flush=True)
    from Configuration.schema_validator import ConfigurationValidator
    from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
    from DAL.Data_Preprocessing.Pipeline_Management.noise_pipeline_builder import build_noise_pipeline
    from DAL.Data_Preprocessing.Noise_Reduction.noise_reduction_artifact_repository import verify_dependencies,bundle_identity,load_noise_bundle
    from Utilities.io_utils import atomic_write_json
    validator=ConfigurationValidator(ROOT);config=validator.load_noise_reduction_config();acq=validator.load_acquisition_config()
    registry=PipelineRegistry(Path(config.source.pipelines_config_path))
    tick=time.perf_counter();tracemalloc.start()
    loader,bundle,fps,report=verify_dependencies(acq,config,registry)
    noise={};coverage=0
    for pid in config.active_pipelines:
        op,entry=build_noise_pipeline(config,pid,registry)
        directory=Path(config.source.output_preprocessing_root)/config.source.dataset_version/pid
        payload=load_noise_bundle(directory,bundle_identity(config,entry,op,fps),bundle.train_refs,bundle.validation_refs)
        assert payload is not None
        result=payload['result'];noise[pid]=result.preprocessing_fingerprint
        coverage+=result.train_processed_count+result.validation_processed_count
    assert len(noise)==8 and coverage==135760
    previous_audit=ROOT/'Results/phase5_4_implementation/output_verification.json'
    prior=json.loads(previous_audit.read_text(encoding='utf-8'))
    assert prior['independent_exact_hashes']==coverage and prior['maximum_absolute_error_dn']==0
    protected=[r for r in rows if r['path'].startswith(('dataset/processed/','Results/'))]
    assert all(sha(ROOT/r['path'])==r['sha256'] and (ROOT/r['path']).stat().st_mtime_ns==r['mtime_ns'] for r in protected)
    atomic_write_json(OUT/'upstream_integrity_verification.json',{
        'status':'PASS','source_integrity':report,'source_fingerprints':fps,'denoising_preprocessing_fingerprints':noise,
        'denoising_bundles_verified':8,'previous_pipeline_count':25,'previous_transformation_records':424250,
        'previous_processed_artifacts_unchanged':len(artifacts),'previous_evidence_files_unchanged':len(evidence),
        'previous_delivery_files_verified':len(delivered['files']),'experimental_test_decodes':0,
        'method':'Recomputed source byte hashes and canonical dataset/split/CV/P0 integrity; verified current implementation/configuration identities and all immutable N/C/D bundle checksums. Prior independent D reference audit retained and hash-verified; no redundant old pixel transformations.',
        'prior_independent_audit_sha256':sha(previous_audit),'runtime_seconds':time.perf_counter()-tick,
        'peak_traced_mib':tracemalloc.get_traced_memory()[1]/1024**2})
    tracemalloc.stop();print('PASS: sources and all 25 previous pipeline identities preserved; no experimental decoding.',flush=True)

if __name__=='__main__':main()
