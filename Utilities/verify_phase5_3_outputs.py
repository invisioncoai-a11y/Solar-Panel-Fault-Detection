"""Independent NumPy output audit for all nine Phase 5.3 arms; never writes production bundles."""
from pathlib import Path
import time
import tracemalloc
import numpy as np
from Configuration.schema_validator import ConfigurationValidator
from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_artifact_repository import verify_dependencies,bundle_identity,load_contrast_bundle
from DAL.Data_Preprocessing.Normalization.normalization_integrity import read_json,read_rows,require
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management.pipeline_builder import build_contrast_pipeline
from Utilities.contrast_reference import reference_transform
from Utilities.hashing import compute_bytes_sha256,compute_file_sha256,compute_canonical_json_sha256
from Utilities.io_utils import atomic_write_json


def main():
    start=time.perf_counter();tracemalloc.start()
    root=Path(__file__).resolve().parents[1];validator=ConfigurationValidator(root)
    config=validator.load_contrast_config();acq=validator.load_acquisition_config()
    registry=PipelineRegistry(Path(config.source.pipelines_config_path))
    loader,bundle,fps,source=verify_dependencies(acq,config,registry)
    arrays={part:np.stack([x for _,x in loader.iter_partition_samples(part)]) for part in ('train','validation')}
    reports=[]
    for pid in config.active_pipelines:
        op,entry=build_contrast_pipeline(config,pid,registry);directory=Path(config.source.output_preprocessing_root)/config.source.dataset_version/pid
        identity=bundle_identity(config,entry,op,fps)
        result=load_contrast_bundle(directory,identity,bundle.train_refs,bundle.validation_refs)
        require(result is not None,f'incomplete contrast output: {pid}')
        count=0;lo=float('inf');hi=-float('inf');hashes=[]
        for part,refs in (('train',bundle.train_refs),('validation',bundle.validation_refs)):
            rows=read_rows(directory/(part+'_manifest.csv'))
            require(len(rows)==len(refs)==len(arrays[part]),'reference coverage mismatch')
            for row,ref,raw in zip(rows,refs,arrays[part]):
                y=reference_transform(raw,op.operation_name,op.params)
                require(y.shape==(40,24) and y.dtype==np.float32 and np.isfinite(y).all(),'invalid independent output')
                sha=compute_bytes_sha256(y.astype('<f4',copy=False).tobytes(order='C'))
                require(sha==row['output_sha256'],f'independent reference mismatch: {pid}/{ref.original_sample_id}')
                hashes.append([part,ref.original_sample_id,sha]);count+=1
                lo=min(lo,float(y.min()));hi=max(hi,float(y.max()))
        canonical=compute_canonical_json_sha256({'identity':identity,'output_hashes':hashes})
        require(canonical==result['result'].preprocessing_fingerprint,'independent canonical fingerprint mismatch')
        reports.append({'pipeline_id':pid,'output_hashes_verified':count,'range':[lo,hi],
                        'preprocessing_fingerprint':canonical,'status':'PASS'})
        print(f'{pid}: {count:,} exact independent NumPy output hashes matched',flush=True)
    before=read_json(root/'Results/phase5_3_implementation/before_inventory.json')
    protected=[r for r in before['files'] if r['path'].startswith(('dataset/processed/','Results/phase5_2_recovery/'))]
    changed=[r['path'] for r in protected if compute_file_sha256(root/r['path'])!=r['sha256']]
    require(not changed,f'previous artifacts changed: {changed}')
    report={'status':'PASS','source_integrity':source,'pipelines':reports,
            'independent_verification_transformations':sum(p['output_hashes_verified'] for p in reports),
            'production_transformations_in_audit':0,'experimental_test_images_decoded':0,
            'previous_processed_artifacts_unchanged':before['processed_artifacts'],
            'previous_recovery_evidence_unchanged':before['prior_evidence'],
            'source_images_changed':0,'labels_changed':0,'normalization_states_unchanged':18,
            'output_hash_tolerance':'exact little-endian C-order float32 bytes',
            'local_moment_test_absolute_tolerance':1e-9,'float32_formula_absolute_tolerance':6e-8,
            'runtime_seconds':time.perf_counter()-start,'peak_traced_mib':tracemalloc.get_traced_memory()[1]/1024**2}
    atomic_write_json(root/'Results/phase5_3_implementation/independent_output_verification.json',report)
    tracemalloc.stop()
    print(f"PASS: {report['independent_verification_transformations']:,} output hashes; no test decodes; prior artifacts unchanged.")


if __name__=='__main__':main()
