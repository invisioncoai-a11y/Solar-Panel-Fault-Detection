"""Audit every real output: persisted-byte reproduction and independent mathematics are separate."""
from pathlib import Path
import time
import tracemalloc
import numpy as np
from Configuration.schema_validator import ConfigurationValidator
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management.noise_pipeline_builder import build_noise_pipeline
from DAL.Data_Preprocessing.Noise_Reduction.noise_reduction_artifact_repository import verify_dependencies,bundle_identity,load_noise_bundle
from DAL.Data_Preprocessing.Normalization.normalization_integrity import read_json,read_rows,require
from Utilities.noise_reference import reference_transform,REFERENCE_ATOL
from Utilities.hashing import compute_file_sha256,compute_bytes_sha256,compute_canonical_json_sha256
from Utilities.io_utils import atomic_write_json

def verify_outputs(acq,config,output_path,prior_inventory=None,progress_callback=print):
    tick=time.perf_counter();tracemalloc.start()
    try:
        registry=PipelineRegistry(Path(config.source.pipelines_config_path))
        loader,bundle,fps,source=verify_dependencies(acq,config,registry)
        arrays={part:np.stack([x for _,x in loader.iter_partition_samples(part)]) for part in ('train','validation')}
        for batch in arrays.values():batch.setflags(write=False)
        records=[]
        for pid in config.active_pipelines:
            op,entry=build_noise_pipeline(config,pid,registry)
            directory=Path(config.source.output_preprocessing_root)/config.source.dataset_version/pid
            identity=bundle_identity(config,entry,op,fps)
            verified=load_noise_bundle(directory,identity,bundle.train_refs,bundle.validation_refs)
            require(verified is not None,'Incomplete denoising output: '+pid)
            count=exact=0;maximum=0.;worst=None;hashes=[];lo=float('inf');hi=-float('inf')
            for part,refs in [('train',bundle.train_refs),('validation',bundle.validation_refs)]:
                rows=read_rows(directory/(part+'_manifest.csv'));require(len(rows)==len(refs),'Audit coverage mismatch')
                for row,ref,raw in zip(rows,refs,arrays[part]):
                    actual=op.transform(raw)
                    actual_sha=compute_bytes_sha256(actual.astype('<f4',copy=False).tobytes(order='C'))
                    require(actual_sha==row['output_sha256'],'Persisted output hash reproduction failed: '+pid+'/'+ref.original_sample_id)
                    expected=reference_transform(raw,op.operation_name,op.params)
                    require(expected.shape==(40,24) and expected.dtype==np.float32 and np.isfinite(expected).all(),'Invalid independent reference output')
                    expected_sha=compute_bytes_sha256(expected.astype('<f4',copy=False).tobytes(order='C'))
                    exact+=int(expected_sha==actual_sha)
                    error=float(np.max(np.abs(actual.astype(np.float64)-expected.astype(np.float64))))
                    require(error<=REFERENCE_ATOL,'Independent numerical reference disagreement: '+pid+'/'+ref.original_sample_id)
                    if error>maximum:maximum=error;worst={'partition':part,'sample_id':ref.original_sample_id}
                    lo=min(lo,float(actual.min()));hi=max(hi,float(actual.max()));count+=1
                    hashes.append([part,ref.original_sample_id,actual_sha])
            canonical=compute_canonical_json_sha256({'identity':identity,'output_hashes':hashes})
            require(canonical==verified['result'].preprocessing_fingerprint,'Canonical denoising fingerprint mismatch')
            record={'pipeline_id':pid,'status':'PASS','production_hashes_reproduced':count,
                'independent_outputs_compared':count,'independent_exact_hashes':exact,'tolerance_only_outputs':count-exact,
                'maximum_absolute_error_dn':maximum,'maximum_error_location':worst,'reference_atol_dn':REFERENCE_ATOL,
                'reference_rtol':0,'range':[lo,hi],'preprocessing_fingerprint':canonical}
            records.append(record)
            progress_callback(f'{pid}: {count:,} stored hashes reproduced; {exact:,} independent exact hashes; max error {maximum:.9g} DN')
        previous={}
        if prior_inventory is not None:
            prior=read_json(prior_inventory);root=Path(config.source.project_root)
            protected=[r for r in prior['files'] if r['path'].startswith(('dataset/processed/','Results/'))]
            changed=[r['path'] for r in protected if compute_file_sha256(root/r['path'])!=r['sha256'] or (root/r['path']).stat().st_mtime_ns!=r['mtime_ns']]
            require(not changed,'Prior immutable artifacts changed: '+str(changed))
            previous={'previous_processed_artifacts_unchanged':prior['processed_artifacts'],'previous_evidence_files_unchanged':prior['prior_evidence']}
        report={'status':'PASS','source_integrity':source,'pipelines':records,
            'production_hashes_reproduced':sum(r['production_hashes_reproduced'] for r in records),
            'independent_outputs_compared':sum(r['independent_outputs_compared'] for r in records),
            'independent_exact_hashes':sum(r['independent_exact_hashes'] for r in records),
            'tolerance_only_outputs':sum(r['tolerance_only_outputs'] for r in records),
            'maximum_absolute_error_dn':max(r['maximum_absolute_error_dn'] for r in records),
            'reference_atol_dn':REFERENCE_ATOL,'reference_rtol':0,'experimental_test_decodes':0,
            'method':'Stored hashes reproduced with production operations; mathematical references use independent NumPy neighborhoods and patch SSD, never production transform calls.',
            'verification_recomputations_are_not_new_production_coverage':True,**previous,
            'independent_reference_source_sha256':compute_file_sha256(Path(__file__).with_name('noise_reference.py')),
            'runtime_seconds':time.perf_counter()-tick,'peak_traced_mib':tracemalloc.get_traced_memory()[1]/1024**2}
        atomic_write_json(output_path,report);return report
    finally:tracemalloc.stop()

def main():
    root=Path(__file__).resolve().parents[1];validator=ConfigurationValidator(root)
    report=verify_outputs(validator.load_acquisition_config(),validator.load_noise_reduction_config(),
        root/'Results/phase5_4_implementation/output_verification.json',root/'Results/phase5_4_implementation/initial_workspace_audit.json')
    print(f"PASS: {report['independent_outputs_compared']:,} independent numerical comparisons; "
          f"{report['independent_exact_hashes']:,} exact independent hashes; max error {report['maximum_absolute_error_dn']:.9g} DN.")

if __name__=='__main__':main()
