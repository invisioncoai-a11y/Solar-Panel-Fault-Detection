"""Reproduce every persisted background output and compare an independent mathematical reference."""
from pathlib import Path
import time,tracemalloc
import numpy as np
from Configuration.schema_validator import ConfigurationValidator
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management.background_pipeline_builder import build_background_pipeline
from DAL.Data_Preprocessing.Background_Correction.background_artifact_repository import verify_dependencies,bundle_identity,load_background_bundle
from DAL.Data_Preprocessing.Normalization.normalization_integrity import read_rows,require
from Utilities.background_reference import reference_background,REFERENCE_ATOL
from Utilities.hashing import compute_bytes_sha256,compute_file_sha256,compute_canonical_json_sha256
from Utilities.io_utils import atomic_write_json

def verify_outputs(acq,config,output_path,progress_callback=print):
    tick=time.perf_counter();tracemalloc.start()
    try:
        registry=PipelineRegistry(Path(config.source.pipelines_config_path))
        loader,bundle,fps,source=verify_dependencies(acq,config,registry)
        arrays={part:np.stack([x for _,x in loader.iter_partition_samples(part)]) for part in ('train','validation')}
        for batch in arrays.values():batch.setflags(write=False)
        records=[]
        for pid in config.active_pipelines:
            op,entry=build_background_pipeline(config,pid,registry);directory=Path(config.source.output_preprocessing_root)/config.source.dataset_version/pid
            identity=bundle_identity(config,entry,op,fps);payload=load_background_bundle(directory,identity,bundle.train_refs,bundle.validation_refs)
            require(payload is not None,'Incomplete background bundle: '+pid)
            count=exact=0;maximum=0.;background_error=0.;reconstruction=0.;worst=None;hashes=[]
            for part,refs in [('train',bundle.train_refs),('validation',bundle.validation_refs)]:
                rows=read_rows(directory/(part+'_manifest.csv'));require(len(rows)==len(refs),'Background audit coverage mismatch')
                for row,ref,x in zip(rows,refs,arrays[part]):
                    y=op.transform(x);sha=compute_bytes_sha256(y.astype('<f4',copy=False).tobytes())
                    require(sha==row['output_sha256'],'Stored background output hash mismatch')
                    bg,z=reference_background(x,op.operation_name,op.params)
                    require(z.shape==(40,24) and z.dtype==np.float32 and np.isfinite(z).all(),'Invalid background reference')
                    error=float(np.max(np.abs(y.astype(np.float64)-z.astype(np.float64))))
                    require(error<=REFERENCE_ATOL,'Background numerical reference disagreement')
                    exact+=int(sha==compute_bytes_sha256(z.astype('<f4',copy=False).tobytes()));count+=1
                    recon=float(np.max(np.abs(bg+op.reconstruction_sign*y.astype(np.float64)-x)))
                    require(recon<=REFERENCE_ATOL,'Background reconstruction mismatch')
                    reconstruction=max(reconstruction,recon)
                    if error>maximum:maximum=error;worst={'partition':part,'sample_id':ref.original_sample_id}
                    hashes.append([part,ref.original_sample_id,sha])
            canonical=compute_canonical_json_sha256({'identity':identity,'output_hashes':hashes})
            require(canonical==payload['result'].preprocessing_fingerprint,'Background canonical fingerprint mismatch')
            records.append({'pipeline_id':pid,'status':'PASS','production_hashes_reproduced':count,'independent_outputs_compared':count,
                'independent_exact_hashes':exact,'tolerance_only_outputs':count-exact,'maximum_absolute_error_dn':maximum,
                'maximum_error_location':worst,'maximum_reconstruction_error_dn':reconstruction,'reference_atol_dn':REFERENCE_ATOL,
                'preprocessing_fingerprint':canonical})
            progress_callback(f'{pid}: {count:,} independently checked; {exact:,} exact hashes; max error {maximum:.9g} DN')
        report={'status':'PASS','source_integrity':source,'pipelines':records,
            'production_hashes_reproduced':sum(r['production_hashes_reproduced'] for r in records),
            'independent_outputs_compared':sum(r['independent_outputs_compared'] for r in records),
            'independent_exact_hashes':sum(r['independent_exact_hashes'] for r in records),'tolerance_only_outputs':sum(r['tolerance_only_outputs'] for r in records),
            'maximum_absolute_error_dn':max(r['maximum_absolute_error_dn'] for r in records),
            'maximum_reconstruction_error_dn':max(r['maximum_reconstruction_error_dn'] for r in records),
            'reference_atol_dn':REFERENCE_ATOL,'reference_rtol':0,'experimental_test_decodes':0,
            'method':'Stored hashes reproduced separately from independent NumPy explicit neighborhoods and analytic plane projection.',
            'reference_source_sha256':compute_file_sha256(Path(__file__).with_name('background_reference.py')),
            'runtime_seconds':time.perf_counter()-tick,'peak_traced_mib':tracemalloc.get_traced_memory()[1]/1024**2}
        atomic_write_json(output_path,report);return report
    finally:tracemalloc.stop()

def main():
    root=Path(__file__).resolve().parents[1];v=ConfigurationValidator(root)
    report=verify_outputs(v.load_acquisition_config(),v.load_background_config(),root/'Results/phase5_5_implementation/output_verification.json')
    print(f"PASS: {report['independent_outputs_compared']:,} independent background output comparisons.")

if __name__=='__main__':main()
