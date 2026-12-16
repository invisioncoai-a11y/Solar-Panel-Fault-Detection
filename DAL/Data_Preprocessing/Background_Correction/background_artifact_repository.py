"""Background adapter over the existing checksum-last stateless artifact repository."""
from dataclasses import asdict,replace
from pathlib import Path
import cv2,numpy as np,scipy
from Contracts.feature_contracts import BackgroundPipelineResult
from DAL.Data_Preprocessing.Contrast_Enhancement import contrast_artifact_repository as shared
from DAL.Data_Preprocessing.Noise_Reduction import noise_reduction_artifact_repository as noise_repo
from DAL.Data_Preprocessing.Pipeline_Management.noise_pipeline_builder import build_noise_pipeline
from DAL.Data_Preprocessing.Normalization.normalization_integrity import read_json,require
from Utilities.hashing import compute_canonical_json_sha256,compute_file_sha256
from Utilities.io_utils import atomic_write_json

REQUIRED=(*shared.REQUIRED,'artifact_checksums.json','background_diagnostic_summary.json')
write_rows=shared.write_rows
preprocessing_fingerprint=shared.preprocessing_fingerprint

def verify_dependencies(acq,config,registry):
    previous=config.noise_prerequisite
    loader,bundle,fps,report=noise_repo.verify_dependencies(acq,previous,registry)
    fingerprints={}
    for pid in previous.active_pipelines:
        op,entry=build_noise_pipeline(previous,pid,registry)
        directory=Path(config.source.output_preprocessing_root)/config.source.dataset_version/pid
        payload=noise_repo.load_noise_bundle(directory,noise_repo.bundle_identity(previous,entry,op,fps),bundle.train_refs,bundle.validation_refs)
        require(payload is not None,'Incomplete denoising prerequisite: '+pid)
        fingerprints[pid]=payload['result'].preprocessing_fingerprint
    require(len(fingerprints)==8,'All eight denoising prerequisites are required.')
    return loader,bundle,{**fps,'denoising_preprocessing_fingerprints':fingerprints},{**report,'denoising_pipelines_verified':8}

def implementation_fingerprint():
    folder=Path(__file__).parent;root=folder.parents[2]
    files=list(folder.glob('*.py'))+[folder.parent/'Pipeline_Management/background_pipeline_builder.py',root/'Utilities/background_reference.py']
    return compute_canonical_json_sha256({'files':{p.relative_to(root).as_posix():compute_file_sha256(p) for p in sorted(files)},
        'previous_implementation':noise_repo.implementation_fingerprint(),'numpy':np.__version__,'scipy':scipy.__version__,'opencv':cv2.__version__})

def bundle_identity(config,entry,operation,fps):
    return {'schema_version':'1.0.0','pipeline_id':entry.pipeline_id,'pipeline_fingerprint':entry.pipeline_fingerprint,
        'operation_fingerprint':operation.get_fingerprint(),'config_fingerprint':config.config_fingerprint,
        'source_fingerprints':fps,'implementation_fingerprint':implementation_fingerprint()}

def load_background_bundle(directory,identity,train_refs,val_refs):
    directory=Path(directory);payload=shared.load_contrast_bundle(directory,identity,train_refs,val_refs)
    if payload is None:return None
    marker=directory/'background_bundle_checksums.json'
    if not marker.exists():return None
    checks=read_json(marker);require(checks.get('schema_version')=='1.0.0' and set(checks['files'])==set(REQUIRED),'Invalid background checksum inventory')
    missing=False
    for name,sha in checks['files'].items():
        path=directory/name
        if not path.exists():missing=True;continue
        require(compute_file_sha256(path)==sha,'Background checksum mismatch: '+name)
    if missing:return None
    payload['result']=BackgroundPipelineResult(**{**asdict(payload['result']),'generated_artifacts':[str(directory/n) for n in (*REQUIRED,'background_bundle_checksums.json')]})
    return payload

def persist_background_bundle(directory,identity,operation,entry,manifest,numerical,payload,test_report):
    directory=Path(directory)
    payload=shared.persist_contrast_bundle(directory,identity,operation,entry,manifest,numerical,payload,test_report)
    payload['result']=replace(payload['result'],generated_artifacts=[str(directory/n) for n in (*REQUIRED,'background_bundle_checksums.json')])
    atomic_write_json(directory/'background_diagnostic_summary.json',{'result':asdict(payload['result']),
        'boundary':'edge-inclusive reflection at every neighborhood primitive; plane has no extrapolation',
        'gaussian_kernel_1d':getattr(operation,'kernel',np.array([])).tolist(),
        'reconstruction':'input = background + reconstruction_sign * output','reconstruction_sign':operation.reconstruction_sign,
        'output_scale':operation.output_representation['intensity_scale'],'reference_atol_dn':3.1e-5,
        'clipping':False,'normalization':False,'dataset_fitting':False})
    atomic_write_json(directory/'background_bundle_checksums.json',{'schema_version':'1.0.0','files':{n:compute_file_sha256(directory/n) for n in REQUIRED}})
    return payload
