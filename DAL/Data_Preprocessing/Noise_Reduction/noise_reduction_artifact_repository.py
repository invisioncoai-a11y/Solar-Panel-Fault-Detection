"""Adapter over the verified stateless bundle repository; no previous bundle is rewritten.

Retains its 13-file shared layout and adds a clearly named noise diagnostic summary
and an outer checksum marker covering all 14 payload files. Prior C identities stay intact.
"""
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import scipy
import cv2
from Contracts.feature_contracts import NoiseReductionPipelineResult
from DAL.Data_Preprocessing.Contrast_Enhancement import contrast_artifact_repository as shared
from DAL.Data_Preprocessing.Pipeline_Management.pipeline_builder import build_contrast_pipeline
from DAL.Data_Preprocessing.Normalization.normalization_integrity import read_json,require
from Utilities.hashing import compute_canonical_json_sha256,compute_file_sha256
from Utilities.io_utils import atomic_write_json

REQUIRED=(*shared.REQUIRED,'artifact_checksums.json','noise_reduction_diagnostic_summary.json')
write_rows=shared.write_rows
preprocessing_fingerprint=shared.preprocessing_fingerprint

def verify_dependencies(acq,config,registry):
    loader,bundle,fps,report=shared.verify_dependencies(acq,config,registry)
    contrast={}
    for pid in config.contrast_prerequisite.active_pipelines:
        op,entry=build_contrast_pipeline(config.contrast_prerequisite,pid,registry)
        directory=Path(config.source.output_preprocessing_root)/config.source.dataset_version/pid
        verified=shared.load_contrast_bundle(directory,shared.bundle_identity(config.contrast_prerequisite,entry,op,fps),
                                             bundle.train_refs,bundle.validation_refs)
        require(verified is not None,'Incomplete Phase 5.3 prerequisite: '+pid)
        contrast[pid]=verified['result'].preprocessing_fingerprint
    require(len(contrast)==9,'All nine contrast prerequisites are required.')
    original=read_json(Path(config.source.project_root)/'dataset/processed/manifests/original_20000/dataset_summary.json')
    fps={**fps,'contrast_preprocessing_fingerprints':contrast,'original_manifest_fingerprint':original['manifest_fingerprint']}
    return loader,bundle,fps,{**report,'contrast_pipelines_verified':9,'original_manifest_fingerprint':original['manifest_fingerprint']}

def implementation_fingerprint():
    folder=Path(__file__).parent;files=list(folder.glob('*.py'))
    files.append(folder.parent/'Pipeline_Management/noise_pipeline_builder.py')
    return compute_canonical_json_sha256({'files':{p.name:compute_file_sha256(p) for p in sorted(files)},
        'shared_implementation':shared.implementation_fingerprint(),'numpy':np.__version__,'scipy':scipy.__version__,'opencv':cv2.__version__})

def bundle_identity(config,entry,operation,fps):
    return {'schema_version':'1.0.0','pipeline_id':entry.pipeline_id,'pipeline_fingerprint':entry.pipeline_fingerprint,
            'operation_fingerprint':operation.get_fingerprint(),'config_fingerprint':config.config_fingerprint,
            'source_fingerprints':fps,'implementation_fingerprint':implementation_fingerprint()}

def load_noise_bundle(directory,identity,train_refs,val_refs):
    directory=Path(directory)
    payload=shared.load_contrast_bundle(directory,identity,train_refs,val_refs)
    if payload is None:return None
    marker=directory/'noise_bundle_checksums.json'
    if not marker.exists():return None
    checks=read_json(marker);require(checks.get('schema_version')=='1.0.0' and set(checks['files'])==set(REQUIRED),'Unknown denoising checksum inventory')
    missing=False
    for name,sha in checks['files'].items():
        path=directory/name
        if not path.exists():missing=True;continue
        require(compute_file_sha256(path)==sha,'Denoising checksum mismatch: '+name)
    if missing:return None
    payload['result']=NoiseReductionPipelineResult(**{**asdict(payload['result']),
        'generated_artifacts':[str(directory/name) for name in (*REQUIRED,'noise_bundle_checksums.json')]})
    return payload

def persist_noise_bundle(directory,identity,operation,entry,manifest,numerical,payload,test_report):
    directory=Path(directory)
    payload=shared.persist_contrast_bundle(directory,identity,operation,entry,manifest,numerical,payload,test_report)
    payload['result']=replace(payload['result'],generated_artifacts=[str(directory/name) for name in (*REQUIRED,'noise_bundle_checksums.json')])
    atomic_write_json(directory/'noise_reduction_diagnostic_summary.json',{
        'result':asdict(payload['result']),'native_output_scale':'0_to_255','boundary':'edge-inclusive reflection',
        'backend':{'mean_filter':'OpenCV float64 box sums','gaussian_blur':'OpenCV float64 separable convolution',
                   'median_filter':'SciPy exact order statistic','bilateral':'NumPy exact float64 disk weights',
                   'wiener_filter':'existing float64 local moments with per-image variance estimate',
                   'nlm_denoise':'float64 pixelwise NLM with OpenCV box sums'}[operation.operation_name],
        'gaussian_kernel_1d':getattr(operation,'kernel',np.array([])).tolist(),
        'synthetic_fixture_count':len(payload['synthetic']['restoration']),
        'reference_absolute_tolerance_dn':3.1e-5,'scipy_version':scipy.__version__})
    atomic_write_json(directory/'noise_bundle_checksums.json',{'schema_version':'1.0.0',
        'files':{name:compute_file_sha256(directory/name) for name in REQUIRED}})
    return payload
