"""Independent resolution arms with all accepted upstream artifacts verified first."""
from pathlib import Path
import cv2,numpy as np
from Contracts.feature_contracts import RepresentationConfig
from Utilities.hashing import compute_canonical_json_sha256,compute_file_sha256
from DAL.Data_Preprocessing.Anomaly_Region_Extraction import candidate_configuration as previous
from DAL.Data_Preprocessing.Pipeline_Management import representation_artifact_repository as repo
from DAL.Data_Preprocessing.Normalization.normalization_integrity import require
from .resolution_operations import PIPELINES

SAFE_SETTINGS={'enabled':True,'native_identity_alias':'P0','partition_access':{'train':True,'validation':True,'test':False},
    'preserve_labels':True,'channels':1,'dataset_fitting':False,'augmentation':False,'feature_extraction':False,
    'model_training':False,'pretrained_weights':False,'rgb_replication':False,'crop':False,'clip':False,
    'allow_incompatible_overwrite':False,'persist_full_arrays':False,'output_batch_size':1,
    'synthetic_protocol':'resolution_native_v1','reference_absolute_tolerance_dn':5e-4}

def parse_resolution_config(section,candidate):
    extras={'active_pipelines','generate_visualizations','figure_dpi','reuse_verified_artifacts'}
    if not isinstance(section,dict) or set(section)!=set(SAFE_SETTINGS)|extras:raise ValueError('Incomplete/unknown resolution settings.')
    for key,value in SAFE_SETTINGS.items():
        if section[key]!=value or type(section[key]) is not type(value):raise ValueError('Resolution safeguard changed: '+key)
    if any(type(v) is not bool for v in section['partition_access'].values()):raise ValueError('Invalid partition switches.')
    for key in ('generate_visualizations','reuse_verified_artifacts'):
        if type(section[key]) is not bool:raise ValueError('Expected boolean '+key)
    if type(section['figure_dpi']) is not int or not 50<=section['figure_dpi']<=200:raise ValueError('Invalid figure DPI.')
    active=section['active_pipelines']
    if not isinstance(active,list) or not active or len(active)!=len(set(active)) or not set(active)<=set(PIPELINES):raise ValueError('Invalid resolution selection.')
    return RepresentationConfig('5.7',candidate.source,list(active),candidate,dict(section),
        compute_canonical_json_sha256({'resolution':section,'candidate_prerequisite':candidate.config_fingerprint}))

def build_resolution(config,pid,registry):
    if pid not in PIPELINES or pid not in config.active_pipelines:raise ValueError('Unknown/inactive resolution pipeline.')
    entry=registry.get(pid);require(entry.authorized and entry.enabled,'Resolution pipeline unauthorized')
    steps=entry.configuration['steps'];kind=PIPELINES[pid]
    if len(steps)!=1 or steps[0].get('op')!=kind.operation_name or steps[0].get('op_id')!=kind.operation_id or steps[0].get('op_version')!='1.0.0':raise ValueError('Independent resolution operation mismatch.')
    op=registry.op_registry.instantiate(kind.operation_name,{k:v for k,v in steps[0].items() if k not in ('op','op_id','op_version')})
    expected=op.output_representation
    if any(entry.output_representation[k]!=expected[k] for k in ('shape','dtype','intensity_scale')) or entry.output_representation['channel_mode']!='gray_1ch':raise ValueError('Resolution representation mismatch.')
    if entry.configuration.get('fit_on_train_only') or entry.fit_scope!='stateless':raise ValueError('Resolution is stateless.')
    return op,entry

def verify_dependencies(acq,config,registry):
    loader,bundle,fps,report=previous.verify_dependencies(acq,config.prerequisite,registry);fingerprints={}
    for pid in config.prerequisite.active_pipelines:
        op,entry=previous.build_candidate(config.prerequisite,pid,registry)
        directory=Path(config.source.output_preprocessing_root)/config.source.dataset_version/pid
        payload=repo.load_bundle(directory,previous.identity(config.prerequisite,entry,op,fps),bundle.train_refs,bundle.validation_refs)
        require(payload is not None,'Incomplete candidate prerequisite: '+pid);fingerprints[pid]=payload['result'].preprocessing_fingerprint
    require(len(fingerprints)==7,'All seven accepted candidate prerequisites required')
    return loader,bundle,{**fps,'candidate_preprocessing_fingerprints':fingerprints},{**report,'candidate_pipelines_verified':7}

def implementation_fingerprint():
    folder=Path(__file__).parent;root=folder.parents[2]
    files=list(folder.glob('*.py'))+[root/'Utilities/resolution_reference.py']
    return compute_canonical_json_sha256({'files':{p.relative_to(root).as_posix():compute_file_sha256(p) for p in sorted(files)},
        'candidate_implementation':previous.implementation_fingerprint(),'numpy':np.__version__,'opencv':cv2.__version__})

def identity(config,entry,op,fps):
    return {'schema_version':'1.0.0','pipeline_id':entry.pipeline_id,'pipeline_fingerprint':entry.pipeline_fingerprint,
        'operation_fingerprints':[op.get_fingerprint()],'output_representation':op.output_representation,
        'config_fingerprint':config.config_fingerprint,'source_fingerprints':fps,'implementation_fingerprint':implementation_fingerprint()}
