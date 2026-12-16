"""Strict independent candidate definitions and verified background prerequisites."""
from pathlib import Path
import numpy as np,scipy
from Contracts.feature_contracts import RepresentationConfig
from Utilities.hashing import compute_canonical_json_sha256,compute_file_sha256
from DAL.Data_Preprocessing.Background_Correction import background_artifact_repository as previous
from DAL.Data_Preprocessing.Pipeline_Management.background_pipeline_builder import build_background_pipeline
from DAL.Data_Preprocessing.Normalization.normalization_integrity import require
from .candidate_operations import PIPELINES

def parse_candidate_config(section,background):
    expected={'enabled':True,'partition_access':{'train':True,'validation':True,'test':False},'preserve_labels':True,
        'keep_all_images':True,'crop':False,'minimum_component_size':0,'top_k':None,'model_annotations':False,
        'dataset_fitting':False,'augmentation':False,'feature_extraction':False,'model_training':False,
        'allow_incompatible_overwrite':False,'connectivities':[4,8],'synthetic_protocol':'candidate_native_v1'}
    extras={'active_pipelines','generate_visualizations','figure_dpi','reuse_verified_artifacts'}
    if not isinstance(section,dict) or set(section)!=set(expected)|extras:raise ValueError('Incomplete/unknown candidate configuration.')
    for key,value in expected.items():
        if section[key]!=value or type(section[key]) is not type(value):raise ValueError('Candidate safeguard changed: '+key)
    if any(type(v) is not bool for v in section['partition_access'].values()):raise ValueError('Partition access must use booleans.')
    for flag in ('generate_visualizations','reuse_verified_artifacts'):
        if type(section[flag]) is not bool:raise ValueError('Expected boolean '+flag)
    if type(section['figure_dpi']) is not int or not 50<=section['figure_dpi']<=200:raise ValueError('Invalid figure DPI.')
    active=section['active_pipelines']
    if not isinstance(active,list) or not active or len(active)!=len(set(active)) or not set(active)<=set(PIPELINES):raise ValueError('Invalid candidate pipeline selection.')
    return RepresentationConfig('5.6',background.source,list(active),background,dict(section),
        compute_canonical_json_sha256({'candidate_regions':section,'background_prerequisite':background.config_fingerprint}))

def build_candidate(config,pid,registry):
    if pid not in PIPELINES or pid not in config.active_pipelines:raise ValueError('Unknown/inactive candidate pipeline.')
    entry=registry.get(pid);require(entry.authorized and entry.enabled,'Candidate pipeline not authorized')
    steps=entry.configuration['steps'];expected=PIPELINES[pid]
    if len(steps)!=1 or steps[0].get('op')!=expected.operation_name or steps[0].get('op_id')!=expected.operation_id or steps[0].get('op_version')!='1.0.0':raise ValueError('Independent candidate pipeline must contain exactly its versioned method.')
    op=registry.op_registry.instantiate(steps[0]['op'],{k:v for k,v in steps[0].items() if k not in ('op','op_id','op_version')})
    if entry.output_representation['shape']!=[40,24] or entry.output_representation['dtype']!='bool' or entry.output_representation['intensity_scale']!='binary_candidate' or entry.output_representation['channel_mode']!='candidate_mask_1ch':raise ValueError('Candidate representation mismatch.')
    if entry.configuration.get('fit_on_train_only') or entry.fit_scope!='stateless':raise ValueError('Candidate extraction cannot fit datasets.')
    return op,entry

def verify_dependencies(acq,config,registry):
    loader,bundle,fps,report=previous.verify_dependencies(acq,config.prerequisite,registry);fingerprints={}
    for pid in config.prerequisite.active_pipelines:
        op,entry=build_background_pipeline(config.prerequisite,pid,registry);directory=Path(config.source.output_preprocessing_root)/config.source.dataset_version/pid
        payload=previous.load_background_bundle(directory,previous.bundle_identity(config.prerequisite,entry,op,fps),bundle.train_refs,bundle.validation_refs)
        require(payload is not None,'Incomplete background prerequisite: '+pid);fingerprints[pid]=payload['result'].preprocessing_fingerprint
    require(len(fingerprints)==6,'All six accepted background prerequisites required')
    return loader,bundle,{**fps,'background_preprocessing_fingerprints':fingerprints},{**report,'background_pipelines_verified':6}

def implementation_fingerprint():
    folder=Path(__file__).parent;root=folder.parents[2]
    files=list(folder.glob('*.py'))+[folder.parent/'Pipeline_Management/representation_artifact_repository.py',root/'Utilities/candidate_reference.py']
    return compute_canonical_json_sha256({'files':{p.relative_to(root).as_posix():compute_file_sha256(p) for p in sorted(files)},
        'background_implementation':previous.implementation_fingerprint(),'numpy':np.__version__,'scipy':scipy.__version__})

def identity(config,entry,op,fps):
    return {'schema_version':'1.0.0','pipeline_id':entry.pipeline_id,'pipeline_fingerprint':entry.pipeline_fingerprint,
        'operation_fingerprints':[op.get_fingerprint()],'output_representation':op.output_representation,
        'config_fingerprint':config.config_fingerprint,'source_fingerprints':fps,'implementation_fingerprint':implementation_fingerprint()}
