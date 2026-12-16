"""Strict Phase 5.5 configuration with separate, unchanged prerequisites."""
from Contracts.feature_contracts import BackgroundCorrectionConfig
from Utilities.hashing import compute_canonical_json_sha256

PIPELINE_OPERATIONS={
    'B1A_gaussian_k9_sigma2_v1':('gaussian_background_subtract','OP-16G'),
    'B1B_gaussian_k15_sigma3_v1':('gaussian_background_subtract','OP-16G'),
    'B2_median_k9_v1':('median_background_subtract','OP-16M'),
    'B3_white_tophat_square7_v1':('square_white_tophat','OP-17W'),
    'B4_black_tophat_square7_v1':('square_black_tophat','OP-17B'),
    'B5_plane_first_order_v1':('plane_background_subtract','OP-16P')}

def parse_background_config(section,noise):
    required={'enabled','active_pipelines','partition_access','preserve_native','preserve_labels','dataset_fitting',
              'clip_signed_outputs','normalization','augmentation','rgb_conversion','feature_extraction','model_training',
              'allow_incompatible_overwrite','reuse_verified_artifacts','generate_visualizations','synthetic_validation',
              'diagnostics','visualization_settings'}
    if not isinstance(section,dict) or set(section)!=required:raise ValueError('Incomplete/unknown background settings.')
    for name in ('enabled','preserve_native','preserve_labels'):
        if section[name] is not True:raise ValueError(name+' must be true.')
    for name in ('dataset_fitting','clip_signed_outputs','normalization','augmentation','rgb_conversion','feature_extraction',
                 'model_training','allow_incompatible_overwrite'):
        if section[name] is not False:raise ValueError(name+' must be false.')
    if section['partition_access']!={'train':True,'validation':True,'test':False} or any(type(v) is not bool for v in section['partition_access'].values()):
        raise ValueError('Background correction authorizes only train and validation.')
    active=section['active_pipelines']
    if not isinstance(active,list) or not active or any(not isinstance(p,str) for p in active) or len(active)!=len(set(active)) or not set(active)<=set(PIPELINE_OPERATIONS):
        raise ValueError('Unknown, empty or duplicate background pipelines.')
    for name in ('reuse_verified_artifacts','generate_visualizations'):
        if type(section[name]) is not bool:raise ValueError('Expected boolean '+name)
    if section['synthetic_validation']!={'enabled':True,'protocol':'background_native_v1'} or section['synthetic_validation']['enabled'] is not True:
        raise ValueError('Fixed isolated synthetic background protocol required.')
    if section['diagnostics']!={'training_only':True,'all_classes':True} or any(v is not True for v in section['diagnostics'].values()):
        raise ValueError('All-class training-only diagnostics required.')
    viz=section['visualization_settings']
    if set(viz)!={'figure_dpi'} or type(viz['figure_dpi']) is not int or not 50<=viz['figure_dpi']<=200:raise ValueError('Invalid background figure settings.')
    fp=compute_canonical_json_sha256({'noise_prerequisite':noise.config_fingerprint,'background_correction':section})
    return BackgroundCorrectionConfig(noise.source,list(active),section['generate_visualizations'],section['reuse_verified_artifacts'],
        dict(section['diagnostics']),dict(viz),fp,dict(section['synthetic_validation']),noise)
