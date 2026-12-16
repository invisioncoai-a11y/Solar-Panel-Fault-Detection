"""Phase 5.3 registry identities and dedicated configuration validation."""
from Contracts.feature_contracts import ContrastConfig
from Utilities.hashing import compute_canonical_json_sha256

PIPELINE_OPERATIONS = {
    'C1_histogram_equalization':('hist_eq','OP-07'),
    'C2A_clahe_grid2x2_clip2':('clahe','OP-08'),
    'C2B_clahe_grid3x5_clip2':('clahe','OP-08'),
    'C2C_clahe_grid2x2_clip4':('clahe','OP-08'),
    'C3A_gamma_0_7':('gamma','OP-09'),
    'C3B_gamma_1_3':('gamma','OP-09'),
    'C4A_local_contrast_3x3':('local_contrast_norm','OP-09L'),
    'C4B_local_contrast_5x5':('local_contrast_norm','OP-09L'),
    'C4C_local_contrast_7x7':('local_contrast_norm','OP-09L'),
}


def parse_contrast_config(section,source):
    if not isinstance(section,dict): raise ValueError('Missing contrast_enhancement configuration.')
    allowed={'enabled','active_pipelines','algorithm_parameters','input','output_dtype','partition_access',
             'enforce_test_set_lock','dataset_level_fitting','deterministic','allow_incompatible_overwrite',
             'persist_artifacts','reuse_verified_artifacts','generate_visualizations','diagnostics',
             'visualization_settings','augmentation','resizing','rgb_conversion','noise_reduction',
             'background_correction','anomaly_region_extraction','feature_extraction','model_training'}
    if set(section)-allowed: raise ValueError(f'Unknown contrast fields: {set(section)-allowed}')
    for key in ('enabled','enforce_test_set_lock','deterministic','persist_artifacts'):
        if section.get(key) is not True: raise ValueError(f'contrast_enhancement.{key} must be true.')
    for key in ('dataset_level_fitting','allow_incompatible_overwrite','augmentation','resizing',
                'rgb_conversion','noise_reduction','background_correction','anomaly_region_extraction',
                'feature_extraction','model_training'):
        if section.get(key) is not False: raise ValueError(f'contrast_enhancement.{key} must be false.')
    if section.get('partition_access')!={'train':True,'validation':True,'test':False} or any(type(v) is not bool for v in section['partition_access'].values()):
        raise ValueError('Only train and validation contrast access is authorized.')
    if section.get('input')!={'width':24,'height':40,'channels':1,'dtype':'uint8'} or section.get('output_dtype')!='float32':
        raise ValueError('Contrast requires native uint8 input and float32 output.')
    if section.get('algorithm_parameters')!='preprocessing_pipelines.yaml':
        raise ValueError('Contrast algorithm parameters must use the existing pipeline registry.')
    active=section.get('active_pipelines')
    if not isinstance(active,list) or not active or len(active)!=len(set(active)) or not set(active)<=set(PIPELINE_OPERATIONS):
        raise ValueError('Unknown, duplicate or empty contrast pipeline selection.')
    for key in ('generate_visualizations','reuse_verified_artifacts'):
        if type(section.get(key)) is not bool: raise ValueError(f'{key} must be boolean.')
    diag=section.get('diagnostics',{})
    if set(diag)!={'entropy_bins','spatial_max_samples','local_std_window','bright_dark_fraction'}:
        raise ValueError('Contrast diagnostic settings are incomplete or unknown.')
    if diag['entropy_bins']!=32 or diag['local_std_window']!=3 or diag['bright_dark_fraction']!=0.05:
        raise ValueError('Approved diagnostics use 32 bins, 3x3 local std and 5% bright/dark ranks.')
    if type(diag['spatial_max_samples']) is not int or not 1<=diag['spatial_max_samples']<=1500:
        raise ValueError('spatial_max_samples must be an integer in [1,1500].')
    viz=section.get('visualization_settings',{})
    if set(viz)!={'figure_dpi','figure_style'} or type(viz['figure_dpi']) is not int or not 50<=viz['figure_dpi']<=300:
        raise ValueError('Invalid contrast visualization settings.')
    return ContrastConfig(source,list(active),section['generate_visualizations'],section['reuse_verified_artifacts'],
                          dict(diag),dict(viz),compute_canonical_json_sha256({'source_config':source.config_fingerprint,
                                                                          'contrast_enhancement':section}))
