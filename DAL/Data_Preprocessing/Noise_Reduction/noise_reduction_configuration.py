"""Dedicated Phase 5.4 configuration; preserve prior source and algorithm settings."""
from Contracts.feature_contracts import NoiseReductionConfig
from Utilities.hashing import compute_canonical_json_sha256

PIPELINE_OPERATIONS={
    'D1_mean_3x3':('mean_filter','OP-10M'),
    'D2A_gaussian_3x3_sigma0_5':('gaussian_blur','OP-10'),
    'D2B_gaussian_3x3_sigma0_8':('gaussian_blur','OP-10'),
    'D3_median_3x3':('median_filter','OP-11'),
    'D4A_bilateral_d3_color10_space1':('bilateral','OP-12'),
    'D4B_bilateral_d3_color20_space1':('bilateral','OP-12'),
    'D5_wiener_3x3':('wiener_filter','OP-12W'),
    'D6_nlm_patch3_search7_h3':('nlm_denoise','OP-13')}

def parse_noise_config(section,contrast):
    if not isinstance(section,dict):raise ValueError('Missing noise_reduction configuration.')
    required_true=('enabled','enforce_test_set_lock','deterministic','persist_artifacts')
    required_false=('dataset_level_fitting','allow_incompatible_overwrite','augmentation','resizing','rgb_conversion',
                    'normalization','contrast_enhancement','background_correction','anomaly_region_extraction','feature_extraction','model_training')
    allowed=set(required_true+required_false)|{'active_pipelines','algorithm_parameters','input','output_dtype','partition_access',
                'reuse_verified_artifacts','generate_visualizations','diagnostics','synthetic_validation','visualization_settings'}
    if set(section)!=allowed:raise ValueError('Noise configuration has missing/unknown fields.')
    for key in required_true:
        if section[key] is not True:raise ValueError(key+' must be true.')
    for key in required_false:
        if section[key] is not False:raise ValueError(key+' must be false.')
    if section['partition_access']!={'train':True,'validation':True,'test':False} or any(type(v) is not bool for v in section['partition_access'].values()):
        raise ValueError('Only training and validation denoising is allowed.')
    if section['input']!={'width':24,'height':40,'channels':1,'dtype':'uint8'} or section['output_dtype']!='float32':
        raise ValueError('Native uint8 input and float32 output required.')
    if section['algorithm_parameters']!='preprocessing_pipelines.yaml':raise ValueError('Use existing pipeline parameter registry.')
    active=section['active_pipelines']
    if not isinstance(active,list) or not active or any(not isinstance(p,str) for p in active) or len(set(active))!=len(active) or not set(active)<=set(PIPELINE_OPERATIONS):
        raise ValueError('Unknown, empty or duplicate denoising pipelines.')
    for key in ('generate_visualizations','reuse_verified_artifacts'):
        if type(section[key]) is not bool:raise ValueError(key+' must be boolean.')
    diag=section['diagnostics']
    if not isinstance(diag,dict) or set(diag)!={'entropy_bins','spatial_max_samples','bright_dark_fraction'}:
        raise ValueError('Incomplete diagnostic configuration.')
    if diag['entropy_bins']!=32 or diag['bright_dark_fraction']!=.05 or type(diag['spatial_max_samples']) is not int or not 1<=diag['spatial_max_samples']<=1500:
        raise ValueError('Use 32 fixed DN bins, 5% relative ranks and at most 1500 spatial samples.')
    synth=section['synthetic_validation']
    if synth!={'enabled':True,'seed':54,'gaussian_sigma_dn':3.0,'salt_pepper_probability':.01,'ssim_window':7,'data_range':255} or synth.get('enabled') is not True or type(synth.get('seed')) is not int:
        raise ValueError('Synthetic fixtures require the fixed prespecified isolated protocol.')
    viz=section['visualization_settings']
    if set(viz)!={'figure_dpi','figure_style'} or type(viz['figure_dpi']) is not int or not 50<=viz['figure_dpi']<=300:
        raise ValueError('Invalid denoising visualization settings.')
    fp=compute_canonical_json_sha256({'contrast_prerequisite':contrast.config_fingerprint,'noise_reduction':section})
    return NoiseReductionConfig(contrast.source,list(active),section['generate_visualizations'],section['reuse_verified_artifacts'],
        dict(diag),dict(viz),fp,dict(synth),contrast)
