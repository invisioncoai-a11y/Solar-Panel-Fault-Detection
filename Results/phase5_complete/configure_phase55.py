"""Append prespecified Phase 5.5 settings without rewriting prior pipeline definitions."""
from pathlib import Path
import json
import zipfile
import yaml

ROOT=Path(__file__).resolve().parents[2]
base=ROOT/'Configuration/base_config.yaml';pipes=ROOT/'Configuration/preprocessing_pipelines.yaml'
assert 'background_correction' not in yaml.safe_load(base.read_text(encoding='utf-8'))
settings=[
    ('B1A_gaussian_k9_sigma2_v1','gaussian_background_subtract','OP-16G',{'kernel_size':9,'sigma':2.},'signed_residual_DN'),
    ('B1B_gaussian_k15_sigma3_v1','gaussian_background_subtract','OP-16G',{'kernel_size':15,'sigma':3.},'signed_residual_DN'),
    ('B2_median_k9_v1','median_background_subtract','OP-16M',{'window_size':9},'signed_residual_DN'),
    ('B3_white_tophat_square7_v1','square_white_tophat','OP-17W',{'size':7,'footprint':'full_square'},'relative_bright_DN'),
    ('B4_black_tophat_square7_v1','square_black_tophat','OP-17B',{'size':7,'footprint':'full_square'},'relative_dark_DN'),
    ('B5_plane_first_order_v1','plane_background_subtract','OP-16P',{'order':1,'coordinates':'centered_unit','solver':'lstsq'},'signed_residual_DN')]
entries={pid:{'description':'Independent native '+name,'authorized_phase':'5.5','enabled':True,'fit_on_train_only':False,
    'fit_scope':'stateless','target_size':[40,24],'preserve_aspect_ratio':True,'channel_mode':'gray_1ch','output_dtype':'float32',
    'intensity_scale':scale,'steps':[{'op':name,'op_id':oid,'op_version':'1.0.0',**params,'boundary':'reflect','precision':'float64','output_dtype':'float32'}]}
    for pid,name,oid,params,scale in settings}
section={'enabled':True,'active_pipelines':list(entries),'partition_access':{'train':True,'validation':True,'test':False},
    'preserve_native':True,'preserve_labels':True,'dataset_fitting':False,'clip_signed_outputs':False,'normalization':False,
    'augmentation':False,'rgb_conversion':False,'feature_extraction':False,'model_training':False,'allow_incompatible_overwrite':False,
    'reuse_verified_artifacts':True,'generate_visualizations':True,'synthetic_validation':{'enabled':True,'protocol':'background_native_v1'},
    'diagnostics':{'training_only':True,'all_classes':True},'visualization_settings':{'figure_dpi':120}}
with pipes.open('a',encoding='utf-8') as f:f.write('\n'+'\n'.join('  '+line for line in yaml.safe_dump(entries,sort_keys=False).splitlines())+'\n')
with base.open('a',encoding='utf-8') as f:f.write('\n'+yaml.safe_dump({'background_correction':section},sort_keys=False))
out=ROOT/'Results/phase5_complete'
audit=json.loads((out/'initial_workspace_audit.json').read_text(encoding='utf-8'))
with zipfile.ZipFile(out/'source_before.zip') as z:
    old_base=yaml.safe_load(z.read('Configuration/base_config.yaml'));old_pipes=yaml.safe_load(z.read('Configuration/preprocessing_pipelines.yaml'))
reference={'pipelines':old_pipes['pipelines'],'base_config_sections':{k:old_base[k] for k in ('dataset_acquisition','normalization','contrast_enhancement','noise_reduction')},
    'hash_bound_sources':{r['path']:r['sha256'] for r in audit['files'] if r['path'].endswith('.py') and (
        r['path'].startswith(('DAL/Data_Preprocessing/Raw_Baseline/','DAL/Data_Preprocessing/Normalization/',
            'DAL/Data_Preprocessing/Contrast_Enhancement/','DAL/Data_Preprocessing/Noise_Reduction/')) or r['path'] in (
            'DAL/Data_Preprocessing/Pipeline_Management/pipeline_builder.py','DAL/Data_Preprocessing/Pipeline_Management/pipeline_executor.py',
            'DAL/Data_Preprocessing/Pipeline_Management/noise_pipeline_builder.py'))}}
(ROOT/'Tests/fixtures/phase54_configuration_reference.json').write_text(json.dumps(reference,indent=2),encoding='utf-8')
(out/'phase55_design_decisions.json').write_text(json.dumps({'configurations':entries,'synthetic_protocol':section['synthetic_validation'],
    'reference_absolute_tolerance_dn':3.1e-5,'reference_relative_tolerance':0,'native_output_shape':[40,24],
    'morphological_footprint':'full square, 49 active sites, centered anchor, one erosion+dilation or dilation+erosion',
    'boundary':'OpenCV BORDER_REFLECT; SciPy reflect; NumPy symmetric, including edge pixel at every primitive',
    'plane_solver':'per-image numpy.linalg.lstsq with centered [-1,1] coordinates; independent analytic centered-grid projection',
    'sources':['https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html',
               'https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.grey_opening.html',
               'https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html']},indent=2),encoding='utf-8')
print('Appended six background arms; froze all prior definitions and implementation hashes.')
