"""Append prespecified Phase 5.6 settings only after accepted Phase 5.5 evidence."""
from pathlib import Path
import json,yaml
from DAL.Data_Preprocessing.Anomaly_Region_Extraction.candidate_operations import PIPELINES
ROOT=Path(__file__).resolve().parents[2]
assert json.loads((ROOT/'Results/phase5_5_implementation/final_acceptance.json').read_text())['status']=='PASS'
base=ROOT/'Configuration/base_config.yaml';raw=yaml.safe_load(base.read_text(encoding='utf-8'));assert 'candidate_regions' not in raw
section={'enabled':True,'active_pipelines':list(PIPELINES),'partition_access':{'train':True,'validation':True,'test':False},
    'preserve_labels':True,'keep_all_images':True,'crop':False,'minimum_component_size':0,'top_k':None,
    'model_annotations':False,'dataset_fitting':False,'augmentation':False,'feature_extraction':False,'model_training':False,
    'allow_incompatible_overwrite':False,'connectivities':[4,8],'synthetic_protocol':'candidate_native_v1',
    'generate_visualizations':True,'figure_dpi':100,'reuse_verified_artifacts':True}
with base.open('a',encoding='utf-8') as stream:stream.write('\n'+yaml.safe_dump({'candidate_regions':section},sort_keys=False))
path=ROOT/'Configuration/preprocessing_pipelines.yaml';definitions={}
for pid,cls in PIPELINES.items():
    definitions[pid]={'description':'Independent relative-intensity candidate mask; no ground-truth localization claim',
        'authorized_phase':'5.6','enabled':True,'fit_on_train_only':False,'fit_scope':'stateless','target_size':[40,24],
        'preserve_aspect_ratio':True,'channel_mode':'candidate_mask_1ch','output_dtype':'bool','intensity_scale':'binary_candidate',
        'representation_type':'candidate_mask','steps':[{'op':cls.operation_name,'op_id':cls.operation_id,'op_version':'1.0.0',**cls.defaults}]}
with path.open('a',encoding='utf-8') as stream:
    stream.write('\n'+''.join('  '+line+'\n' if line else '\n' for line in yaml.safe_dump(definitions,sort_keys=False).splitlines()))
out=ROOT/'Results/phase5_6_implementation';out.mkdir(exist_ok=True)
(out/'prespecified_design.json').write_text(json.dumps({'configurations':definitions,'settings':section,
    'mask_outputs_per_image':7,'expected_real_mask_outputs':118790,'expected_component_label_outputs':237580,
    'small_component_filter':False,'percentile_ties':'strict comparisons; equality excluded; constant images produce empty masks',
    'local_criterion':'abs signed median9 deviation in chosen polarity > max(3 DN, 0.10*abs(local median))',
    'morphology_criterion':'verified white/black top-hat residual > 3 DN; separate representations',
    'otsu':'exact rational between-class variance; smallest maximizing integer threshold; strict high partition; constants empty',
    'reference_sources':['https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html',
        'https://numpy.org/doc/stable/reference/generated/numpy.percentile.html',
        'https://docs.opencv.org/4.13.0/d7/d4d/tutorial_py_thresholding.html']},indent=2),encoding='utf-8')
print('Appended seven candidate configurations; prior definitions preserved.')
