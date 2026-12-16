"""Append the prespecified independent resolution design after Phase 5.6 acceptance."""
from pathlib import Path
import json,yaml
from DAL.Data_Preprocessing.Resolution_Transformation.resolution_operations import PIPELINES
from DAL.Data_Preprocessing.Resolution_Transformation.resolution_configuration import SAFE_SETTINGS
ROOT=Path(__file__).resolve().parents[2]
assert json.loads((ROOT/'Results/phase5_6_implementation/final_acceptance.json').read_text())['status']=='PASS'
path=ROOT/'Configuration/base_config.yaml';raw=path.read_text(encoding='utf-8');assert 'resolution_transformation' not in yaml.safe_load(raw)
section={**SAFE_SETTINGS,'active_pipelines':list(PIPELINES),'generate_visualizations':True,'figure_dpi':100,'reuse_verified_artifacts':True}
path.write_text(raw.replace('current_phase: "5.6"','current_phase: "5.7"')+'\n'+yaml.safe_dump({'resolution_transformation':section},sort_keys=False),encoding='utf-8')
definitions={}
for pid,kind in PIPELINES.items():
    op=kind();definitions[pid]={'description':'Independent grayscale interpolation; no recovered acquisition detail',
        'authorized_phase':'5.7','enabled':True,'fit_on_train_only':False,'fit_scope':'stateless','target_size':list(op.shape),
        'preserve_aspect_ratio':pid!='S4_bilinear_224square_v1','channel_mode':'gray_1ch','output_dtype':'float32',
        'intensity_scale':op.output_representation['intensity_scale'],'representation_type':'resized_grayscale',
        'steps':[{'op':op.operation_name,'op_id':op.operation_id,'op_version':'1.0.0',**op.defaults}]}
with (ROOT/'Configuration/preprocessing_pipelines.yaml').open('a',encoding='utf-8') as stream:
    stream.write('\n'+''.join('  '+line+'\n' if line else '\n' for line in yaml.safe_dump(definitions,sort_keys=False).splitlines()))
out=ROOT/'Results/phase5_7_implementation';out.mkdir(exist_ok=True)
(out/'prespecified_design.json').write_text(json.dumps({'settings':section,'configurations':definitions,'S0_alias':'P0',
    'expected_new_outputs':84850,'expected_synthetic_outputs':75,'relative_reference_tolerance':0.,
    'padding_content_shape':[224,134],'padding_left_right':[45,45],'rounding':'floor(24*224/40+0.5)=134',
    'historical_P5_revision':'Existing 224x136 RGB bicubic plan retained. This version uses nearest-integer 224x134 content, one grayscale channel and bilinear interpolation.',
    'reference_sources':['https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html','https://github.com/opencv/opencv/blob/4.13.0/modules/imgproc/src/resize.cpp']},indent=2),encoding='utf-8')
print('Prespecified five independent resolution arms; S0 reuses P0.')
