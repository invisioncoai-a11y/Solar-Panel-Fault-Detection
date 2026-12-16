"""Execute real CLI only after the complete suite; keep first-run and reuse evidence separate."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'Results/phase5_4_implementation'
BASE=ROOT/'dataset/processed/preprocessing/clean_19972/noise_reduction_comparison'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def run(tag,pipeline=None):
    args=[sys.executable,'-B','RUN.py','--mode','preprocess-denoising','--config','Configuration/base_config.yaml']
    if pipeline:args+=['--pipeline',pipeline]
    start=time.perf_counter()
    with (OUT/(tag+'.log')).open('w',encoding='utf-8') as stream:
        result=subprocess.run(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    evidence={'command':args,'exit_code':result.returncode,'wall_seconds':time.perf_counter()-start}
    (OUT/(tag+'_cli.json')).write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    if result.returncode:raise RuntimeError(tag+' failed; inspect its log.')
    folder=BASE if pipeline is None else BASE/'selected'/pipeline
    data=read(folder/'execution_summary.json')
    (OUT/(tag+'.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(tag,evidence,'coverage',data['total_transformation_coverage'],'new',data['total_image_transformations'],flush=True)
    return data
def snapshot(result):
    return {p.relative_to(ROOT).as_posix():{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'mtime_ns':p.stat().st_mtime_ns}
            for row in result['pipeline_results'] for p in Path(row['output_dir']).rglob('*') if p.is_file()}
def main():
    tests=read(OUT/'full_suite_final.json')
    assert tests['exit_code']==0 and tests['passed']==tests['tests_discovered'] and tests['tests_discovered']>=115
    if sys.argv[1]=='initial':
        assert not (OUT/'real_initial.json').exists(),'Preserve initial run evidence.'
        first=run('real_initial')
        assert first['total_transformation_coverage']==first['total_image_transformations']==135760
        assert len(first['pipeline_results'])==8 and first['synthetic_transformations']==264
        (OUT/'bundles_before_reuse.json').write_text(json.dumps(snapshot(first),indent=2),encoding='utf-8')
        (OUT/'synthetic_validation.json').write_bytes((BASE/'synthetic_validation.json').read_bytes())
    elif sys.argv[1]=='reuse':
        first=read(OUT/'real_initial.json');before=read(OUT/'bundles_before_reuse.json')
        repeat=run('real_reuse');single=run('real_single_d4a','D4A_bilateral_d3_color10_space1');after=snapshot(repeat)
        changed=[p for p in before if before[p]!=after.get(p)]
        assert not changed and set(before)==set(after)
        assert repeat['total_image_transformations']==single['total_image_transformations']==0
        assert repeat['synthetic_transformations']==single['synthetic_transformations']==0
        assert repeat['reused_pipeline_count']==8 and single['reused_pipeline_count']==1
        assert repeat['comparison_fingerprint']==first['comparison_fingerprint']
        (OUT/'reuse_verification.json').write_text(json.dumps({'status':'PASS','files_checked':len(before),
            'changed_contents_or_timestamps':changed,'new_real_transformations_full':0,'new_real_transformations_single':0,
            'new_denoised_synthetic_outputs':0,'reused_bundles_full':8,'reused_bundles_single':1},indent=2),encoding='utf-8')
        print('PASS: all',len(before),'bundle file hashes and timestamps preserved.',flush=True)
    else:raise ValueError('Expected initial or reuse.')
if __name__=='__main__':main()
