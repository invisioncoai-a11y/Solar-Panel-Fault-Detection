"""Run the authorized real CLI after the full suite, preserving independent run evidence."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'Results/phase5_3_implementation'
BASE=ROOT/'dataset/processed/preprocessing/clean_19972'

def read(p):return json.loads(p.read_text(encoding='utf-8'))

def run(tag,pipeline=None):
    args=[sys.executable,'-B','RUN.py','--mode','preprocess-contrast','--config','Configuration/base_config.yaml']
    if pipeline:args+=['--pipeline',pipeline]
    start=time.perf_counter()
    with (OUT/(tag+'.log')).open('w',encoding='utf-8') as stream:
        process=subprocess.run(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    evidence={'command':args,'exit_code':process.returncode,'wall_seconds':time.perf_counter()-start}
    (OUT/(tag+'_cli.json')).write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    if process.returncode:raise RuntimeError(f'{tag} failed with exit {process.returncode}; inspect log.')
    folder=BASE/'contrast_enhancement_comparison'
    if pipeline:folder=folder/'selected'/pipeline
    result=read(folder/'execution_summary.json')
    (OUT/(tag+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(tag,evidence,'coverage',result['total_transformation_coverage'],'new',result['total_image_transformations'],flush=True)
    return result

def snapshot(result):
    return {p.relative_to(ROOT).as_posix():{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'mtime_ns':p.stat().st_mtime_ns}
            for r in result['pipeline_results'] for p in Path(r['output_dir']).rglob('*') if p.is_file()}

def main():
    tests=read(OUT/'full_suite_final.json')
    assert tests['exit_code']==0 and tests['passed']==tests['tests_discovered'] and tests['tests_discovered']>=85
    mode=sys.argv[1]
    if mode=='initial':
        assert not (OUT/'real_initial.json').exists(),'Preserve the first execution evidence.'
        result=run('real_initial')
        assert result['total_transformation_coverage']==152730 and len(result['pipeline_results'])==9
        (OUT/'contrast_bundles_before_reuse.json').write_text(json.dumps(snapshot(result),indent=2),encoding='utf-8')
    elif mode=='reuse':
        first=read(OUT/'real_initial.json');before=read(OUT/'contrast_bundles_before_reuse.json')
        repeat=run('real_reuse');single=run('real_single_c2a','C2A_clahe_grid2x2_clip2')
        after=snapshot(repeat);changed=[p for p in before if before[p]!=after.get(p)]
        check={'status':'PASS' if not changed else 'FAIL','files_checked':len(before),
               'changed_contents_or_timestamps':changed,'new_transformations_full':repeat['total_image_transformations'],
               'new_transformations_single':single['total_image_transformations']}
        (OUT/'artifact_reuse_verification.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
        assert not changed and repeat['total_image_transformations']==single['total_image_transformations']==0
        assert repeat['comparison_fingerprint']==first['comparison_fingerprint']
        assert repeat['reused_pipeline_count']==9 and single['reused_pipeline_count']==1
        print('PASS: reused all',len(before),'pipeline files without content or timestamp changes.',flush=True)
    else:raise ValueError(mode)

if __name__=='__main__':main()
