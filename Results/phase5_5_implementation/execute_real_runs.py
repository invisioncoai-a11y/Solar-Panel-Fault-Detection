"""Capture actual initial production and verified reuse after Phase 5.5 tests pass."""
from pathlib import Path
import hashlib,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'Results/phase5_5_implementation'
COMPARISON=ROOT/'dataset/processed/preprocessing/clean_19972/background_correction_comparison'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def snapshot(result):
    return {p.relative_to(ROOT).as_posix():{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'mtime_ns':p.stat().st_mtime_ns}
        for r in result['pipeline_results'] for p in Path(r['output_dir']).rglob('*') if p.is_file()}
def main():
    checks=read(OUT/'stage_tests.json');assert checks['exit_code']==0 and checks['passed']==checks['tests_discovered']>=28
    mode=sys.argv[1];assert mode in ('initial','reuse')
    tag='real_'+mode
    if mode=='initial':assert not (OUT/'real_initial.json').exists(),'Preserve first-run evidence.'
    command=[sys.executable,'-B','RUN.py','--mode','preprocess-background','--config','Configuration/base_config.yaml']
    tick=time.perf_counter()
    with (OUT/(tag+'.log')).open('w',encoding='utf-8') as stream:p=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    cli={'command':command,'exit_code':p.returncode,'wall_seconds':time.perf_counter()-tick}
    (OUT/(tag+'_cli.json')).write_text(json.dumps(cli,indent=2),encoding='utf-8')
    assert p.returncode==0,'Production command failed; inspect '+tag+'.log'
    result=read(COMPARISON/'execution_summary.json');assert result['total_transformation_coverage']==101820
    (OUT/(tag+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    if mode=='initial':
        assert result['total_image_transformations']==101820 and result['synthetic_transformations']==78
        (OUT/'bundles_before_reuse.json').write_text(json.dumps(snapshot(result),indent=2),encoding='utf-8')
        (OUT/'synthetic_validation.json').write_bytes((COMPARISON/'synthetic_validation.json').read_bytes())
    else:
        before=read(OUT/'bundles_before_reuse.json');after=snapshot(result);first=read(OUT/'real_initial.json')
        assert before==after and len(after)==90
        assert result['total_image_transformations']==result['synthetic_transformations']==0 and result['reused_pipeline_count']==6
        assert first['comparison_fingerprint']==result['comparison_fingerprint']
        (OUT/'reuse_verification.json').write_text(json.dumps({'status':'PASS','files_checked':90,'changed_contents_or_timestamps':[],
            'new_real_transformations':0,'new_synthetic_transformations':0,'reused_bundles':6},indent=2),encoding='utf-8')
    print(tag,cli,'coverage',result['total_transformation_coverage'],'new',result['total_image_transformations'],flush=True)
if __name__=='__main__':main()
