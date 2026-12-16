"""Non-destructive recovery inventory; no image decoding or model execution."""
from pathlib import Path
import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Results/project_completion'

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2), encoding='utf-8')

def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'initial_inventory.json').exists():
        raise RuntimeError('Initial recovery snapshot already exists; preserve it.')
    inventory=[]
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or OUT in path.parents:
            continue
        relative=path.relative_to(ROOT).as_posix()
        stat=path.stat()
        row={'path':relative,'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
        if not relative.startswith('dataset/InfraredSolarModules/extracted/'):
            row['sha256']=sha(path)
        inventory.append(row)
    write('initial_inventory.json',inventory)
    reports=[]
    for path in sorted((ROOT/'Documentation/Implementation').glob('*.md')):
        text=path.read_text(encoding='utf-8-sig')
        reports.append({'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),
            'headings':[line for line in text.splitlines() if line.startswith('#')],
            'acceptance_excerpt':text[-3500:]})
    write('implementation_reports_review.json',reports)
    evidence=[]
    for path in sorted((ROOT/'Results').rglob('*.json')):
        if OUT in path.parents: continue
        value=json.loads(path.read_text(encoding='utf-8-sig'))
        evidence.append({'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),
            'top_level_keys':list(value) if isinstance(value,dict) else ['array'],
            'summary':{k:v for k,v in value.items() if not isinstance(v,(dict,list))} if isinstance(value,dict) else {}})
    write('historical_evidence_review.json',evidence)
    sources=[]
    for name in ('Configuration','Contracts','DAL','Evaluation','Experiments','Feature_Engineering','Models','Tests','Training','UI','Utilities','Visualization'):
        for path in sorted((ROOT/name).rglob('*.py')):
            text=path.read_text(encoding='utf-8-sig'); tree=ast.parse(text)
            sources.append({'path':path.relative_to(ROOT).as_posix(),'lines':len(text.splitlines()),
                'definitions':[n.name for n in ast.walk(tree) if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))],
                'test_methods':sum(isinstance(n,ast.FunctionDef) and n.name.startswith('test_') for n in ast.walk(tree)),
                'placeholder':len(tree.body)<=1 or 'execute_placeholder' in text})
    write('source_review.json',sources)
    import psutil
    environment={'python':sys.executable,'version':sys.version,'platform':platform.platform(),
        'cpu':platform.processor(),'logical_cpus':os.cpu_count(),'physical_cpus':psutil.cpu_count(logical=False),
        'memory':psutil.virtual_memory()._asdict(),'disk':shutil.disk_usage(ROOT)._asdict(),
        'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},
        'gpu':{'name':'GeForce MX110','vram_mib':2048,'driver':'457.49','nvidia_smi_cuda':'11.1','torch_installed':False},
        'git_present':(ROOT/'.git').exists()}
    write('environment.json',environment)
    phases=[]
    descriptions={'0':'Product audit','1':'Dataset acquisition and inspection','2':'Literature review','3':'Methodology and architecture',
        '4':'DAL foundation','5.1':'Raw baseline','5.2':'Normalization','5.3':'Contrast','5.4':'Denoising','5.5':'Background correction',
        '5.6':'Candidate regions','5.7':'Resolution transformation','5.8':'Pipeline integration','5.9':'Final preprocessing verification',
        '6':'Feature engineering','7':'Classical ML','8':'Deep learning','9':'Experiments and ablations','10':'Final evaluation',
        '11':'User interface','12':'System verification','13':'Final delivery'}
    for phase,description in descriptions.items():
        prior=phase in ('0','1','2','3','4','5.1','5.2','5.3','5.4','5.5','5.6')
        phases.append({'phase':phase,'description':description,
            'implementation_status':'IMPLEMENTED_NOT_VERIFIED' if prior or phase=='5.7' else 'NOT_STARTED',
            'execution_status':'IMPLEMENTED_NOT_VERIFIED' if prior or phase=='5.7' else 'NOT_STARTED',
            'verification_status':'IMPLEMENTED_NOT_VERIFIED' if prior or phase=='5.7' else 'LOCKED',
            'remaining_work':'Verify persisted historical evidence and current fingerprints' if prior else
                'Resume reuse, separate numerical audit, visual review and final acceptance' if phase=='5.7' else 'Complete after prerequisites pass'})
    progress={'updated_utc':datetime.now(timezone.utc).isoformat(),'current_active_phase':'recovery audit',
        'last_successfully_completed_operation':'Non-destructive workspace, report, evidence and environment inventory',
        'phases':phases,'completed_tasks':['Read complete recovery request','Inspected all requested layer directories, reports, evidence, configuration and CLI','Confirmed Python 3.12.10; no Git repository','Identified incomplete Phase 5.7 acceptance and placeholders for Phases 6-13'],
        'remaining_tasks':['Fresh source and artifact integrity verification','Finish Phases 5.7, 5.8, 5.9 sequentially','Implement and execute Phases 6-13'],
        'existing_artifacts':['initial_inventory.json','implementation_reports_review.json','historical_evidence_review.json','source_review.json','environment.json'],
        'current_execution_commands':[],'detected_blockers':[], 'verification_results':{},'training_checkpoints':[],
        'next_action':'Run existing Phase 5.7 dependency checks and immutable bundle reuse; preserve prior evidence',
        'test_partition_status':'LOCKED','authorization':'User authorizes Phases 5.5-13 sequentially after prerequisite verification; no commits or pushes'}
    write('progress.json',progress)
    lines=['# Project Completion Tracker','','Recovery started 2026-12-14 (Asia/Amman). No project source changed during initial audit.',
        '','Machine-readable checkpoint: `Results/project_completion/progress.json`.',
        '','| Phase | Description | Implementation Status | Execution Status | Verification Status | Remaining Work |',
        '|---|---|---|---|---|---|']
    for p in phases: lines.append('| '+' | '.join(str(p[k]) for k in ('phase','description','implementation_status','execution_status','verification_status','remaining_work'))+' |')
    lines+=['','Current action: fresh integrity verification, then finish Phase 5.7.','',
        'No trained models, feature matrices, final test results or functional UI were found. Test access remains locked.',
        'The original README describes Phase 3 and is stale. Historical reports and artifacts are preserved.']
    (ROOT/'Documentation/Implementation/PROJECT_COMPLETION_TRACKER.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'files_inventoried':len(inventory),'reports_reviewed':len(reports),'evidence_json_reviewed':len(evidence),
        'source_modules_reviewed':len(sources),'test_methods':sum(r['test_methods'] for r in sources),
        'checkpoint_files':[r['path'] for r in inventory if Path(r['path']).suffix in ('.pt','.pth','.joblib','.pkl','.onnx')],
        'disk_free_bytes':environment['disk']['free']},indent=2),flush=True)

if __name__=='__main__': main()
