"""Persist subprocess output and actual exit/test counts without replacing prior logs."""
from pathlib import Path
import json
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'Results/project_completion'
name=sys.argv[1]
if not re.fullmatch(r'[a-zA-Z0-9_-]+',name): raise ValueError('Invalid run name')
if (OUT/(name+'.json')).exists() or (OUT/(name+'.log')).exists():
    raise RuntimeError('Run already recorded; use a new name')
command=[sys.executable,'-B',*sys.argv[2:]]
start=time.perf_counter()
with (OUT/(name+'.log')).open('w',encoding='utf-8') as stream:
    result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
payload={'command':command,'exit_code':result.returncode,'wall_seconds':time.perf_counter()-start}
log=(OUT/(name+'.log')).read_text(encoding='utf-8')
match=re.search(r'Ran (\d+) tests? in ([\d.]+)s',log)
if match:
    payload.update(tests_discovered=int(match.group(1)),runner_seconds=float(match.group(2)))
    for key in ('failures','errors','skipped'):
        count=re.search(key+r'=(\d+)',log)
        payload[key]=int(count.group(1)) if count else 0
    payload['passed']=payload['tests_discovered']-sum(payload[k] for k in ('failures','errors','skipped'))
(OUT/(name+'.json')).write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
print(json.dumps(payload,indent=2),flush=True)
if result.returncode: print(log[-6000:],flush=True)
raise SystemExit(result.returncode)
