"""Capture actual child-process exit codes without PowerShell stderr redirection ambiguity."""
from pathlib import Path
import json
import re
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[2]
name=sys.argv[1];args=sys.argv[2:]
out=root/'Results/phase5_4_implementation'
command=[sys.executable,'-B',*args]
start=time.perf_counter()
with (out/(name+'.log')).open('w',encoding='utf-8') as stream:
    result=subprocess.run(command,cwd=root,stdout=stream,stderr=subprocess.STDOUT)
payload={'command':command,'exit_code':result.returncode,'wall_seconds':time.perf_counter()-start}
log=(out/(name+'.log')).read_text(encoding='utf-8')
matched=re.search(r'Ran (\d+) tests? in ([\d.]+)s',log)
if matched:
    payload.update(tests_discovered=int(matched.group(1)),runner_seconds=float(matched.group(2)))
    for key in ('failures','errors','skipped'):
        m=re.search(key+r'=(\d+)',log);payload[key]=int(m.group(1)) if m else 0
    payload['passed']=payload['tests_discovered']-sum(payload[k] for k in ('failures','errors','skipped'))
(out/(name+'.json')).write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
print(json.dumps(payload,indent=2),flush=True)
raise SystemExit(result.returncode)
