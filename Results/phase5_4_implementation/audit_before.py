"""Freeze prior source/artifact inventory and independently audit Phase 5.3 read-only."""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import zipfile
import numpy, scipy, cv2, matplotlib

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'Results/phase5_4_implementation'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    assert not (OUT/'initial_workspace_audit.json').exists(), 'Preserve the original audit.'
    free=shutil.disk_usage(ROOT); assert free.free>2*1024**3
    sources=[]
    for name in ('DAL','Configuration','Contracts','Utilities','Visualization','Tests','Documentation','research',
                 'Feature_Engineering','Models','Training','Evaluation','Experiments','UI'):
        sources.extend(p for p in (ROOT/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    sources.append(ROOT/'RUN.py')
    artifacts=[p for p in (ROOT/'dataset/processed').rglob('*') if p.is_file()]
    evidence=[p for p in (ROOT/'Results').rglob('*') if p.is_file() and OUT not in p.parents and '__pycache__' not in p.parts]
    rows=[{'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}
          for p in sorted(set(sources+artifacts+evidence))]
    audit={'git_present':(ROOT/'.git').exists(),'python':sys.executable,'python_version':sys.version,
           'versions':{m.__name__:m.__version__ for m in (numpy,scipy,cv2,matplotlib)},'disk_free_bytes':free.free,
           'sources':len(sources),'processed_artifacts':len(artifacts),'prior_evidence':len(evidence),'files':rows}
    (OUT/'initial_workspace_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    with zipfile.ZipFile(OUT/'source_before.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sources:z.write(p,p.relative_to(ROOT).as_posix())
    # Compare actual bytes with the prior delivery, not merely a reported status.
    previous=json.loads((ROOT/'Results/phase5_3_implementation/delivered_artifacts.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/r['path'])==r['sha256'] for r in previous['files'])
    print('Snapshot saved; prior delivery hashes matched. Starting independent upstream audit.',flush=True)
    import Utilities.verify_phase5_3_outputs as verifier
    from Utilities.io_utils import atomic_write_json
    verifier.atomic_write_json=lambda path,data:atomic_write_json(OUT/'upstream_integrity_verification.json',data)
    verifier.main()
    print('Read-only upstream audit complete.',flush=True)

if __name__=='__main__':main()
