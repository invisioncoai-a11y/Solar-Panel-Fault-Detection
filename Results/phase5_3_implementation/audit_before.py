"""Preserve the current workspace and run the existing independent audit read-only."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Results/phase5_3_implementation'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    inventory = OUT / 'before_inventory.json'
    if inventory.exists():
        raise RuntimeError('Before inventory already exists; do not overwrite the recovery reference.')
    sources = []
    for folder in ('DAL', 'Configuration', 'Contracts', 'Utilities', 'Visualization', 'Tests',
                   'Documentation', 'research', 'Feature_Engineering', 'Models', 'Training',
                   'Evaluation', 'Experiments', 'UI'):
        sources.extend(p for p in (ROOT / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    sources.append(ROOT / 'RUN.py')
    artifacts = [p for p in (ROOT / 'dataset/processed').rglob('*') if p.is_file()]
    prior_evidence = [p for p in (ROOT / 'Results/phase5_2_recovery').rglob('*') if p.is_file()]
    rows = [{'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size,
             'mtime_ns':p.stat().st_mtime_ns} for p in sorted(set(sources+artifacts+prior_evidence))]
    inventory.write_text(json.dumps({'sources':len(sources),'processed_artifacts':len(artifacts),
                                    'prior_evidence':len(prior_evidence),'files':rows},indent=2),encoding='utf-8')
    with zipfile.ZipFile(OUT / 'source_before.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for p in sources: archive.write(p,p.relative_to(ROOT).as_posix())
    # Reuse the existing verifier unchanged, directing only its audit report to this phase.
    import Utilities.verify_phase5_2_outputs as verifier
    from Utilities.io_utils import atomic_write_json
    verifier.atomic_write_json = lambda path, data: atomic_write_json(OUT / 'phase52_independent_before.json',data)
    verifier.main()
    print(f'Preserved {len(sources)} source/doc files and {len(artifacts)} processed artifacts.',flush=True)

if __name__ == '__main__': main()
