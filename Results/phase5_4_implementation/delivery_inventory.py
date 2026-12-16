"""Inventory the completed Phase 5.4 delivery without touching older artifacts."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Results/phase5_4_implementation'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    acceptance = read(OUT / 'final_acceptance.json')
    assert acceptance['status'] == 'PASS'
    changes = read(OUT / 'source_changes.json')
    first = read(OUT / 'real_initial.json')
    report = ROOT / 'Documentation/Implementation/Phase_5_4_Noise_Reduction_Report.md'
    assert report.exists() and 'COMPLETE_AND_VERIFIED' in report.read_text(encoding='utf-8')
    paths = {ROOT / path for values in changes.values() for path in values}
    for result in first['pipeline_results']:
        paths.update(p for p in Path(result['output_dir']).rglob('*') if p.is_file())
    paths.update(p for p in Path(first['comparison_dir']).rglob('*') if p.is_file())
    target = OUT / 'delivered_artifacts.json'
    paths.update(p for p in OUT.rglob('*') if p.is_file() and p != target and '__pycache__' not in p.parts)
    rows = [{'path': p.relative_to(ROOT).as_posix(), 'bytes': p.stat().st_size,
             'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(paths)]
    target.write_text(json.dumps({'status': 'PASS', 'files': rows, 'count': len(rows),
                                  'source_files_created': len(changes['created']),
                                  'source_files_modified': len(changes['modified'])}, indent=2) + '\n', encoding='utf-8')
    print(f'Inventoried {len(rows)} delivered files; {len(changes["created"])} source/test/doc files created; '
          f'{len(changes["modified"])} modified. Existing delivery inventories were not rewritten.')


if __name__ == '__main__':
    main()
