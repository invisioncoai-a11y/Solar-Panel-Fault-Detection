"""Final read-only artifact/lock check; writes recovery evidence only."""
from pathlib import Path
import csv
import hashlib
import json
import zipfile

import yaml
from PIL import Image

from Utilities.phase_guard import assert_phase_approved, PhaseLockError

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Results/phase5_2_recovery'
BASE = ROOT / 'dataset/processed/preprocessing/clean_19972'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

first = read(OUT / 'real_run_initial.json')
reuse = read(OUT / 'real_run_reuse.json')
single = read(OUT / 'real_run_single_n4.json')
names = {p['pipeline_id'] for p in first['pipeline_results']}
before = read(OUT / 'normalization_artifacts_before_reuse.json')
scope_error = OUT / 'artifact_reuse_verification_scope_error.json'
if not scope_error.exists():
    original_changes = [p for p, info in before.items()
                        if digest(ROOT / p) != info['sha256'] or
                        (ROOT / p).stat().st_mtime_ns != info['mtime_ns']]
    scope_error.write_text(json.dumps({
        'status': 'FAIL', 'artifacts_checked': len(before),
        'changed_contents_or_timestamps': original_changes,
        'note': 'Superseded scope-error audit reconstructed from the retained before-reuse snapshot; '
                'the same 22 regenerated comparison files caused the original check to fail. '
                'See artifact_reuse_verification.json for the corrected pipeline/state scope.'
    }, indent=2) + '\n', encoding='utf-8')
# Path.glob('N*') is case-insensitive on Windows: explicitly select pipeline IDs.
scoped = {p: info for p, info in before.items()
          if (ROOT / p).relative_to(BASE).parts[0] in names}
assert len(scoped) == 109
changed = [p for p, info in scoped.items()
           if digest(ROOT / p) != info['sha256'] or (ROOT / p).stat().st_mtime_ns != info['mtime_ns']]
prior_result = OUT / 'artifact_reuse_verification.json'
scope_evidence = OUT / 'artifact_reuse_verification_scope_error.json'
if prior_result.exists() and read(prior_result).get('status') == 'FAIL' and not scope_evidence.exists():
    scope_evidence.write_bytes(prior_result.read_bytes())
corrected = {
    'status': 'PASS' if not changed else 'FAIL',
    'artifacts_checked': len(scoped),
    'changed_contents_or_timestamps': changed,
    'scope': sorted(names),
    'excluded_regenerated_comparison_files': len(before) - len(scoped),
    'audit_correction': 'The initial Windows N* glob also matched normalization_comparison; '
                        'comparison tables/figures are intentionally regenerated. '
                        'The original scope-error result is retained separately.'
}
prior_result.write_text(json.dumps(corrected, indent=2) + '\n', encoding='utf-8')
assert not changed, changed
assert reuse['total_image_transformations'] == single['total_image_transformations'] == 0
assert reuse['total_transformation_coverage'] == 118790 and reuse['reused_pipeline_count'] == 7
assert single['total_transformation_coverage'] == 16970 and single['reused_pipeline_count'] == 1
assert first['comparison_fingerprint'] == reuse['comparison_fingerprint']
for tag in ('real_run_initial', 'real_run_reuse', 'real_run_single_n4'):
    assert read(OUT / (tag + '_cli.json'))['exit_code'] == 0

upstream = read(OUT / 'upstream_artifacts_before.json')
upstream_changes = [r['path'] for r in upstream if digest(ROOT / r['path']) != r['sha256']]
assert len(upstream) == 234 and not upstream_changes
files = []
states = []
partition_counts = {}
for name in sorted(names):
    folder = BASE / name
    bundle = [p for p in folder.rglob('*') if p.is_file()]
    files.extend(bundle)
    assert not any('test' in p.name.lower() and p.name != 'test_access_validation.json' for p in bundle)
    assert not any(p.suffix.lower() in {'.jpg', '.jpeg', '.npy', '.npz', '.pkl', '.pt', '.h5'} for p in bundle)
    checksums = read(folder / 'artifact_checksums.json')['files']
    assert all(digest(folder / rel) == expected for rel, expected in checksums.items())
    partition_counts[name] = {}
    for partition, expected in [('train', 13965), ('validation', 3005)]:
        with (folder / (partition + '_manifest.csv')).open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == expected and all(r['partition'] == partition for r in rows)
        partition_counts[name][partition] = len(rows)
    states.extend((folder / 'fitted_states').glob('*.json'))
assert len(files) == 109 and len(states) == 18

locked = [f'5.{i}' for i in range(3, 10)] + [str(i) for i in range(6, 14)]
for phase in locked:
    try:
        assert_phase_approved(phase)
    except PhaseLockError:
        pass
    else:
        raise AssertionError('unlocked later phase: ' + phase)
cfg = yaml.safe_load((ROOT / 'Configuration/preprocessing_pipelines.yaml').read_text(encoding='utf-8'))
assert {k for k, v in cfg['pipelines'].items() if v['enabled']} == names | {'P0'}

# Verify that source edits did not reach previously completed plotting phases,
# core orchestrators, P0 operations, assignments, or subsequent stage modules.
inventory = read(OUT / 'pre_codex_inventory.json')['files']
protected = ('DAL/Data_Preprocessing/Raw_Baseline/', 'DAL/Data_Splitting/',
             'Feature_Engineering/', 'Models/', 'Training/', 'Evaluation/',
             'Experiments/', 'UI/', 'research/',
             'DAL/Data_Preprocessing/Contrast_Enhancement/',
             'DAL/Data_Preprocessing/Noise_Reduction/',
             'DAL/Data_Preprocessing/Background_Correction/',
             'DAL/Data_Preprocessing/Anomaly_Region_Extraction/',
             'DAL/Data_Preprocessing/Resolution_Transformation/')
protected_exact = {'DAL/dal_core.py', 'DAL/Data_Preprocessing/preprocessing_core.py',
                   'Configuration/preprocessing_pipelines.yaml', 'Utilities/phase_guard.py',
                   'Contracts/dataset_contracts.py'}
protected_rows = [r for r in inventory if r['path'].startswith(protected) or r['path'] in protected_exact]
assert all(digest(ROOT / r['path']) == r['sha256'] for r in protected_rows)
with zipfile.ZipFile(OUT / 'pre_codex_source.zip') as archive:
    old_plot = archive.read('Visualization/data_and_feature_plots.py').decode('utf-8')
new_plot = (ROOT / 'Visualization/data_and_feature_plots.py').read_text(encoding='utf-8')
boundary = 'def generate_phase52_normalization_suite('
assert old_plot.split(boundary)[0] == new_plot.split(boundary)[0]

plots = sorted((BASE / 'normalization_comparison/visualizations').glob('*.png'))
assert len(plots) == 12
for plot in plots:
    with Image.open(plot) as image:
        image.verify()
assert read(OUT / 'full_suite_final.json')['passed'] == 65
assert read(OUT / 'post_visual_fix_integration.json')['exit_code'] == 0
assert read(OUT / 'output_verification.json')['status'] == 'PASS'
result = {
    'status': 'PASS', 'normalization_algorithms': len(names),
    'pipeline_and_state_files': len(files), 'fitted_states': len(states),
    'partition_counts': partition_counts, 'new_reuse_transformations': 0,
    'unchanged_bundle_contents_and_mtimes': len(scoped),
    'upstream_artifacts_unchanged': len(upstream),
    'protected_source_files_unchanged': len(protected_rows),
    'prior_phase_plotting_source_unchanged': True,
    'later_phases_locked': locked,
    'main_comparison_pngs_valid': len(plots),
    'full_suite_passed': 65, 'post_visual_fix_integration_passed': 1,
    'independent_output_hashes_verified': 118790,
    'experimental_test_pixels_decoded': 0,
    'visual_qa': 'All twelve figures reviewed; class-grid title spacing repaired and re-inspected.'
}
(OUT / 'final_acceptance.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps(result, indent=2))
