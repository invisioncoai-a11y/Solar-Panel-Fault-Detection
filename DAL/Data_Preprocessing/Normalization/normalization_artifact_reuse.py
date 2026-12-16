"""Checksum-verified reuse of completed normalization audits and plot payloads.

Only output SHA-256 digests and small plotting samples are persisted; full normalized
image caches are unnecessary. Missing bundles are recomputed; incompatible or corrupt
completed bundles fail closed. Completion is marked last with the checksum manifest.
"""

from dataclasses import asdict, replace
from pathlib import Path
import json

import numpy as np

from Contracts.feature_contracts import NormalizationPipelineResult
from Utilities.hashing import compute_canonical_json_sha256, compute_file_sha256
from Utilities.io_utils import atomic_write_json
from .normalization_integrity import read_json, read_rows, require


def implementation_fingerprint():
    directory = Path(__file__).parent
    return compute_canonical_json_sha256({p.name: compute_file_sha256(p) for p in sorted(directory.glob('*.py'))})


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return {'__ndarray__': value.tolist(), 'dtype': str(value.dtype)}
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    return value


def _restore(value):
    if isinstance(value, dict):
        if '__ndarray__' in value:
            return np.asarray(value['__ndarray__'], dtype=value['dtype'])
        return {k: _restore(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_restore(v) for v in value]
    return value


def persist_completed_bundle(out_dir, payload, cfg):
    result = payload['result']
    target = out_dir / 'comparison_payload.json'
    checksums_path = out_dir / 'artifact_checksums.json'
    result = replace(result, generated_artifacts=result.generated_artifacts + [str(target), str(checksums_path)])
    payload = {**payload, 'result': result}
    obj = _jsonable({**payload, 'result': asdict(result)})
    obj['config_fingerprint'] = cfg.config_fingerprint
    obj['implementation_fingerprint'] = implementation_fingerprint()
    atomic_write_json(target, obj)
    files = [Path(p) for p in result.generated_artifacts if p != str(checksums_path)]
    files += [Path(p) for p in result.fitted_state_files]
    atomic_write_json(checksums_path, {
        'schema_version': '1.0.0',
        'files': {p.relative_to(out_dir).as_posix(): compute_file_sha256(p) for p in files},
    })
    return payload


def load_verified_bundle(out_dir, cfg, entry, train_refs, val_refs, fit_guard, source_fingerprints):
    meta_path = out_dir / 'preprocessing_metadata.json'
    if meta_path.exists():
        meta = read_json(meta_path)
        require(meta.get('config_fingerprint') == cfg.config_fingerprint and
                meta.get('pipeline_fingerprint') == entry.pipeline_fingerprint,
                f'incompatible existing artifacts at {out_dir}')
    marker = out_dir / 'artifact_checksums.json'
    if not marker.exists():
        return None
    checksums = read_json(marker)
    require(checksums.get('schema_version') == '1.0.0', 'unknown artifact checksum schema')
    required = {'preprocessing_manifest.csv', 'train_manifest.csv', 'validation_manifest.csv',
                'preprocessing_metadata.json', 'normalization_summary.json', 'numerical_validation.csv',
                'pipeline_config_snapshot.json', 'source_artifact_fingerprints.json',
                'fit_scope_validation.json', 'test_access_validation.json', 'preprocessing_fingerprint.sha256',
                'comparison_payload.json'}
    require(required <= set(checksums['files']), 'incomplete checksum inventory')
    for rel, expected in checksums['files'].items():
        path = (out_dir / rel).resolve()
        require(path.is_relative_to(out_dir.resolve()), 'artifact path escaped pipeline directory')
        if not path.exists():
            return None  # interrupted/incomplete compatible bundle can be repaired
        require(compute_file_sha256(path) == expected, f'artifact content checksum mismatch: {path}')
    obj = _restore(read_json(out_dir / 'comparison_payload.json'))
    require(obj.pop('config_fingerprint') == cfg.config_fingerprint, 'reused config mismatch')
    require(obj.pop('implementation_fingerprint') == implementation_fingerprint(), 'reused implementation mismatch')
    result = NormalizationPipelineResult(**obj['result'])
    require(result.status == 'COMPLETED_AND_VERIFIED', 'cannot reuse a failed pipeline')
    require(read_json(out_dir / 'source_artifact_fingerprints.json') == source_fingerprints, 'reused source fingerprint mismatch')
    for partition, refs in (('train', train_refs), ('validation', val_refs)):
        rows = read_rows(out_dir / f'{partition}_manifest.csv')
        require(len(rows) == len(refs), f'reused {partition} sample count mismatch')
        for row, ref in zip(rows, refs):
            require(row['partition'] == partition and row['original_sample_id'] == ref.original_sample_id and
                    row['original_class_name'] == ref.original_class_name and
                    row['file_sha256'] == ref.expected_file_sha256 and row['pixel_sha256'] == ref.expected_pixel_sha256 and
                    row['validation_passed'] == 'True' and len(row['output_sha256']) == 64,
                    'reused sample identity / output verification mismatch')
    if result.requires_fitting:
        expected_names = ['outer_train.json'] + [f'fold_{i:02d}.json' for i in range(1, 6)]
        require(result.fitted_states_count == len(expected_names), 'incomplete fitted state coverage')
        for fid, name in enumerate(expected_names):
            rel = f'fitted_states/{name}'
            require(rel in checksums['files'], f'missing state checksum: {name}')
            state = read_json(out_dir / rel)
            fp = state.pop('fitted_state_fingerprint')
            require(compute_canonical_json_sha256(state) == fp, f'fitted-state fingerprint mismatch: {name}')
            token = (fit_guard.authorize_outer_train_fit([r.original_sample_id for r in train_refs]) if fid == 0
                     else fit_guard.authorize_cv_fold_fit(fid, fit_guard.cv_fold_train_ids[fid]))
            require(state['fit_population_fingerprint'] == token.population_fingerprint and
                    state['fit_sample_count'] == token.sample_count and state['fit_pixel_count'] == token.sample_count * 960 and
                    state['fit_scope'] == token.fit_scope and state['cv_fold_id'] == token.cv_fold_id and
                    state['config_fingerprint'] == cfg.config_fingerprint and
                    state['dataset_version_fingerprint'] == cfg.expected_dataset_version_fingerprint and
                    state['split_fingerprint'] == cfg.expected_split_fingerprint and
                    state['cv_fingerprint'] == cfg.expected_cv_fingerprint, f'fitted-state provenance mismatch: {name}')
    obj['result'] = replace(result, reused_verified_artifacts=True)
    return obj
