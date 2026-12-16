"""Independent read-only numerical audit of Phase 5.2 against NumPy formulas.

Run as: python -m Utilities.verify_phase5_2_outputs
Writes only Results/phase5_2_recovery/output_verification.json. No normalized
test pixels, no predictive models, and no production artifacts are changed.
Verification recomputations are reported separately from production transforms.
"""
from pathlib import Path
import time
import tracemalloc

import numpy as np

from Configuration.schema_validator import ConfigurationValidator
from DAL.Data_Preprocessing.Normalization.normalization_integrity import (
    read_rows, read_json, require, verify_normalization_sources,
)
from DAL.Data_Preprocessing.Normalization.normalization_artifact_reuse import load_verified_bundle
from DAL.Data_Preprocessing.Normalization.normalization_service import NormalizationService
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import PartitionAwareLoader
from DAL.Data_Preprocessing.Pipeline_Management.fit_scope_guard import FitScopeGuard
from Utilities.hashing import compute_bytes_sha256, compute_canonical_json_sha256, compute_file_sha256
from Utilities.io_utils import atomic_write_json


def main():
    start = time.perf_counter(); tracemalloc.start()
    root = Path(__file__).resolve().parents[1]
    validator = ConfigurationValidator(root)
    cfg = validator.load_normalization_config(); acq = validator.load_acquisition_config()
    registry = PipelineRegistry(Path(cfg.pipelines_config_path))
    source_report = verify_normalization_sources(acq, cfg, registry)
    loader = PartitionAwareLoader(acq, NormalizationService._to_loader_proxy(cfg))
    bundle = loader.validate_and_load_manifests()
    guard = FitScopeGuard([r.original_sample_id for r in bundle.train_refs],
                         [r.original_sample_id for r in bundle.validation_refs],bundle.test_sample_ids,
                         bundle.cv_fold_train_ids,bundle.cv_fold_val_ids)
    arrays = {part: np.stack([a for _, a in loader.iter_partition_samples(part)]) for part in ('train','validation')}
    train = arrays['train']; train_float = train.astype(np.float64)
    mean, std = float(train_float.mean()), float(train_float.std(ddof=0))
    q2,q25,q50,q75,q98 = np.percentile(train_float,[2,25,50,75,98],method='linear')
    src_fps = {**bundle.source_fingerprints, 'p0_pipeline_fingerprint': cfg.expected_p0_pipeline_fingerprint,
               'p0_preprocessing_fingerprint': cfg.expected_p0_preprocessing_fingerprint}
    sid_index = {r.original_sample_id:i for i,r in enumerate(bundle.train_refs)}
    ref_params = {'N4_global_zscore': {'train_mean':mean,'train_std':std},
                  'N5_global_robust': {'train_q25':float(q25),'train_median':float(q50),'train_q75':float(q75),'train_iqr':float(q75-q25)},
                  'N6_global_percentile': {'train_p_low_value':float(q2),'train_p_high_value':float(q98),'train_p_span':float(q98-q2)}}
    del train_float
    state_rows = []; pipeline_rows = []
    for pid in cfg.active_pipelines:
        directory = Path(cfg.output_preprocessing_root)/cfg.dataset_version/pid
        verified = load_verified_bundle(directory,cfg,registry.get(pid),bundle.train_refs,bundle.validation_refs,guard,src_fps)
        require(verified is not None, f'incomplete pipeline {pid}')
        summary = read_json(directory/'normalization_summary.json')
        effective = summary['effective_operation_parameters']
        require(effective.get('p_low',2)==2 and effective.get('p_high',98)==98 and
                effective.get('interpolation','linear')=='linear', 'audit expects approved P2/P98 linear definitions')
        state_fps = []
        if pid in ref_params:
            for fid in range(6):
                name='outer_train.json' if fid==0 else f'fold_{fid:02d}.json'
                state=read_json(directory/'fitted_states'/name)
                if fid==0:
                    params=ref_params[pid]; ids=set(sid_index)
                else:
                    ids=bundle.cv_fold_train_ids[fid]
                    # Direct NumPy reference, independent of production histogram fitting.
                    f=train[[sid_index[s] for s in sorted(ids)]].astype(np.float64)
                    if pid=='N4_global_zscore': params={'train_mean':float(f.mean()),'train_std':float(f.std(ddof=0))}
                    elif pid=='N5_global_robust':
                        a,b,c=np.percentile(f,[25,50,75],method='linear')
                        params={'train_q25':float(a),'train_median':float(b),'train_q75':float(c),'train_iqr':float(c-a)}
                    else:
                        a,b=np.percentile(f,[2,98],method='linear')
                        params={'train_p_low_value':float(a),'train_p_high_value':float(b),'train_p_span':float(b-a)}
                    del f
                for key,value in params.items():
                    require(abs(state['fitted_parameters'][key]-value)<=1e-10,f'{pid}/{name} parameter mismatch: {key}')
                require(not (ids & set(bundle.test_sample_ids)), 'test in fitted population')
                require(not (ids & {r.original_sample_id for r in bundle.validation_refs}), 'outer validation in fitted population')
                if fid: require(not (ids & bundle.cv_fold_val_ids[fid]), 'fold validation in fitted population')
                state_fps.append(state['fitted_state_fingerprint'])
                state_rows.append({'pipeline_id':pid,'population':'outer' if fid==0 else f'fold_{fid:02d}',
                    'samples':len(ids),'pixels':len(ids)*960,'parameters':params,
                    'leakage_check':'PASS','fingerprint':state['fitted_state_fingerprint']})
        manifest=read_rows(directory/'preprocessing_manifest.csv')
        numerical=read_rows(directory/'numerical_validation.csv')
        require(len(manifest)==len(numerical)==len(bundle.train_refs)+len(bundle.validation_refs),'output coverage mismatch')
        verified_hashes=0; clipped=0
        for part,refs in (('train',bundle.train_refs),('validation',bundle.validation_refs)):
            rows=read_rows(directory/f'{part}_manifest.csv')
            for row,ref,raw in zip(rows,refs,arrays[part]):
                x=raw.astype(np.float64)
                if pid=='N1_fixed_scale': y=x/255.0
                elif pid=='N2_image_minmax': y=(x-x.min())/np.ptp(x) if np.ptp(x)>1e-8 else np.zeros_like(x)
                elif pid=='N3_image_zscore': y=(x-x.mean())/x.std(ddof=0) if x.std(ddof=0)>1e-8 else np.zeros_like(x)
                elif pid=='N4_global_zscore': y=(x-mean)/std
                elif pid=='N5_global_robust': y=(x-q50)/(q75-q25)
                else:
                    lo,hi=(q2,q98) if pid=='N6_global_percentile' else np.percentile(x,[2,98],method='linear')
                    clipped+=int(np.count_nonzero(x<lo)+np.count_nonzero(x>hi))
                    y=(np.clip(x,lo,hi)-lo)/(hi-lo) if hi-lo>1e-8 else np.zeros_like(x)
                y=y.astype('<f4')
                require(y.shape==(40,24) and np.isfinite(y).all(),'invalid reference output')
                require(compute_bytes_sha256(y.tobytes(order='C'))==row['output_sha256'],
                        f'output hash mismatch {pid}/{ref.original_sample_id}')
                verified_hashes+=1
        require(clipped==summary['clipped_pixels_total'],'clipping count mismatch')
        fingerprint=compute_canonical_json_sha256({
            'dataset_version':cfg.dataset_version,'split_version':cfg.split_version,'pipeline_id':pid,
            'pipeline_fingerprint':registry.get(pid).pipeline_fingerprint,'source_fingerprints':src_fps,
            'config_fingerprint':cfg.config_fingerprint,'fitted_state_fingerprints':state_fps,
            'output_hashes':[[r['partition'],r['original_sample_id'],r['output_sha256']] for r in manifest],
            'records':[[r['partition'],r['original_sample_id'],float(r['min_value']),float(r['max_value']),
                        int(r['clipped_pixels']),r['passed']=='True'] for r in numerical]})
        require(fingerprint==summary['preprocessing_fingerprint'],'canonical output fingerprint mismatch')
        pipeline_rows.append({'pipeline_id':pid,'output_hashes_verified':verified_hashes,'fingerprint':fingerprint,
                              'clipped_pixels_verified':clipped,'status':'PASS'})
        print(f'{pid}: {verified_hashes:,} exact reference hashes verified',flush=True)
    before=read_json(root/'Results/phase5_2_recovery/upstream_artifacts_before.json')
    changed=[r['path'] for r in before if compute_file_sha256(root/r['path'])!=r['sha256']]
    require(not changed, f'upstream artifacts changed: {changed}')
    report={'status':'PASS','source_integrity':source_report,'pipelines':pipeline_rows,'fitted_states':state_rows,
            'production_transformations_in_this_audit':0,
            'independent_verification_transformations':sum(r['output_hashes_verified'] for r in pipeline_rows),
            'test_images_decoded':0,'source_images_changed':0,'upstream_artifacts_unchanged':len(before),
            'runtime_seconds':time.perf_counter()-start,'peak_tracemalloc_mb':tracemalloc.get_traced_memory()[1]/1024**2,
            'float64_parameter_absolute_tolerance':1e-10,'float32_output_hash_tolerance':'exact little-endian C-order bytes'}
    atomic_write_json(root/'Results/phase5_2_recovery/output_verification.json',report)
    tracemalloc.stop()
    print(f"PASS: {report['independent_verification_transformations']:,} output hashes; {len(state_rows)} fitted states; 0 test decodes")


if __name__=='__main__': main()
