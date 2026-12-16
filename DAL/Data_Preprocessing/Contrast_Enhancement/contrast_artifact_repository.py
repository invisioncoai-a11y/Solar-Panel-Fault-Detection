"""Contrast schema using Phase 5.2 atomic writers, payload serialization and checksum-last reuse."""
from dataclasses import asdict,replace
from pathlib import Path
import cv2
import numpy as np
from Contracts.feature_contracts import ContrastPipelineResult
from DAL.Data_Preprocessing.Normalization.normalization_artifact_reuse import _jsonable,_restore,load_verified_bundle
from DAL.Data_Preprocessing.Normalization.normalization_integrity import read_json,read_rows,require,verify_normalization_sources
from DAL.Data_Preprocessing.Normalization.normalization_service import NormalizationService
from DAL.Data_Preprocessing.Normalization.normalization_reporter import _csv_str
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import PartitionAwareLoader
from DAL.Data_Preprocessing.Pipeline_Management.fit_scope_guard import FitScopeGuard
from Utilities.hashing import compute_file_sha256,compute_canonical_json_sha256
from Utilities.io_utils import atomic_write_json,atomic_write_text

REQUIRED=('preprocessing_metadata.json','preprocessing_manifest.csv','train_manifest.csv',
          'validation_manifest.csv','operation_config.json','numerical_validation.csv',
          'contrast_diagnostic_summary.json','source_artifact_fingerprints.json',
          'test_access_validation.json','fit_scope_validation.json','preprocessing_fingerprint.sha256',
          'comparison_payload.json')


def write_rows(path,rows):
    headers=list(dict.fromkeys(key for row in rows for key in row))
    atomic_write_text(path,_csv_str(headers,[[row.get(key,'') for key in headers] for row in rows]))


def verify_dependencies(acq,config,registry):
    source=config.source
    report=verify_normalization_sources(acq,source,registry)
    loader=PartitionAwareLoader(acq,NormalizationService._to_loader_proxy(source))
    bundle=loader.validate_and_load_manifests()
    guard=FitScopeGuard([r.original_sample_id for r in bundle.train_refs],
                       [r.original_sample_id for r in bundle.validation_refs],bundle.test_sample_ids,
                       bundle.cv_fold_train_ids,bundle.cv_fold_val_ids)
    require(guard.run_self_verification_checks()['passed'] and bundle.test_access_audit['passed'],'existing scope guards failed')
    fps={**bundle.source_fingerprints,'p0_pipeline_fingerprint':source.expected_p0_pipeline_fingerprint,
         'p0_preprocessing_fingerprint':source.expected_p0_preprocessing_fingerprint}
    norm_fps={};state_fps={}
    for pid in source.active_pipelines:
        directory=Path(source.output_preprocessing_root)/source.dataset_version/pid
        verified=load_verified_bundle(directory,source,registry.get(pid),bundle.train_refs,bundle.validation_refs,guard,fps)
        require(verified is not None,f'Phase 5.2 prerequisite incomplete: {pid}')
        norm_fps[pid]=verified['result'].preprocessing_fingerprint
        for path in verified['result'].fitted_state_files:
            state_fps[f'{pid}/{Path(path).name}']=read_json(path)['fitted_state_fingerprint']
    require(len(norm_fps)==7 and len(state_fps)==18,'complete Phase 5.2 prerequisites required')
    fps.update(normalization_preprocessing_fingerprints=norm_fps,normalization_state_fingerprints=state_fps)
    report.update(normalization_pipelines_verified=7,normalization_fitted_states_verified=18)
    return loader,bundle,fps,report


def implementation_fingerprint():
    folder=Path(__file__).parent
    files=list(folder.glob('*.py'))
    files += [folder.parent/'Pipeline_Management'/name for name in ('pipeline_builder.py','pipeline_executor.py')]
    return compute_canonical_json_sha256({'files':{p.name:compute_file_sha256(p) for p in sorted(files)},
                                         'numpy':np.__version__,'opencv':cv2.__version__})


def bundle_identity(config,entry,operation,source_fps):
    return {'schema_version':'1.0.0','pipeline_id':entry.pipeline_id,
            'pipeline_fingerprint':entry.pipeline_fingerprint,'operation_fingerprint':operation.get_fingerprint(),
            'config_fingerprint':config.config_fingerprint,'source_fingerprints':source_fps,
            'implementation_fingerprint':implementation_fingerprint()}


def preprocessing_fingerprint(identity,rows):
    return compute_canonical_json_sha256({'identity':identity,
        'output_hashes':[[r['partition'],r['original_sample_id'],r['output_sha256']] for r in rows]})


def load_contrast_bundle(directory,identity,train_refs,val_refs):
    directory=Path(directory);meta=directory/'preprocessing_metadata.json';marker=directory/'artifact_checksums.json'
    if not meta.exists():
        if directory.exists() and any(directory.iterdir()): raise RuntimeError('Unrecognized existing contrast artifacts; refusing overwrite.')
        return None
    metadata=read_json(meta)
    require(metadata['identity']==identity,'incompatible contrast artifact identity; refusing overwrite')
    if not marker.exists(): return None
    checks=read_json(marker)
    require(checks.get('schema_version')=='1.0.0' and set(checks['files'])==set(REQUIRED),'incomplete/unknown contrast checksum inventory')
    missing=False
    for relative,sha in checks['files'].items():
        path=(directory/relative).resolve()
        require(path.is_relative_to(directory.resolve()),'contrast artifact path escaped directory')
        if not path.exists(): missing=True;continue
        require(compute_file_sha256(path)==sha,f'contrast checksum mismatch: {relative}')
    if missing: return None
    rows=read_rows(directory/'preprocessing_manifest.csv')
    require(rows==read_rows(directory/'train_manifest.csv')+read_rows(directory/'validation_manifest.csv'),'contrast partition manifests disagree')
    refs=list(train_refs)+list(val_refs)
    require(len(rows)==len(refs),'contrast manifest coverage mismatch')
    for row,ref in zip(rows,refs):
        expected={'original_sample_id':ref.original_sample_id,'original_image_id':ref.original_image_id,
                  'partition':ref.partition,'original_filepath':ref.original_filepath,'original_class_name':ref.original_class_name,
                  'multiclass_label_id':str(ref.multiclass_label_id),'binary_label_id':str(ref.binary_label_id),
                  'similarity_group_id':ref.similarity_group_id,'file_sha256':ref.expected_file_sha256,
                  'pixel_sha256':ref.expected_pixel_sha256,'output_shape':'40x24','output_channels':'1',
                  'output_dtype':'float32','validation_passed':'True'}
        require(all(row[k]==v for k,v in expected.items()),'reused contrast identity/geometry/label mismatch')
    fp=preprocessing_fingerprint(identity,rows)
    require(fp==metadata['preprocessing_fingerprint']==(directory/'preprocessing_fingerprint.sha256').read_text().strip(),
            'contrast canonical fingerprint mismatch')
    payload=_restore(read_json(directory/'comparison_payload.json'))
    result=ContrastPipelineResult(**payload['result'])
    require(result.preprocessing_fingerprint==fp and result.invalid_outputs_count==0 and
            result.train_processed_count==len(train_refs) and result.validation_processed_count==len(val_refs),
            'reused contrast summary mismatch')
    payload['result']=replace(result,reused_verified_artifacts=True)
    return payload


def persist_contrast_bundle(directory,identity,operation,entry,manifest,numerical,payload,test_report):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    # Defend persistence itself as well as the service's earlier compatibility gate.
    result=payload['result']
    existing=directory/'preprocessing_metadata.json'
    if existing.exists():
        old=read_json(existing)
        require(old['identity']==identity and old['preprocessing_fingerprint']==result.preprocessing_fingerprint,
                'incompatible contrast persistence; refusing overwrite')
    generated=[str(directory/name) for name in (*REQUIRED,'artifact_checksums.json')]
    result=replace(result,generated_artifacts=generated)
    payload={**payload,'result':result}
    atomic_write_json(directory/'preprocessing_metadata.json',{'identity':identity,'preprocessing_fingerprint':result.preprocessing_fingerprint})
    write_rows(directory/'preprocessing_manifest.csv',manifest)
    for partition in ('train','validation'):
        write_rows(directory/(partition+'_manifest.csv'),[r for r in manifest if r['partition']==partition])
    write_rows(directory/'numerical_validation.csv',numerical)
    atomic_write_json(directory/'operation_config.json',{'pipeline':asdict(entry),'operation':asdict(operation.to_metadata()),
        'mathematical_bounds':operation.bounds,'opencv_version':cv2.__version__,'numpy_version':np.__version__,
        'tile_geometry':getattr(operation,'geometry',None)})
    atomic_write_json(directory/'contrast_diagnostic_summary.json',asdict(result))
    atomic_write_json(directory/'source_artifact_fingerprints.json',identity['source_fingerprints'])
    atomic_write_json(directory/'test_access_validation.json',{**test_report,'experimental_test_images_accessed':0,
        'test_transforms':0,'test_caches':0,'test_statistics':0,'test_visualizations':0})
    atomic_write_json(directory/'fit_scope_validation.json',{'passed':True,'fit_scope':'stateless','dataset_fits':0,'fitted_states':0})
    atomic_write_text(directory/'preprocessing_fingerprint.sha256',result.preprocessing_fingerprint+'\n')
    atomic_write_json(directory/'comparison_payload.json',_jsonable({**payload,'result':asdict(result)}))
    atomic_write_json(directory/'artifact_checksums.json',{'schema_version':'1.0.0',
        'files':{name:compute_file_sha256(directory/name) for name in REQUIRED}})
    return payload
