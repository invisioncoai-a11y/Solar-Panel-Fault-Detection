"""Representation-aware adapter using existing atomic writers, CSV and payload serialization.

Unlike the frozen contrast repository, this schema accepts explicitly typed masks
and non-native geometries. It never persists full transformed image collections.
"""
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from Contracts.feature_contracts import RepresentationPipelineResult
from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_artifact_repository import write_rows
from DAL.Data_Preprocessing.Normalization.normalization_artifact_reuse import _jsonable,_restore
from DAL.Data_Preprocessing.Normalization.normalization_integrity import read_json,read_rows,require
from Utilities.hashing import compute_file_sha256,compute_canonical_json_sha256,compute_bytes_sha256
from Utilities.io_utils import atomic_write_json,atomic_write_text

REQUIRED=('preprocessing_metadata.json','preprocessing_manifest.csv','train_manifest.csv','validation_manifest.csv',
          'operation_config.json','numerical_validation.csv','source_artifact_fingerprints.json','test_access_validation.json',
          'fit_scope_validation.json','comparison_payload.json','preprocessing_fingerprint.sha256')

def array_hash(array):
    return compute_bytes_sha256(np.ascontiguousarray(array,dtype=array.dtype.newbyteorder('<')).tobytes())

def fingerprint(identity,rows):
    return compute_canonical_json_sha256({'identity':identity,'manifest':[{k:str(v) for k,v in row.items()} for row in rows]})

def manifest_row(ref,pid,output,representation):
    return {'pipeline_id':pid,'original_sample_id':ref.original_sample_id,'original_image_id':ref.original_image_id,
        'original_filepath':ref.original_filepath,'original_class_name':ref.original_class_name,
        'multiclass_label_id':ref.multiclass_label_id,'binary_label_id':ref.binary_label_id,
        'similarity_group_id':ref.similarity_group_id,'partition':ref.partition,
        'file_sha256':ref.expected_file_sha256,'pixel_sha256':ref.expected_pixel_sha256,
        'output_shape':'x'.join(map(str,output.shape)),'output_dtype':str(output.dtype),'output_channels':representation['channels'],
        'representation_type':representation['representation_type'],'intensity_scale':representation['intensity_scale'],
        'output_sha256':array_hash(output),'validation_passed':True}

def validate_rows(rows,refs,representation,pid):
    require(len(rows)==len(refs),'Representation manifest coverage mismatch')
    for row,ref in zip(rows,refs):
        expected={'pipeline_id':pid,'original_sample_id':ref.original_sample_id,'original_image_id':ref.original_image_id,
            'original_filepath':ref.original_filepath,'original_class_name':ref.original_class_name,
            'multiclass_label_id':str(ref.multiclass_label_id),'binary_label_id':str(ref.binary_label_id),
            'similarity_group_id':ref.similarity_group_id,'partition':ref.partition,
            'file_sha256':ref.expected_file_sha256,'pixel_sha256':ref.expected_pixel_sha256,
            'output_shape':'x'.join(map(str,representation['shape'])),'output_dtype':representation['dtype'],
            'output_channels':str(representation['channels']),'representation_type':representation['representation_type'],
            'intensity_scale':representation['intensity_scale'],'validation_passed':'True'}
        require(all(str(row[k])==str(v) for k,v in expected.items()),'Representation identity, label or geometry mismatch')
        require(len(row['output_sha256'])==64,'Missing output fingerprint')
        if representation['representation_type']=='candidate_mask':
            packed=bytes.fromhex(row['packed_mask_hex']);require(len(packed)==120,'Invalid mask reference size')
            mask=np.unpackbits(np.frombuffer(packed,np.uint8),bitorder='little').astype(bool).reshape(40,24)
            require(array_hash(mask)==row['output_sha256'],'Packed candidate reference does not reproduce its output hash')

def load_bundle(directory,identity,train_refs,val_refs):
    directory=Path(directory);meta=directory/'preprocessing_metadata.json';marker=directory/'artifact_checksums.json'
    if not meta.exists():
        require(not directory.exists() or not any(directory.iterdir()),'Unrecognized representation artifacts; refusing overwrite')
        return None
    metadata=read_json(meta);require(metadata['identity']==identity,'Incompatible representation identity; refusing overwrite')
    if not marker.exists():return None
    checks=read_json(marker);require(checks.get('schema_version')=='1.0.0' and set(checks['files'])==set(REQUIRED),'Unknown representation checksum inventory')
    missing=False
    for name,sha in checks['files'].items():
        path=directory/name
        if not path.exists():missing=True;continue
        require(compute_file_sha256(path)==sha,'Representation checksum mismatch: '+name)
    if missing:return None
    rows=read_rows(directory/'preprocessing_manifest.csv')
    require(rows==read_rows(directory/'train_manifest.csv')+read_rows(directory/'validation_manifest.csv'),'Partition records disagree')
    validate_rows(rows,list(train_refs)+list(val_refs),identity['output_representation'],identity['pipeline_id'])
    fp=fingerprint(identity,rows);require(fp==metadata['preprocessing_fingerprint']==(directory/'preprocessing_fingerprint.sha256').read_text().strip(),'Canonical representation fingerprint mismatch')
    payload=_restore(read_json(directory/'comparison_payload.json'));result=RepresentationPipelineResult(**payload['result'])
    require(result.preprocessing_fingerprint==fp and result.output_representation==identity['output_representation'] and
        result.train_processed_count==len(train_refs) and result.validation_processed_count==len(val_refs) and result.invalid_outputs_count==0,'Invalid representation summary')
    payload['result']=replace(result,reused_verified_artifacts=True)
    return payload

def persist_bundle(directory,identity,operations,entry,rows,numerical,payload,test_report,fit_report):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);fp=fingerprint(identity,rows)
    require(payload['result'].preprocessing_fingerprint==fp,'Persistence fingerprint mismatch')
    meta=directory/'preprocessing_metadata.json'
    if meta.exists():
        old=read_json(meta);require(old['identity']==identity and old['preprocessing_fingerprint']==fp,'Refusing incompatible representation overwrite')
    result=replace(payload['result'],generated_artifacts=[str(directory/n) for n in (*REQUIRED,'artifact_checksums.json')])
    payload={**payload,'result':result}
    atomic_write_json(meta,{'identity':identity,'preprocessing_fingerprint':fp})
    write_rows(directory/'preprocessing_manifest.csv',rows)
    for part in ('train','validation'):write_rows(directory/(part+'_manifest.csv'),[r for r in rows if r['partition']==part])
    write_rows(directory/'numerical_validation.csv',numerical)
    atomic_write_json(directory/'operation_config.json',{'pipeline':asdict(entry),'operations':[asdict(op.to_metadata()) for op in operations]})
    atomic_write_json(directory/'source_artifact_fingerprints.json',identity['source_fingerprints'])
    atomic_write_json(directory/'test_access_validation.json',test_report);atomic_write_json(directory/'fit_scope_validation.json',fit_report)
    atomic_write_json(directory/'comparison_payload.json',_jsonable({**payload,'result':asdict(result)}))
    atomic_write_text(directory/'preprocessing_fingerprint.sha256',fp+'\n')
    atomic_write_json(directory/'artifact_checksums.json',{'schema_version':'1.0.0','files':{n:compute_file_sha256(directory/n) for n in REQUIRED}})
    return payload
