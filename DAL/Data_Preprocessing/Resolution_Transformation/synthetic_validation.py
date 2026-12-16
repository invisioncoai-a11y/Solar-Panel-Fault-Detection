"""Geometry controls, isolated from dataset manifests and population statistics."""
import numpy as np
from Utilities.resolution_reference import resolution_reference,ABSOLUTE_TOLERANCE_DN
from DAL.Data_Preprocessing.Pipeline_Management.representation_artifact_repository import array_hash
from .resolution_operations import validity_mask

def fixtures():
    cases={f'constant_{v}':np.full((40,24),v,np.uint8) for v in (0,120,255)}
    yy,xx=np.indices((40,24));cases['xy_gradient']=(yy*4+xx*3).astype(np.uint8);cases['checkerboard']=(((yy+xx)%2)*255).astype(np.uint8)
    patterns={'single':[(20,12)],'square2':[(20,12),(20,13),(21,12),(21,13)],
        'vertical_line':[(y,12) for y in range(40)],'horizontal_line':[(20,x) for x in range(24)],
        'border':[(0,0),(0,1),(39,23)]}
    for polarity,value in [('bright',255),('dark',0)]:
        for name,points in patterns.items():
            array=np.full((40,24),120,np.uint8)
            for y,x in points:array[y,x]=value
            cases[polarity+'_'+name]=array
    for array in cases.values():array.setflags(write=False)
    return cases

def check_output(x,output,reference,op):
    error=float(np.max(np.abs(output.astype(np.float64)-reference.astype(np.float64))))
    if error>ABSOLUTE_TOLERANCE_DN:raise RuntimeError('Independent interpolation error exceeds prespecified DN tolerance.')
    if not np.array_equal(output,op.transform(x)):raise RuntimeError('Interpolation is not deterministic.')
    op.validate_output(output)
    return {'exact_reference_hash':array_hash(output)==array_hash(reference),'maximum_absolute_error_dn':error,
        'reference_sha256':array_hash(reference),'exact_repeatability':True,'valid':True}

def run_synthetic(pid,op):
    records=[];visual={};valid=validity_mask(op.output_representation)
    for name,x in fixtures().items():
        before=x.tobytes();output=op.transform(x);reference=resolution_reference(x,pid)
        check=check_output(x,output,reference,op)
        if x.tobytes()!=before:raise RuntimeError('Synthetic input changed.')
        if name.startswith('constant_') and not np.allclose(output[valid],int(name.split('_')[1]),rtol=0,atol=ABSOLUTE_TOLERANCE_DN):raise RuntimeError('Constant content changed.')
        records.append({'pipeline_id':pid,'fixture':name,**check,'minimum':float(output.min()),'maximum':float(output.max()),
            'valid_content_pixels':int(valid.sum()),'padding_pixels':int((~valid).sum()),'input_immutable':True})
        visual[name]={'input':x.copy(),'output':output}
    return {'records':records,'visual':visual,'verification':{'status':'PASS','synthetic_outputs':len(records),
        'exact_reference_hashes':sum(r['exact_reference_hash'] for r in records),
        'tolerance_only_outputs':sum(not r['exact_reference_hash'] for r in records),
        'maximum_absolute_error_dn':max(r['maximum_absolute_error_dn'] for r in records),'dataset_images_added':0}}
