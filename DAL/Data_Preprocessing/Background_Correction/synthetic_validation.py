"""Isolated native synthetic backgrounds and polarity controls with known constructed signals."""
import numpy as np
from Utilities.background_reference import reference_background,REFERENCE_ATOL
from Utilities.hashing import compute_bytes_sha256
from DAL.Data_Preprocessing.Noise_Reduction.edge_preservation_analyzer import gradient,ratio

def fixtures():
    yy,xx=np.indices((40,24),dtype=np.float64);flat=np.full((40,24),120.)
    plane=70+2*xx+yy;wave=120+20*np.cos(2*np.pi*xx/48)+15*np.sin(2*np.pi*yy/80)
    data={}
    def add(name,background,signal):
        raw=np.rint(background+signal)
        assert raw.min()>=0 and raw.max()<=255
        raw=raw.astype(np.uint8);raw.setflags(write=False)
        data[name]={'input':raw,'background':background.copy(),'signal':raw.astype(np.float64)-background,
                    'pattern':signal!=0}
    for name,b in [('constant',flat),('smooth_gradient',plane),('low_frequency',wave)]:add(name,b,np.zeros_like(flat))
    for name,value,sl in [
        ('small_bright',60,(slice(19,21),slice(11,13))),('small_dark',-60,(slice(19,21),slice(11,13))),
        ('thin_bright_line',60,(slice(None),12)),('thin_dark_line',-60,(20,slice(None))),
        ('large_bright',60,(slice(8,32),slice(4,20))),('large_dark',-60,(slice(8,32),slice(4,20))),
        ('bright_impulse',60,(20,12)),('dark_impulse',-60,(20,12))]:
        signal=np.zeros_like(flat);signal[sl]=value;add(name,flat,signal)
    signal=np.zeros_like(flat);signal[5:7,5:7]=60;signal[25:27,17:19]=50;signal[15:17,8:10]=-55
    add('multiple_separated',plane,signal)
    signal=np.zeros_like(flat);signal[:2,:2]=60;signal[-2:,-2:]=-60;add('border_patterns',flat,signal)
    return data

def run_synthetic(pid,operation):
    records=[];visual={};exact=0;maximum=0.;reconstruction=0.
    for name,item in fixtures().items():
        raw=item['input'];original=raw.tobytes();background=operation.estimate_background(raw)
        output=operation.transform(raw);repeated=operation.transform(raw)
        reference_bg,reference=reference_background(raw,operation.operation_name,operation.params)
        error=float(np.max(np.abs(output.astype(np.float64)-reference.astype(np.float64))))
        assert error<=REFERENCE_ATOL and raw.tobytes()==original and output.tobytes()==repeated.tobytes()
        exact+=int(output.tobytes()==reference.tobytes());maximum=max(maximum,error)
        recon=float(np.max(np.abs(background+operation.reconstruction_sign*output.astype(np.float64)-raw)))
        assert recon<=REFERENCE_ATOL;reconstruction=max(reconstruction,recon)
        truth=item['signal'];target=truth
        if operation.operation_name=='square_white_tophat':target=np.maximum(truth,0)
        if operation.operation_name=='square_black_tophat':target=np.maximum(-truth,0)
        signed=operation.reconstruction_sign*output.astype(np.float64)
        positive=truth>1e-9;negative=truth<-1e-9;gx=gradient(target);gy=gradient(output)
        records.append({'pipeline_id':pid,'fixture':name,'source':'isolated_synthetic','shape':'40x24',
            'input_sha256':compute_bytes_sha256(original),'output_sha256':compute_bytes_sha256(output.astype('<f4').tobytes()),
            'background_rmse_dn':float(np.sqrt(np.mean((background-item['background'])**2))),
            'background_reference_max_error_dn':float(np.max(np.abs(background-reference_bg))),
            'residual_rmse_dn':float(np.sqrt(np.mean((output-target)**2))),'reconstruction_max_error_dn':recon,
            'bright_signal_retention':ratio(np.sum(signed[positive]),np.sum(truth[positive])),
            'dark_signal_retention':ratio(-np.sum(signed[negative]),-np.sum(truth[negative])),
            'edge_retention':ratio(gy[gx>0].sum(),gx[gx>0].sum()),'min_dn':float(output.min()),'max_dn':float(output.max()),
            'independent_max_error_dn':error,'independent_exact_hash':output.tobytes()==reference.tobytes(),
            'deterministic':True,'input_unchanged':True})
        visual[name]={'input':raw.copy(),'known_background':item['background'],'background':background.astype(np.float32),
                      'output':output,'target':target.astype(np.float32)}
    return {'records':records,'visual':visual,'verification':{'status':'PASS','synthetic_outputs':len(records),
        'exact_reference_hashes':exact,'maximum_reference_error_dn':maximum,'reference_atol_dn':REFERENCE_ATOL,
        'maximum_reconstruction_error_dn':reconstruction,'deterministic_checks':len(records),'dataset_images_added':0}}
