"""Deterministic synthetic-only validation; never joins an actual dataset manifest."""
import cv2
import numpy as np
from Utilities.noise_reference import reference_transform,REFERENCE_ATOL
from Utilities.hashing import compute_bytes_sha256
from .edge_preservation_analyzer import edge_metrics
from .impulse_preservation_analyzer import peak_metrics

def clean_fixtures():
    def flat():return np.full((40,24),100,np.uint8)
    fixtures={'constant':flat(),'smooth_gradient':np.tile(np.rint(np.linspace(40,180,24)).astype(np.uint8),(40,1))}
    a=flat();a[:,:12]=80;a[:,12:]=180;fixtures['step_edge']=a
    a=flat();a[:,12]=180;fixtures['thin_bright_line']=a
    a=flat();a[:,12]=20;fixtures['thin_dark_line']=a
    a=flat();a[20,12]=220;fixtures['bright_impulse']=a
    a=flat();a[20,12]=0;fixtures['dark_impulse']=a
    a=flat();a[19:21,11:13]=180;fixtures['small_bright_region']=a
    a=flat();a[19:21,11:13]=20;fixtures['small_dark_region']=a
    a=flat();a[15:17,9:11]=180;a[19:21,12:14]=160;fixtures['multiple_bright_regions']=a
    a=np.full((40,24),135,np.uint8);a[::8,:]=100;a[:,::6]=100;a[18:20,10:12]=180;a[29:33,15:19]=115
    fixtures['pv_cell_grid']=a
    return fixtures

def fixture_inputs(settings):
    rows=[]
    for index,(name,clean) in enumerate(clean_fixtures().items()):
        for j,noise in enumerate(('none','gaussian','salt_pepper')):
            seed=settings['seed']+index*10+j;rng=np.random.default_rng(seed)
            if noise=='gaussian':
                # This clipping/rounding constructs isolated synthetic uint8 inputs only.
                noisy=np.rint(np.clip(clean.astype(np.float64)+rng.normal(0,settings['gaussian_sigma_dn'],clean.shape),0,255)).astype(np.uint8)
            elif noise=='salt_pepper':
                noisy=clean.copy();u=rng.random(clean.shape);p=settings['salt_pepper_probability']
                noisy[u<p/2]=0;noisy[(u>=p/2)&(u<p)]=255
            else:noisy=clean.copy()
            rows.append((name,noise,seed,clean,noisy))
    return rows

def ssim(reference,output):
    """7x7 uniform, reflected, population covariance; K1=.01, K2=.03, range=255."""
    a=np.asarray(reference,dtype=np.float64);b=np.asarray(output,dtype=np.float64)
    avg=lambda x:cv2.boxFilter(x,cv2.CV_64F,(7,7),borderType=cv2.BORDER_REFLECT)
    ma=avg(a);mb=avg(b);va=np.maximum(avg(a*a)-ma*ma,0);vb=np.maximum(avg(b*b)-mb*mb,0)
    cov=avg(a*b)-ma*mb;c1=(.01*255)**2;c2=(.03*255)**2
    return float(np.mean(((2*ma*mb+c1)*(2*cov+c2))/((ma*ma+mb*mb+c1)*(va+vb+c2))))

def restoration_metrics(clean,noisy,output):
    error=output.astype(np.float64)-clean;original=noisy.astype(np.float64)-clean
    mse=float(np.mean(error*error));rmse=float(np.sqrt(mse));noise_var=float(np.var(original))
    metrics={'mae_dn':float(np.abs(error).mean()),'mse_dn2':mse,'rmse_dn':rmse,
             'noisy_input_rmse_dn':float(np.sqrt(np.mean(original*original))),
             'psnr_db':20*np.log10(255/rmse) if rmse>0 else None,'psnr_is_infinite':rmse==0,
             'ssim':ssim(clean,output),'noise_variance_dn2':noise_var,'residual_variance_dn2':float(np.var(error)),
             'noise_variance_reduction_fraction':1-float(np.var(error))/noise_var if noise_var>0 else None,
             **edge_metrics(clean,output),**peak_metrics(clean,output)}
    return metrics

def run_synthetic(pipeline_id,operation,settings):
    restoration=[];visual={};exact=0;max_error=0.;repeats=0
    for name,noise,seed,clean,noisy in fixture_inputs(settings):
        original=noisy.tobytes();noisy.setflags(write=False)
        output=noisy.astype(np.float32) if operation is None else operation.transform(noisy)
        repeated=output if operation is None else operation.transform(noisy)
        assert original==noisy.tobytes() and output.tobytes()==repeated.tobytes()
        expected=output if operation is None else reference_transform(noisy,operation.operation_name,operation.params)
        err=float(np.max(np.abs(output.astype(np.float64)-expected)));max_error=max(max_error,err)
        if err>REFERENCE_ATOL:raise RuntimeError('Independent synthetic reference mismatch: '+pipeline_id+'/'+name+'/'+noise)
        exact+=int(output.tobytes()==expected.tobytes());repeats+=1
        row={'pipeline_id':pipeline_id,'fixture':name,'noise_type':noise,'seed':seed,'synthetic_only':True,
             'gaussian_sigma_dn':settings['gaussian_sigma_dn'] if noise=='gaussian' else None,
             'salt_pepper_probability':settings['salt_pepper_probability'] if noise=='salt_pepper' else None,
             'actual_changed_fraction':float(np.mean(noisy!=clean)),
             'input_sha256':compute_bytes_sha256(noisy.tobytes()),'output_sha256':compute_bytes_sha256(output.astype('<f4').tobytes()),
             **restoration_metrics(clean,noisy,output)}
        if name.startswith('thin_'):
            raw_contrast=float(clean[:,12].mean()-(clean[:,10].mean()+clean[:,14].mean())/2)
            contrast=float(output[:,12].mean()-(output[:,10].mean()+output[:,14].mean())/2)
            row['line_contrast_retention']=contrast/raw_contrast
        restoration.append(row)
        visual[name+'/'+noise]={'clean':clean.copy(),'input':noisy.copy(),'output':output.copy()}
    edges=[{k:r.get(k) for k in ('pipeline_id','fixture','noise_type','seed','edge_strength_retention','gradient_retention',
            'fine_detail_retention','line_contrast_retention')} for r in restoration]
    impulses=[{k:r.get(k) for k in ('pipeline_id','fixture','noise_type','seed','peak_contrast_retention','dark_contrast_retention',
              'bright_peak_change_dn','dark_peak_change_dn','small_bright_region_retention','line_contrast_retention')}
              for r in restoration if any(token in r['fixture'] for token in ('impulse','small_','thin_','multiple_'))]
    return {'restoration':restoration,'edges':edges,'impulses':impulses,'visual_samples':visual,
            'verification':{'status':'PASS','synthetic_outputs':len(restoration),'exact_reference_hashes':exact,
                            'maximum_reference_error_dn':max_error,'reference_atol_dn':REFERENCE_ATOL,'deterministic_checks':repeats,
                            'dataset_images_added':0,'augmentation':0,'configuration':settings}}
