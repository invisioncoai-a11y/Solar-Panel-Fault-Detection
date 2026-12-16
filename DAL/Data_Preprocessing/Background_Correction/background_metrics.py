"""Training-only descriptive background/residual measures, never classification features."""
import numpy as np
from DAL.Data_Preprocessing.Noise_Reduction.edge_preservation_analyzer import edge_metrics,ratio
from DAL.Data_Preprocessing.Noise_Reduction.impulse_preservation_analyzer import peak_metrics
from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_metrics import MetricAccumulator

def image_metrics(raw,output,sign):
    x=np.asarray(raw,dtype=np.float64);y=np.asarray(output,dtype=np.float64);signed=sign*y
    background=x-signed
    horizontal=x.mean(axis=1);vertical=x.mean(axis=0)
    profile_energy=lambda a:float(np.sqrt(np.mean(np.concatenate((a.mean(axis=0)-a.mean(),a.mean(axis=1)-a.mean()))**2)))
    return {'output_mean':float(y.mean()),'residual_mean_dn':float(y.mean()),'residual_variance_dn2':float(y.var()),'residual_std_dn':float(y.std()),
        'residual_min_dn':float(y.min()),'residual_max_dn':float(y.max()),
        'negative_fraction':float(np.mean(y<0)),'positive_fraction':float(np.mean(y>0)),
        'background_mean_dn':float(background.mean()),'background_std_dn':float(background.std()),
        'global_variability_retention':ratio(y.std(),x.std()),
        'large_area_profile_retention':ratio(profile_energy(signed),profile_energy(x)),
        'row_profile_rmse_change_dn':float(np.sqrt(np.mean((signed.mean(axis=1)-horizontal)**2))),
        'column_profile_rmse_change_dn':float(np.sqrt(np.mean((signed.mean(axis=0)-vertical)**2))),
        **edge_metrics(x,signed),**peak_metrics(x,signed)}

def analyze_training(pid,raw,outputs,refs,operation):
    aggregate=MetricAccumulator();classes={};counts={}
    for x,y,ref in zip(raw,outputs,refs):
        row=image_metrics(x,y,operation.reconstruction_sign);aggregate.add(row)
        classes.setdefault(ref.original_class_name,MetricAccumulator()).add(row)
        for key,value in row.items():counts[key]=counts.get(key,0)+int(value is not None)
    return {'diagnostics':{'pipeline_id':pid,**aggregate.summary(),'defined_counts':counts,
        'background_derivation':'input - reconstruction_sign * float32 residual; within output quantization',
        'real_metrics':'descriptive only; no paired clean reference'},
        'per_class':[{'pipeline_id':pid,'class_name':name,**acc.summary()} for name,acc in sorted(classes.items())]}
