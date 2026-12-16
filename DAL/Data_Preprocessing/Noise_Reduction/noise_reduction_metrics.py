"""Training-only native-DN descriptive summaries; no model-ready feature matrix."""
import cv2
import numpy as np
from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_metrics import MetricAccumulator
from DAL.Data_Preprocessing.Normalization.normalization_statistics import compute_domain_information_preservation
from .edge_preservation_analyzer import edge_metrics,ratio
from .impulse_preservation_analyzer import peak_metrics

def image_metrics(raw,output):
    x=raw.astype(np.float64);y=output.astype(np.float64)
    hist=np.histogram(y,bins=32,range=(0,256))[0];p=hist[hist>0]/y.size
    mean=cv2.boxFilter(y,cv2.CV_64F,(3,3),borderType=cv2.BORDER_REFLECT)
    second=cv2.boxFilter(y*y,cv2.CV_64F,(3,3),borderType=cv2.BORDER_REFLECT)
    return {'output_mean':float(y.mean()),'output_rms':float(y.std()),'std_retention':ratio(y.std(),x.std()),
            'dynamic_range_dn':float(np.ptp(y)),'entropy_32bins_bits':float(-np.sum(p*np.log2(p))),
            'zero_saturation_fraction':float(np.mean(y==0)),'full_saturation_fraction':float(np.mean(y==255)),
            'local_std_3x3_dn':float(np.sqrt(np.maximum(second-mean*mean,0)).mean()),
            'change_rmse_dn':float(np.sqrt(np.mean((y-x)**2))),**edge_metrics(x,y),**peak_metrics(x,y)}

def summary(acc):
    out=acc.summary();out.pop('michelson_defined_samples',None)
    out.update(edge_defined_images=acc.counts.get('edge_strength_retention',0),peak_defined_images=acc.counts.get('peak_contrast_retention',0))
    return out

def analyze_training(pid,raw,outputs,refs,config):
    aggregate=MetricAccumulator();classes={}
    for x,y,ref in zip(raw,outputs,refs):
        metrics=image_metrics(x,y);aggregate.add(metrics)
        classes.setdefault(ref.original_class_name,MetricAccumulator()).add(metrics)
    stride=max(1,int(np.ceil(len(raw)/config.diagnostics['spatial_max_samples'])))
    ids=np.arange(0,len(raw),stride)
    information=compute_domain_information_preservation(pid,raw[ids],outputs[ids])
    information['train_samples_evaluated']=len(raw);information['sampling']='canonical training order stride; no validation/test'
    return {'diagnostics':{'pipeline_id':pid,**summary(aggregate),'intensity_scale':'native DN 0-255; entropy:32 fixed bins [0,256]'},
            'information':information,'per_class':[{'pipeline_id':pid,'class_name':name,**summary(acc)} for name,acc in sorted(classes.items())]}
