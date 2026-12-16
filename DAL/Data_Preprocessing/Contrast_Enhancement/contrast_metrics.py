"""Descriptive training diagnostics; only aggregates are persisted, never feature matrices."""
import cv2
import numpy as np


def image_contrast_metrics(raw,output,bounded=True):
    """Common shape diagnostics use per-image min-max solely inside this analysis.

    This diagnostic remapping is not a preprocessing pipeline or a saved image.
    It removes brightness/amplitude, so actual output moments are reported separately.
    Entropy: 32 equal-width bins on this diagnostic [0,1] scale, log base two.
    """
    x=output.astype(np.float64);lo=float(x.min());hi=float(x.max());span=hi-lo
    z=(x-lo)/span if span else np.zeros_like(x)
    h=np.bincount(np.minimum((z.ravel()*32).astype(np.int64),31),minlength=32)
    p=h[h>0]/float(x.size)
    mu=cv2.boxFilter(z,cv2.CV_64F,(3,3),borderType=cv2.BORDER_REFLECT)
    second=cv2.boxFilter(z*z,cv2.CV_64F,(3,3),borderType=cv2.BORDER_REFLECT)
    dx=np.diff(z,axis=1)[:-1,:];dy=np.diff(z,axis=0)[:,:-1]
    return {'output_dynamic_range':span,'output_rms':float(x.std(ddof=0)),
            'output_mean':float(x.mean()),
            'michelson':(hi-lo)/(hi+lo) if bounded and hi+lo>0 else None,
            'shape_rms':float(z.std(ddof=0)),
            'shape_entropy_bits':float(-np.sum(p*np.log2(p))),
            'shape_local_std_3x3':float(np.sqrt(np.maximum(second-mu*mu,0)).mean()),
            'shape_gradient':float(np.hypot(dx,dy).mean()),
            'output_unique_levels':int(np.unique(output).size),
            'input_unique_levels':int(np.unique(raw).size),
            'unit_zero_fraction':float(np.mean(x==0)) if bounded else None,
            'unit_one_fraction':float(np.mean(x==1)) if bounded else None}


class MetricAccumulator:
    def __init__(self):
        self.count=0;self.sums={};self.counts={};self.mean_sum=0.;self.mean_sq=0.

    def add(self,row):
        self.count+=1
        for key,value in row.items():
            if value is not None:
                self.sums[key]=self.sums.get(key,0.)+value
                self.counts[key]=self.counts.get(key,0)+1
        self.mean_sum+=row['output_mean'];self.mean_sq+=row['output_mean']**2

    def summary(self):
        result={key:value/self.counts[key] for key,value in self.sums.items()}
        result.update(samples=self.count,between_image_mean_std=float(np.sqrt(max(0.,self.mean_sq/max(1,self.count)-(self.mean_sum/max(1,self.count))**2))))
        result['michelson_defined_samples']=self.counts.get('michelson',0)
        return result
