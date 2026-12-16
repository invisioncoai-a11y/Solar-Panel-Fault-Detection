"""Descriptive edge/detail measurements; ratios are not classification scores."""
import cv2
import numpy as np

def gradient(array):
    x=np.asarray(array,dtype=np.float64)
    return np.hypot(np.diff(x,axis=1)[:-1,:],np.diff(x,axis=0)[:,:-1])

def ratio(numerator,denominator):
    return float(numerator/denominator) if denominator>1e-12 else None

def edge_metrics(raw,output):
    x=np.asarray(raw,dtype=np.float64);y=np.asarray(output,dtype=np.float64)
    gx=gradient(x);gy=gradient(y);locations=gx>0
    def detail(a):
        low=cv2.boxFilter(a,cv2.CV_64F,(3,3),borderType=cv2.BORDER_REFLECT)
        return float(np.sqrt(np.mean((a-low)**2)))
    dx=detail(x);dy=detail(y)
    adjacent=lambda a:float(np.mean(np.concatenate([np.abs(np.diff(a,axis=0)).ravel(),np.abs(np.diff(a,axis=1)).ravel()])))
    return {'gradient_mean_dn':float(gy.mean()),'raw_gradient_mean_dn':float(gx.mean()),
            'gradient_retention':ratio(gy.mean(),gx.mean()),
            'edge_strength_retention':ratio(gy[locations].sum(),gx[locations].sum()),
            'fine_detail_rms_dn':dy,'fine_detail_retention':ratio(dy,dx),
            'adjacent_difference_mean_dn':adjacent(y),'adjacent_difference_retention':ratio(adjacent(y),adjacent(x))}
