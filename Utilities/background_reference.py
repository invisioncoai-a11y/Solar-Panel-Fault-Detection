"""Independent NumPy neighborhoods and analytic plane projection; no production filters."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

REFERENCE_ATOL=3.1e-5

def neighborhoods(array,size):
    return sliding_window_view(np.pad(array,size//2,mode='symmetric'),(size,size))

def reference_background(raw,name,params):
    x=np.asarray(raw,dtype=np.float64)
    if name=='gaussian_background_subtract':
        size=params['kernel_size'];k=np.arange(size)-size//2
        kernel=np.exp(-(k[:,None]**2+k[None,:]**2)/(2*params['sigma']**2));kernel/=kernel.sum()
        background=(neighborhoods(x,size)*kernel).sum(axis=(-2,-1))
    elif name=='median_background_subtract':
        background=np.sort(neighborhoods(x,9).reshape(40,24,81),axis=-1)[...,40]
    elif name in ('square_white_tophat','square_black_tophat'):
        if name=='square_white_tophat':
            eroded=neighborhoods(x,7).min(axis=(-2,-1));background=neighborhoods(eroded,7).max(axis=(-2,-1))
        else:
            dilated=neighborhoods(x,7).max(axis=(-2,-1));background=neighborhoods(dilated,7).min(axis=(-2,-1))
    elif name=='plane_background_subtract':
        columns=np.arange(24,dtype=np.float64)-11.5;rows=np.arange(40,dtype=np.float64)-19.5
        a=(x*columns[None,:]).sum()/(40*np.sum(columns**2))
        b=(x*rows[:,None]).sum()/(24*np.sum(rows**2))
        background=a*columns[None,:]+b*rows[:,None]+x.mean()
    else:raise ValueError('Unknown background reference: '+name)
    sign=-1 if name=='square_black_tophat' else 1
    return background,(sign*(x-background)).astype(np.float32)
