"""Independent NumPy references: no production transforms or OpenCV/SciPy filters."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

REFERENCE_ATOL=3.1e-5

def reference_transform(raw,name,params):
    x=np.asarray(raw,dtype=np.float64)
    patches=sliding_window_view(np.pad(x,1,mode='symmetric'),(3,3))
    if name=='mean_filter':y=patches.sum(axis=(-2,-1))/9
    elif name=='gaussian_blur':
        sigma=params['sigma'];coordinates=np.array([-1.,0.,1.])
        kernel=np.exp(-(coordinates[:,None]**2+coordinates[None,:]**2)/(2*sigma*sigma));kernel/=kernel.sum()
        y=np.sum(patches*kernel,axis=(-2,-1))
    elif name=='median_filter':y=np.sort(patches.reshape(40,24,9),axis=-1)[...,4]
    elif name=='bilateral':
        neighborhood=patches.reshape(40,24,9)[...,[1,3,4,5,7]]
        distance2=np.array([1.,1.,0.,1.,1.])
        exponent=distance2/(2*params['sigma_space']**2)+(neighborhood-x[...,None])**2/(2*params['sigma_color']**2)
        weights=np.exp(-exponent);y=(weights*neighborhood).sum(axis=-1)/weights.sum(axis=-1)
    elif name=='wiener_filter':
        mean=patches.mean(axis=(-2,-1));variance=((patches-mean[...,None,None])**2).mean(axis=(-2,-1))
        noise=variance.mean();gain=np.zeros_like(x)
        positive=variance>0;gain[positive]=np.maximum(variance[positive]-noise,0)/variance[positive]
        y=mean+gain*(x-mean)
    elif name=='nlm_denoise':
        all_patches=sliding_window_view(np.pad(x,4,mode='symmetric'),(3,3))
        centres=all_patches[3:43,3:27]
        numerator=np.zeros_like(x);denominator=np.zeros_like(x)
        # Reverse accumulation deliberately; the reference uses direct 9-pixel patch SSD.
        for dy in range(3,-4,-1):
            for dx in range(3,-4,-1):
                candidate=all_patches[3+dy:43+dy,3+dx:27+dx]
                distance=((centres-candidate)**2).sum(axis=(-2,-1))
                weight=np.exp(-distance/(9*params['h']**2))
                numerator+=weight*candidate[...,1,1];denominator+=weight
        y=numerator/denominator
    else:raise ValueError('Unknown independent noise reference: '+name)
    return y.astype(np.float32)
