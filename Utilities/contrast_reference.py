"""Independent NumPy references for Phase 5.3 verification, never production dispatch.

CLAHE's conventions follow OpenCV 4.13.0's published algorithm: integer clipped
histograms, uniform/residual redistribution, float32 CDF LUTs and bilinear weights.
This reference uses vectorized NumPy indexing rather than OpenCV operations.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def equalize_reference(raw):
    hist=np.bincount(raw.ravel(),minlength=256); first=np.flatnonzero(hist)[0]
    if hist[first]==raw.size: return (raw.astype(np.float64)/255).astype(np.float32)
    cdf=np.cumsum(hist)-hist[first]
    scale=np.float32(255)/np.float32(raw.size-hist[first])
    lut=np.clip(np.rint(cdf.astype(np.float32)*scale),0,255).astype(np.uint8)
    return (lut[raw].astype(np.float64)/255).astype(np.float32)


def clahe_reference(raw,grid,clip):
    h,w=raw.shape; gx,gy=grid
    px,py=(0,0) if w%gx==h%gy==0 else (gx-w%gx,gy-h%gy)
    padded=np.pad(raw,((0,py),(0,px)),mode='reflect')
    th,tw=padded.shape[0]//gy,padded.shape[1]//gx
    area=tw*th; limit=max(1,int(clip*area/256)); scale=np.float32(255)/np.float32(area)
    lut=np.empty((gy,gx,256),dtype=np.uint8)
    for iy in range(gy):
        for ix in range(gx):
            hist=np.bincount(padded[iy*th:(iy+1)*th,ix*tw:(ix+1)*tw].ravel(),minlength=256)
            excess=int(np.maximum(hist-limit,0).sum()); hist=np.minimum(hist,limit)
            hist+=excess//256; residual=excess%256
            if residual:
                locations=np.arange(0,256,max(256//residual,1))[:residual]
                hist[locations]+=1
            lut[iy,ix]=np.clip(np.rint(np.cumsum(hist).astype(np.float32)*scale),0,255).astype(np.uint8)
    tx=np.arange(w,dtype=np.float32)*(np.float32(1)/np.float32(tw))-np.float32(.5)
    ty=np.arange(h,dtype=np.float32)*(np.float32(1)/np.float32(th))-np.float32(.5)
    x0=np.floor(tx).astype(int);y0=np.floor(ty).astype(int)
    ax=(tx-x0.astype(np.float32))[None,:];ay=(ty-y0.astype(np.float32))[:,None]
    x1=np.minimum(x0+1,gx-1);y1=np.minimum(y0+1,gy-1)
    x0=np.maximum(x0,0);y0=np.maximum(y0,0)
    a=lut[y0[:,None],x0[None,:],raw].astype(np.float32)
    b=lut[y0[:,None],x1[None,:],raw].astype(np.float32)
    c=lut[y1[:,None],x0[None,:],raw].astype(np.float32)
    d=lut[y1[:,None],x1[None,:],raw].astype(np.float32)
    values=(a*(np.float32(1)-ax)+b*ax)*(np.float32(1)-ay)+(c*(np.float32(1)-ax)+d*ax)*ay
    quantized=np.clip(np.rint(values),0,255).astype(np.uint8)
    return (quantized.astype(np.float64)/255).astype(np.float32)


def local_reference(raw,window,epsilon):
    radius=window//2; n=window*window
    tiles=sliding_window_view(np.pad(raw,((radius,radius),(radius,radius)),mode='symmetric'),(window,window)).astype(np.float64)
    s=tiles.sum(axis=(-2,-1));ss=(tiles*tiles).sum(axis=(-2,-1))
    mean=s/n;var=(ss*n-s*s)/(n*n)
    return ((raw.astype(np.float64)-mean)/np.maximum(np.sqrt(var),epsilon)).astype(np.float32)


def reference_transform(raw,name,params):
    if name=='hist_eq': return equalize_reference(raw)
    if name=='clahe': return clahe_reference(raw,params['tile_grid'],params['clip_limit'])
    if name=='gamma': return np.power(raw.astype(np.float64)/255,params['gamma']).astype(np.float32)
    if name=='local_contrast_norm': return local_reference(raw,params['window_size'],params['epsilon'])
    raise ValueError('Unknown contrast reference operation: '+name)
