"""Independent separable float64 interpolation; does not call OpenCV or production code."""
from functools import lru_cache
import numpy as np

# Prespecified float32 accumulation allowance, absolute DN; relative tolerance is zero.
ABSOLUTE_TOLERANCE_DN=5e-4

def cubic_kernel(distance):
    t=np.abs(distance);a=-.75
    return np.where(t<=1,(a+2)*t**3-(a+3)*t**2+1,
        np.where(t<2,a*t**3-5*a*t**2+8*a*t-4*a,0.))

@lru_cache(maxsize=12)
def weights(source,target,method):
    coordinate=(np.arange(target,dtype=np.float64)+.5)*source/target-.5
    left=np.floor(coordinate).astype(int)
    offsets=np.array([0,1]) if method=='bilinear' else np.array([-1,0,1,2])
    index=left[:,None]+offsets[None,:];distance=coordinate[:,None]-index
    weight=np.maximum(1-np.abs(distance),0.) if method=='bilinear' else cubic_kernel(distance)
    index=np.clip(index,0,source-1);index.setflags(write=False);weight.setflags(write=False)
    return index,weight

def interpolate_reference(array,shape,method,padded=False):
    x=np.asarray(array,dtype=np.float64);h,w=(224,134) if padded else tuple(shape)
    if method=='nearest':
        result=x[(np.arange(h)*40//h)[:,None],(np.arange(w)*24//w)[None,:]]
    else:
        ix,wx=weights(24,w,method);iy,wy=weights(40,h,method)
        horizontal=np.sum(x[:,ix]*wx[None,:,:],axis=2)
        result=np.sum(horizontal[iy,:]*wy[:,:,None],axis=1)
    if padded:
        canvas=np.zeros((224,224),np.float64);canvas[:,45:179]=result;result=canvas
    return result.astype(np.float32)

def resolution_reference(array,pid):
    choices={'S1_nearest_80x48_v1':((80,48),'nearest',False),'S2_bilinear_80x48_v1':((80,48),'bilinear',False),
        'S3_bicubic_80x48_v1':((80,48),'bicubic',False),'S4_bilinear_224square_v1':((224,224),'bilinear',False),
        'S5_bilinear_224pad_v1':((224,224),'bilinear',True)}
    return interpolate_reference(array,*choices[pid])
