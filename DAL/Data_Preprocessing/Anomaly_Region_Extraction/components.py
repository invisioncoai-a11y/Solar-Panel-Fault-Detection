"""Canonical connected components and lossless native mask references."""
import numpy as np
from scipy import ndimage

def validate_mask(mask):
    if not isinstance(mask,np.ndarray) or mask.shape!=(40,24) or mask.dtype!=np.bool_:raise ValueError('Expected native boolean candidate mask.')

def connected_components(mask,connectivity=8):
    validate_mask(mask)
    if type(connectivity) is not int or connectivity not in (4,8):raise ValueError('Connectivity must be 4 or 8.')
    structure=np.ones((3,3),bool) if connectivity==8 else np.array([[0,1,0],[1,1,1],[0,1,0]],bool)
    labels,count=ndimage.label(mask,structure=structure)
    # Define IDs by first raster-order member, independently of backend label numbering.
    values,first=np.unique(labels.ravel(),return_index=True);foreground=values!=0
    ordered=values[foreground][np.argsort(first[foreground])];mapping=np.zeros(count+1,np.uint16)
    mapping[ordered]=np.arange(1,count+1,dtype=np.uint16)
    return mapping[labels],int(count)

def component_records(mask,connectivity=8):
    labels,count=connected_components(mask,connectivity);records=[]
    for component_id in range(1,count+1):
        yy,xx=np.nonzero(labels==component_id)
        records.append({'component_id':component_id,'pixel_count':len(yy),
                        'bbox_y0_x0_y1_x1':[int(yy.min()),int(xx.min()),int(yy.max()+1),int(xx.max()+1)],
                        'mask':labels==component_id})
    return records

def pack_mask(mask):
    validate_mask(mask);return np.packbits(mask.ravel(),bitorder='little').tobytes().hex()

def unpack_mask(reference):
    if not isinstance(reference,str) or len(reference)!=240:raise ValueError('Mask reference must contain exactly 120 packed bytes.')
    return np.unpackbits(np.frombuffer(bytes.fromhex(reference),np.uint8),bitorder='little').reshape(40,24).astype(bool)
