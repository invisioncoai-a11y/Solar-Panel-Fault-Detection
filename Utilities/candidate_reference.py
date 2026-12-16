"""Independent candidate thresholds and flood-fill connectivity, without production imports."""
from collections import deque
import numpy as np
import cv2
from Utilities.background_reference import reference_background

def percentile_sorted(x,q):
    values=np.sort(x.ravel().astype(np.float64));position=(len(values)-1)*q/100
    low=int(np.floor(position));high=int(np.ceil(position))
    return values[low]+(position-low)*(values[high]-values[low])

def otsu_reference(x):
    values,counts=np.unique(x,return_counts=True);counts=[int(c) for c in counts];values=[int(v) for v in values]
    if len(values)==1:return values[0]
    total=sum(v*c for v,c in zip(values,counts));n=x.size;best_num=-1;best_den=1;answer=values[0];left_count=left_sum=0
    # Minimize within-class SSE by maximizing the two class-mean squared sums.
    for v,c in zip(values[:-1],counts[:-1]):
        left_count+=c;left_sum+=v*c;right_count=n-left_count;right_sum=total-left_sum
        num=left_sum**2*right_count+right_sum**2*left_count;den=left_count*right_count
        if num*best_den>best_num*den:best_num,best_den,answer=num,den,v
    return answer

def candidate_reference(x,pid):
    if pid.startswith('R1'):return x>percentile_sorted(x,95)
    if pid.startswith('R2'):return x<percentile_sorted(x,5)
    if pid.startswith(('R3','R4')):
        background,_=reference_background(x,'median_background_subtract',{'window_size':9})
        deviation=x.astype(float)-background;threshold=np.maximum(3.,.1*np.abs(background))
        return (deviation if pid.startswith('R3') else -deviation)>threshold
    if pid.startswith('R5'):return x>otsu_reference(x)
    name='square_white_tophat' if pid.startswith('R6B') else 'square_black_tophat'
    _,residual=reference_background(x,name,{'size':7})
    return residual>3

def flood_fill_reference(mask,connectivity):
    labels=np.zeros(mask.shape,np.uint16);count=0
    offsets=[(-1,0),(0,-1),(0,1),(1,0)]
    if connectivity==8:offsets += [(-1,-1),(-1,1),(1,-1),(1,1)]
    elif connectivity!=4:raise ValueError('Connectivity must be 4 or 8.')
    h,w=mask.shape
    for row,col in zip(*np.nonzero(mask)):
        if labels[row,col]:continue
        count+=1;labels[row,col]=count;queue=deque([(int(row),int(col))])
        while queue:
            y,x=queue.popleft()
            for dy,dx in offsets:
                yy,xx=y+dy,x+dx
                if 0<=yy<h and 0<=xx<w and mask[yy,xx] and labels[yy,xx]==0:
                    labels[yy,xx]=count;queue.append((yy,xx))
    return labels,count

def component_reference(mask,connectivity):
    """Independent OpenCV SAUF implementation; flood fill checks this oracle on fixtures."""
    count,labels=cv2.connectedComponentsWithAlgorithm(np.asarray(mask,np.uint8),connectivity,cv2.CV_32S,cv2.CCL_WU)
    # SAUF enforces row-major label ordering; assert/canonicalize explicitly for the contract.
    values,first=np.unique(labels,return_index=True);values=values[np.argsort(first)];values=values[values!=0]
    mapping=np.zeros(count,np.uint16);mapping[values]=np.arange(1,count,dtype=np.uint16)
    return mapping[labels],count-1
