"""OP-09L: local population standardization using exact uint8 neighborhood sums.

BORDER_REFLECT repeats edge pixels (NumPy pad 'symmetric'). No denoising output
is produced. Sum and sum-of-squares are float64 exact integers at these sizes;
variance=(n*sum_sq-sum**2)/n**2 avoids cancellation in uniform neighborhoods.
Epsilon is a lower bound on local standard deviation in original DN units.
"""
import cv2
import numpy as np
from .contrast_validator import ContrastOperation, finite_positive


def local_moments(array,window):
    x=array.astype(np.float64); n=window*window
    s=cv2.boxFilter(x,cv2.CV_64F,(window,window),normalize=False,borderType=cv2.BORDER_REFLECT)
    ss=cv2.boxFilter(x*x,cv2.CV_64F,(window,window),normalize=False,borderType=cv2.BORDER_REFLECT)
    variance=np.maximum(n*ss-s*s,0.0)/(n*n)
    return s/n,variance


class LocalContrastNormalizationOperation(ContrastOperation):
    operation_id='OP-09L'
    operation_name='local_contrast_norm'
    output_representation={'shape':[40,24],'channels':1,'dtype':'float32','intensity_scale':'local_population_standardized'}

    def __init__(self,params=None):
        p=self.check_params(params,('window_size','boundary','epsilon'))
        p.setdefault('window_size',3);p.setdefault('boundary','reflect')
        if type(p['window_size']) is not int or p['window_size'] not in (3,5,7) or p['boundary']!='reflect':
            raise ValueError('Local contrast requires a 3, 5 or 7 square window and reflect boundaries.')
        p['epsilon']=finite_positive(p.get('epsilon',1e-3),'epsilon')
        if p['epsilon']>1: raise ValueError('Local epsilon must be <=1 original DN.')
        super().__init__(p)
        bound=float(np.sqrt(p['window_size']**2-1))
        self.bounds=(-bound,bound) # centre is a member of its own local population

    def transform(self,array):
        self.validate_input(array)
        mean,variance=local_moments(array,self.params['window_size'])
        result=((array.astype(np.float64)-mean)/np.maximum(np.sqrt(variance),self.params['epsilon'])).astype(np.float32)
        self.validate_output(result)
        return result
