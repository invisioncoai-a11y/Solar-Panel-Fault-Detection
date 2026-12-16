"""OP-10: normalized separable 3x3 Gaussian, explicit float64 coefficients."""
import cv2
import numpy as np
from .noise_reduction_validator import NoiseOperation,fixed_three,finite_positive

def gaussian_kernel(sigma):
    k=np.exp(-np.arange(-1,2,dtype=np.float64)**2/(2*sigma*sigma))
    return k/k.sum()

class GaussianFilterOperation(NoiseOperation):
    operation_id='OP-10';operation_name='gaussian_blur'
    def __init__(self,params=None):
        p=self.parameters(params,('kernel_size','sigma'));fixed_three(p,'kernel_size')
        p['sigma']=finite_positive(p.get('sigma',.5),'sigma')
        if not .001<=p['sigma']<=1:raise ValueError('Native Gaussian sigma must be in [0.001,1].')
        super().__init__(p);self.kernel=gaussian_kernel(p['sigma'])
    def transform(self,array):
        self.validate_input(array)
        y=cv2.sepFilter2D(array.astype(np.float64),cv2.CV_64F,self.kernel,self.kernel,borderType=cv2.BORDER_REFLECT)
        return self.finish(array,y)

