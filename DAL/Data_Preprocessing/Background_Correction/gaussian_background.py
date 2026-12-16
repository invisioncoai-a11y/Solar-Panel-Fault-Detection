"""Finite, normalized Gaussian background estimates with explicit native windows."""
import cv2
import numpy as np
from .background_validator import BackgroundOperation


class GaussianBackgroundOperation(BackgroundOperation):
    operation_id='OP-16G';operation_name='gaussian_background_subtract'
    def __init__(self,params=None):
        values=self.parameters(params,{'kernel_size':9,'sigma':2.})
        if type(values['kernel_size']) is not int or (values['kernel_size'],values['sigma']) not in ((9,2.),(15,3.)):
            raise ValueError('Use the prespecified (9,2) or (15,3) Gaussian background configurations.')
        super().__init__(values)
        grid=np.arange(-(values['kernel_size']//2),values['kernel_size']//2+1,dtype=np.float64)
        kernel=np.exp(-grid*grid/(2*values['sigma']**2));self.kernel=kernel/kernel.sum()
    def estimate_background(self,array):
        self.validate_input(array)
        return cv2.sepFilter2D(array.astype(np.float64),cv2.CV_64F,self.kernel,self.kernel,borderType=cv2.BORDER_REFLECT)
