"""OP-10M: reflected 3x3 arithmetic mean, without integer rounding."""
import cv2
import numpy as np
from .noise_reduction_validator import NoiseOperation,fixed_three

class MeanFilterOperation(NoiseOperation):
    operation_id='OP-10M';operation_name='mean_filter'
    def __init__(self,params=None):
        p=self.parameters(params,('kernel_size',));fixed_three(p,'kernel_size');super().__init__(p)
    def transform(self,array):
        self.validate_input(array)
        y=cv2.boxFilter(array.astype(np.float64),cv2.CV_64F,(3,3),normalize=False,borderType=cv2.BORDER_REFLECT)/9
        return self.finish(array,y)

