"""Exact reflected 9x9 median background; signed subtraction uses floating arithmetic."""
import numpy as np
from scipy.ndimage import median_filter
from .background_validator import BackgroundOperation


class MedianBackgroundOperation(BackgroundOperation):
    operation_id='OP-16M';operation_name='median_background_subtract'
    def __init__(self,params=None):
        values=self.parameters(params,{'window_size':9})
        if type(values['window_size']) is not int or values['window_size']!=9:raise ValueError('Median background requires 9x9.')
        super().__init__(values)
    def estimate_background(self,array):
        self.validate_input(array)
        return median_filter(array,size=9,mode='reflect').astype(np.float64)
