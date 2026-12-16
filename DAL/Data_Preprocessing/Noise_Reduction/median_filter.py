"""OP-11: exact 3x3 median; SciPy reflect repeats edge pixels."""
from scipy.ndimage import median_filter
from .noise_reduction_validator import NoiseOperation,fixed_three

class MedianFilterOperation(NoiseOperation):
    operation_id='OP-11';operation_name='median_filter'
    def __init__(self,params=None):
        p=self.parameters(params,('kernel_size',));fixed_three(p,'kernel_size');super().__init__(p)
    def transform(self,array):
        self.validate_input(array)
        return self.finish(array,median_filter(array,size=3,mode='reflect'))

