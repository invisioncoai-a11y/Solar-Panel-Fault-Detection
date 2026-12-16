"""OP-12W: stateless local Wiener estimator with per-image variance estimate."""
import numpy as np
from DAL.Data_Preprocessing.Contrast_Enhancement.local_contrast_normalization import local_moments
from .noise_reduction_validator import NoiseOperation,fixed_three

class WienerFilterOperation(NoiseOperation):
    operation_id='OP-12W';operation_name='wiener_filter'
    def __init__(self,params=None):
        p=self.parameters(params,('window_size','noise_variance'));fixed_three(p,'window_size')
        p.setdefault('noise_variance','per_image_mean_local_variance')
        if p['noise_variance']!='per_image_mean_local_variance':raise ValueError('Only per-image Wiener noise estimation is approved.')
        super().__init__(p)
    def transform(self,array):
        self.validate_input(array);mean,var=local_moments(array,3);noise=float(var.mean())
        coefficient=np.zeros_like(var);np.divide(noise,var,out=coefficient,where=var>0)
        coefficient=np.where(var>0,np.maximum(1-coefficient,0),0)
        return self.finish(array,mean+coefficient*(array.astype(np.float64)-mean))

