"""OP-12: exact floating bilateral weights on radius-one disk (five samples).

Weight = exp(-distance_squared/(2*sigma_space^2)) *
         exp(-(neighbor-centre)^2/(2*sigma_color^2)); input units are raw DN.
Unlike OpenCV's fast LUT backend, this computes the exponential directly.
"""
import numpy as np
from .noise_reduction_validator import NoiseOperation,fixed_three,finite_positive

class BilateralFilterOperation(NoiseOperation):
    operation_id='OP-12';operation_name='bilateral'
    def __init__(self,params=None):
        p=self.parameters(params,('diameter','sigma_color','sigma_space'));fixed_three(p,'diameter')
        for key,default in [('sigma_color',10.),('sigma_space',1.)]:p[key]=finite_positive(p.get(key,default),key)
        if not .001<=p['sigma_color']<=255 or not .001<=p['sigma_space']<=3:raise ValueError('Bilateral sigmas are outside native-resolution bounds.')
        super().__init__(p)
    def transform(self,array):
        self.validate_input(array);x=array.astype(np.float64);padded=np.pad(x,1,mode='symmetric')
        numerator=np.zeros_like(x);denominator=np.zeros_like(x)
        for dy,dx in [(-1,0),(0,-1),(0,0),(0,1),(1,0)]:
            neighbor=padded[1+dy:41+dy,1+dx:25+dx]
            spatial=np.exp(-(dy*dy+dx*dx)/(2*self.params['sigma_space']**2))
            w=spatial*np.exp(-(neighbor-x)**2/(2*self.params['sigma_color']**2))
            numerator+=w*neighbor;denominator+=w
        return self.finish(array,numerator/denominator)

