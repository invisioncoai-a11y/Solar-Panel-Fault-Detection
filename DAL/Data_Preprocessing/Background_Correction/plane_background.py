"""Per-image first-order least-squares plane on well-scaled coordinates; no dataset fit."""
import numpy as np
from .background_validator import BackgroundOperation


class PlaneBackgroundOperation(BackgroundOperation):
    operation_id='OP-16P';operation_name='plane_background_subtract'
    # Conservative analytic bound: |a|,|b| <= 255*1.5 and |c| <=255.
    bounds=(-1020.,1020.)
    def __init__(self,params=None):
        values=self.parameters(params,{'order':1,'coordinates':'centered_unit','solver':'lstsq'})
        if type(values['order']) is not int or values['order']!=1 or values['coordinates']!='centered_unit' or values['solver']!='lstsq':
            raise ValueError('Use first-order least squares on centered unit coordinates.')
        super().__init__(values)
        xx,yy=np.meshgrid(np.linspace(-1.,1.,24),np.linspace(-1.,1.,40))
        self.design=np.column_stack((xx.ravel(),yy.ravel(),np.ones(960)))
        self.design.setflags(write=False)
    def estimate_background(self,array):
        self.validate_input(array)
        coefficients,_,rank,_=np.linalg.lstsq(self.design,array.astype(np.float64).ravel(),rcond=None)
        if rank!=3:raise RuntimeError('Degenerate plane design.')
        return (self.design@coefficients).reshape(40,24)
