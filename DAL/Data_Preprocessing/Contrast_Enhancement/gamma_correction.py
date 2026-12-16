"""OP-09: y=(x/255)**gamma in float64, cast once to float32 (no integer LUT)."""
import numpy as np
from .contrast_validator import ContrastOperation, finite_positive


class GammaCorrectionOperation(ContrastOperation):
    operation_id='OP-09'
    operation_name='gamma'

    def __init__(self,params=None):
        p=self.check_params(params,('gamma',))
        p['gamma']=finite_positive(p.get('gamma',0.7),'gamma')
        super().__init__(p)

    def transform(self,array):
        self.validate_input(array)
        result=np.power(array.astype(np.float64)/255.0,self.params['gamma']).astype(np.float32)
        self.validate_output(result)
        return result
