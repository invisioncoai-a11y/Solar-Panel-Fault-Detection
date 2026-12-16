"""Native-DN denoising contracts layered on the existing validators."""
import numpy as np
from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_validator import ContrastOperation,finite_positive


class NoiseOperation(ContrastOperation):
    authorized_phase='5.4'
    bounds=(0.0,255.0)
    output_representation={'shape':[40,24],'channels':1,'dtype':'float32','intensity_scale':'0_to_255'}

    @classmethod
    def parameters(cls,params,allowed):
        p=cls.check_params(params,tuple(allowed)+('boundary','precision'))
        p.setdefault('boundary','reflect');p.setdefault('precision','float64')
        if p['boundary']!='reflect' or p['precision']!='float64':
            raise ValueError('Denoising requires edge-inclusive reflection and float64 intermediate precision.')
        return p

    def finish(self,raw,value):
        result=np.asarray(value,dtype=np.float32)
        self.validate_output(result)
        if result.min()<float(raw.min())-3.1e-5 or result.max()>float(raw.max())+3.1e-5:
            raise ValueError('A convex denoising operation exceeded its input intensity range.')
        return result


def fixed_three(params,key):
    params.setdefault(key,3)
    if type(params[key]) is not int or params[key]!=3:
        raise ValueError(f'{key} must be the approved native 3-pixel neighborhood.')

