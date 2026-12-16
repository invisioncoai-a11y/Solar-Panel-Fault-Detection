"""OP-13: float64 pixelwise NLM; uniform 3x3 patches, 7x7 search, h in DN.

Weights exp(-mean_patch_SSD/h^2), self weight one, no bias subtraction.
The symmetric extension covers BOTH candidate centres and patch supports.
Box sums accelerate exact squared integer differences; outputs are not quantized.
"""
import cv2
import numpy as np
from .noise_reduction_validator import NoiseOperation,fixed_three,finite_positive

class NonLocalMeansOperation(NoiseOperation):
    operation_id='OP-13';operation_name='nlm_denoise'
    def __init__(self,params=None):
        p=self.parameters(params,('patch_size','search_size','h'));fixed_three(p,'patch_size')
        p.setdefault('search_size',7)
        if type(p['search_size']) is not int or p['search_size']!=7:raise ValueError('NLM search must be 7x7.')
        p['h']=finite_positive(p.get('h',3.),'h')
        if not .001<=p['h']<=255:raise ValueError('NLM h must be in [0.001,255] DN.')
        super().__init__(p)
    def transform(self,array):
        self.validate_input(array);x=array.astype(np.float64);pad=np.pad(x,4,mode='symmetric')
        centre=pad[3:45,3:29];numerator=np.zeros_like(x);denominator=np.zeros_like(x)
        for dy in range(-3,4):
            for dx in range(-3,4):
                shifted=pad[3+dy:45+dy,3+dx:29+dx]
                squared=(centre-shifted)**2
                distance=cv2.boxFilter(squared,cv2.CV_64F,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT)[1:-1,1:-1]/9
                weight=np.exp(-distance/self.params['h']**2)
                numerator+=weight*pad[4+dy:44+dy,4+dx:28+dx];denominator+=weight
        return self.finish(array,numerator/denominator)

