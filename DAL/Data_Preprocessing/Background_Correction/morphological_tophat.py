"""Flat full 7x7 square opening/closing; reflection is applied at both primitive steps."""
import cv2
import numpy as np
from .background_validator import BackgroundOperation


class WhiteTopHatOperation(BackgroundOperation):
    operation_id='OP-17W';operation_name='square_white_tophat'
    output_representation={'shape':[40,24],'channels':1,'dtype':'float32','intensity_scale':'relative_bright_DN'}
    bounds=(0.,255.);morphology=cv2.MORPH_OPEN
    def __init__(self,params=None):
        values=self.parameters(params,{'size':7,'footprint':'full_square'})
        if type(values['size']) is not int or values['size']!=7 or values['footprint']!='full_square':
            raise ValueError('Top-hat footprint must be the full 7x7 square.')
        super().__init__(values)
    def estimate_background(self,array):
        self.validate_input(array)
        return cv2.morphologyEx(array.astype(np.float64),self.morphology,np.ones((7,7),np.uint8),
                                anchor=(-1,-1),iterations=1,borderType=cv2.BORDER_REFLECT)


class BlackTopHatOperation(WhiteTopHatOperation):
    operation_id='OP-17B';operation_name='square_black_tophat'
    output_representation={'shape':[40,24],'channels':1,'dtype':'float32','intensity_scale':'relative_dark_DN'}
    morphology=cv2.MORPH_CLOSE;reconstruction_sign=-1
