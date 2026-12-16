"""Prespecified, single-channel resolution alternatives with explicit pixel geometry."""
import cv2
import numpy as np
from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import BasePreprocessingOperation


def resize_float(array, shape, method, padded=False):
    """Pure native float32 geometry operation; no quantization, normalization or clipping."""
    if not isinstance(array,np.ndarray) or array.shape!=(40,24) or array.dtype!=np.float32 or not np.isfinite(array).all():
        raise ValueError('Resize requires a finite native float32 grayscale array.')
    if method not in ('nearest','bilinear','bicubic'):raise ValueError('Unknown interpolation.')
    if tuple(shape) not in ((80,48),(224,224)):raise ValueError('Unapproved output geometry.')
    if padded and (tuple(shape)!=(224,224) or method!='bilinear'):raise ValueError('Padding requires the prescribed bilinear canvas.')
    target=(224,134) if padded else tuple(shape)
    flag={'nearest':cv2.INTER_NEAREST,'bilinear':cv2.INTER_LINEAR,'bicubic':cv2.INTER_CUBIC}[method]
    content=cv2.resize(array,(target[1],target[0]),interpolation=flag)
    if padded:
        result=np.zeros((224,224),np.float32);result[:,45:179]=content;return result
    return content


def validity_mask(representation):
    mask=np.zeros(tuple(representation['shape']),bool)
    y0,x0,y1,x1=representation['valid_content_rect_y0_x0_y1_x1'];mask[y0:y1,x0:x1]=True
    return mask


class ResolutionOperation(BasePreprocessingOperation):
    authorized_phase='5.7';method='nearest';shape=(80,48);padded=False
    def __init__(self,params=None):
        super().__init__(params)
        self.defaults={'interpolation':self.method,'target_shape':list(self.shape),'padding':self.padded,
            'coordinate_convention':'floor_destination_over_scale' if self.method=='nearest' else 'half_pixel_centers',
            'boundary':'edge_replication','cubic_coefficient':-.75 if self.method=='bicubic' else None,
            'clip':False,'padding_value':0.,'padding_alignment':'center','content_rounding':'nearest_integer_half_up'}
        if set(self.params)-set(self.defaults):raise ValueError('Unknown resolution parameter.')
        self.params={**self.defaults,**self.params}
        if self.params!=self.defaults:raise ValueError('Only prespecified resolution settings are authorized.')
        h,w=self.shape;rect=[0,45,224,179] if self.padded else [0,0,h,w]
        self.output_representation={'shape':[h,w],'channels':1,'dtype':'float32','intensity_scale':'0_to_255_with_cubic_overshoot' if self.method=='bicubic' else '0_to_255',
            'representation_type':'resized_grayscale','valid_content_rect_y0_x0_y1_x1':rect,
            'padding_value':0.,'content_shape':[224,134] if self.padded else [h,w],
            'native_shape':[40,24],'interpolation':self.method,'clipped':False}
    def transform(self,array):
        self.validate_input(array);result=resize_float(array.astype(np.float32),self.shape,self.method,self.padded)
        self.validate_output(result);return result
    def validate_output(self,array):
        if not isinstance(array,np.ndarray) or array.shape!=self.shape or array.dtype!=np.float32 or not np.isfinite(array).all():
            raise ValueError('Invalid resized grayscale representation.')
        low,high=(-128.,383.) if self.method=='bicubic' else (-.001,255.001)
        if float(array.min())<low or float(array.max())>high:raise ValueError('Unexpected interpolation numerical range.')
        if self.padded and (np.any(array[:,:45]!=0) or np.any(array[:,179:]!=0)):raise ValueError('Padding changed.')


class Nearest2xOperation(ResolutionOperation):
    operation_id='OP-23N';operation_name='resize_nearest_2x'
class Bilinear2xOperation(ResolutionOperation):
    operation_id='OP-23L';operation_name='resize_bilinear_2x';method='bilinear'
class Bicubic2xOperation(ResolutionOperation):
    operation_id='OP-23C';operation_name='resize_bicubic_2x';method='bicubic'
class Square224Operation(ResolutionOperation):
    operation_id='OP-24W';operation_name='resize_bilinear_square224';method='bilinear';shape=(224,224)
class AspectPad224Operation(Square224Operation):
    operation_id='OP-24P';operation_name='resize_bilinear_aspectpad224';padded=True

PIPELINES={'S1_nearest_80x48_v1':Nearest2xOperation,'S2_bilinear_80x48_v1':Bilinear2xOperation,
    'S3_bicubic_80x48_v1':Bicubic2xOperation,'S4_bilinear_224square_v1':Square224Operation,
    'S5_bilinear_224pad_v1':AspectPad224Operation}
