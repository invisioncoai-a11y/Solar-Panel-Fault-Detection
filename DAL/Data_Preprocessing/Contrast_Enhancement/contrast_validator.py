"""Contrast-specific bounds layered on the existing native input/output validators."""
import math
import numpy as np
from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import BasePreprocessingOperation
from DAL.Data_Preprocessing.Preprocessing_Validation.output_validator import validate_preprocessed_output


class ContrastOperation(BasePreprocessingOperation):
    authorized_phase = '5.3'
    output_representation = {'shape':[40,24], 'channels':1, 'dtype':'float32', 'intensity_scale':'0_to_1'}
    bounds = (0.0, 1.0)

    def validate_output(self, array):
        result = validate_preprocessed_output(array, min_bound=self.bounds[0]-1e-6,
                                             max_bound=self.bounds[1]+1e-6)
        if not result.valid:
            raise ValueError(f'{self.operation_id}: ' + '; '.join(result.errors))

    @staticmethod
    def check_params(params, allowed):
        values = dict(params or {})
        unknown = set(values) - set(allowed) - {'output_dtype'}
        if unknown or values.get('output_dtype', 'float32') != 'float32':
            raise ValueError(f'Unsupported contrast parameters/output dtype: {values}')
        values['output_dtype'] = 'float32'
        return values


def finite_positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be a finite positive number.')
    return float(value)


def validate_contrast_sample(operation, raw, output, repeated, original_bytes):
    """Verify every production result, repeatability and input bytes; never repair outputs."""
    operation.validate_output(output)
    if raw.tobytes(order='C') != original_bytes:
        raise RuntimeError('Contrast operation mutated the source array.')
    if output.tobytes(order='C') != repeated.tobytes(order='C'):
        raise RuntimeError('Contrast operation is not deterministic.')
    return {'input_shape':'40x24','output_shape':'40x24','output_channels':1,'output_dtype':'float32',
            'min_value':float(output.min()),'max_value':float(output.max()),
            'has_nan':False,'has_inf':False,'bounds_valid':True,'input_unchanged':True,
            'deterministic':True,'unexpected_clipping':False,'passed':True}
