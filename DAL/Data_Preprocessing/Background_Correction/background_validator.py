"""Native signed-DN contract; validation never clips or normalizes residuals."""
import numpy as np
from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import BasePreprocessingOperation
from DAL.Data_Preprocessing.Preprocessing_Validation.output_validator import validate_preprocessed_output


class BackgroundOperation(BasePreprocessingOperation):
    authorized_phase='5.5'
    output_representation={'shape':[40,24],'channels':1,'dtype':'float32','intensity_scale':'signed_residual_DN'}
    bounds=(-255.,255.)
    reconstruction_sign=1

    @staticmethod
    def parameters(params,defaults):
        values={**defaults,'boundary':'reflect','precision':'float64','output_dtype':'float32'}
        if set(params or {})-set(values):raise ValueError('Unknown background parameters.')
        values.update(params or {})
        if values['boundary']!='reflect' or values['precision']!='float64' or values['output_dtype']!='float32':
            raise ValueError('Background operations require edge-inclusive reflection and float64 to float32 arithmetic.')
        return values

    def validate_output(self,array):
        result=validate_preprocessed_output(array,min_bound=self.bounds[0]-3.1e-5,max_bound=self.bounds[1]+3.1e-5)
        if not result.valid:raise ValueError(self.operation_id+': '+'; '.join(result.errors))

    def transform(self,array):
        self.validate_input(array)
        background=self.estimate_background(array)
        result=(self.reconstruction_sign*(array.astype(np.float64)-background)).astype(np.float32)
        self.validate_output(result)
        return result

    def estimate_background(self,array):
        raise NotImplementedError
