"""Prespecified relative-intensity candidates, never localization annotations."""
import numpy as np
from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import BasePreprocessingOperation
from DAL.Data_Preprocessing.Background_Correction.median_background import MedianBackgroundOperation
from DAL.Data_Preprocessing.Background_Correction.morphological_tophat import WhiteTopHatOperation,BlackTopHatOperation


def otsu_threshold(array):
    """Smallest maximizing threshold; exact rational between-class variance comparison."""
    hist=np.bincount(array.ravel(),minlength=256).tolist();n=array.size
    total=sum(i*c for i,c in enumerate(hist));weight=partial=0;best_num=-1;best_den=1;threshold=int(array.min())
    for t in range(255):
        weight+=hist[t];partial+=t*hist[t]
        if not 0<weight<n:continue
        numerator=(partial*n-total*weight)**2;denominator=weight*(n-weight)
        if numerator*best_den>best_num*denominator:
            best_num,best_den,threshold=numerator,denominator,t
    return threshold


class CandidateOperation(BasePreprocessingOperation):
    authorized_phase='5.6';bounds=(0,1)
    output_representation={'shape':[40,24],'channels':1,'dtype':'bool','intensity_scale':'binary_candidate',
                           'representation_type':'candidate_mask','ground_truth':False}
    defaults={};polarity='bright';kind='percentile'
    def __init__(self,params=None):
        super().__init__(params)
        if set(self.params)-set(self.defaults):raise ValueError('Unknown candidate parameters.')
        self.params={**self.defaults,**self.params}
        if self.params!=self.defaults:raise ValueError('Only the prespecified candidate configuration is authorized.')
        self.background=None
        if self.kind=='local':self.background=MedianBackgroundOperation()
        if self.kind=='morph':self.background=(WhiteTopHatOperation if self.polarity=='bright' else BlackTopHatOperation)()
    def serialize_fitted_state(self):
        return {**super().serialize_fitted_state(),'background_operation_fingerprint':self.background.get_fingerprint() if self.background else None}
    def validate_output(self,array):
        if not isinstance(array,np.ndarray) or array.shape!=(40,24) or array.dtype!=np.bool_:
            raise ValueError('Candidates must be native boolean masks, never intensity arrays.')
    def transform(self,array):
        self.validate_input(array)
        if self.kind=='percentile':
            threshold=np.percentile(array,self.params['percentile'],method='linear')
            result=array>threshold if self.polarity=='bright' else array<threshold
        elif self.kind=='local':
            residual=self.background.transform(array).astype(np.float64);background=array.astype(np.float64)-residual
            threshold=np.maximum(self.params['minimum_deviation_dn'],self.params['relative_fraction']*np.abs(background))
            result=(residual if self.polarity=='bright' else -residual)>threshold
        elif self.kind=='otsu':result=array>otsu_threshold(array)
        elif self.kind=='morph':result=self.background.transform(array)>self.params['threshold_dn']
        else:raise RuntimeError('Unknown candidate method.')
        self.validate_output(result);return result

class BrightPercentileOperation(CandidateOperation):
    operation_id='OP-19B';operation_name='candidate_bright_percentile';defaults={'percentile':95.,'comparison':'strict','method':'linear'}
class DarkPercentileOperation(CandidateOperation):
    operation_id='OP-19D';operation_name='candidate_dark_percentile';polarity='dark';defaults={'percentile':5.,'comparison':'strict','method':'linear'}
class PositiveLocalOperation(CandidateOperation):
    operation_id='OP-20B';operation_name='candidate_positive_local';kind='local'
    defaults={'background':'B2_median_k9_v1','relative_fraction':.1,'minimum_deviation_dn':3.,'comparison':'strict'}
class NegativeLocalOperation(PositiveLocalOperation):
    operation_id='OP-20D';operation_name='candidate_negative_local';polarity='dark'
class OtsuCandidateOperation(CandidateOperation):
    operation_id='OP-21';operation_name='candidate_otsu';kind='otsu';polarity='high_intensity_partition'
    defaults={'comparison':'strict','tie_policy':'smallest_maximizer','constant_policy':'empty'}
class MorphBrightOperation(CandidateOperation):
    operation_id='OP-22B';operation_name='candidate_morph_bright';kind='morph'
    defaults={'background':'B3_white_tophat_square7_v1','threshold_dn':3.,'comparison':'strict'}
class MorphDarkOperation(CandidateOperation):
    operation_id='OP-22D';operation_name='candidate_morph_dark';kind='morph';polarity='dark'
    defaults={'background':'B4_black_tophat_square7_v1','threshold_dn':3.,'comparison':'strict'}

PIPELINES={
    'R1_bright_p95_v1':BrightPercentileOperation,'R2_dark_p5_v1':DarkPercentileOperation,
    'R3_positive_local_median9_v1':PositiveLocalOperation,'R4_negative_local_median9_v1':NegativeLocalOperation,
    'R5_otsu_high_partition_v1':OtsuCandidateOperation,'R6B_white_tophat_candidates_v1':MorphBrightOperation,
    'R6D_black_tophat_candidates_v1':MorphDarkOperation}
