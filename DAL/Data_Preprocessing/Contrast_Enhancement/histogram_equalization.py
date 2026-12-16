"""OP-07: OpenCV CDF-min equalization, uint8 LUT then float32 /255 output.

The first occupied CDF is subtracted; constant images keep their input DN.
The library rounds its float32 LUT to nearest uint8. No source JPEG is encoded.
"""
import cv2
import numpy as np
from .contrast_validator import ContrastOperation


class HistogramEqualizationOperation(ContrastOperation):
    operation_id = 'OP-07'
    operation_name = 'hist_eq'

    def __init__(self, params=None):
        p = self.check_params(params, ('nbins','cdf_convention','constant_policy'))
        p.setdefault('nbins',256); p.setdefault('cdf_convention','opencv_cdf_min'); p.setdefault('constant_policy','preserve')
        if p['nbins'] != 256 or p['cdf_convention'] != 'opencv_cdf_min' or p['constant_policy'] != 'preserve':
            raise ValueError('C1 requires 256 bins, OpenCV CDF-min and constant preservation.')
        super().__init__(p)

    def transform(self, array):
        self.validate_input(array)
        result = (cv2.equalizeHist(array).astype(np.float64)/255.0).astype(np.float32)
        self.validate_output(result)
        return result
