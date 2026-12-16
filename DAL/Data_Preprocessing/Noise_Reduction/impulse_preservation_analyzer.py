"""Relative peak and small-neighborhood diagnostics, never lesion annotations."""
import numpy as np
from .edge_preservation_analyzer import ratio

def peak_metrics(raw,output):
    x=np.asarray(raw,dtype=np.float64);y=np.asarray(output,dtype=np.float64)
    baseline=float(np.median(x));yb=float(np.median(y))
    bright=np.unravel_index(np.argmax(x),x.shape);dark=np.unravel_index(np.argmin(x),x.shape)
    iy=min(bright[0],38);ix=min(bright[1],22)
    region_x=float(x[iy:iy+2,ix:ix+2].mean()-baseline)
    region_y=float(y[iy:iy+2,ix:ix+2].mean()-yb)
    return {'peak_contrast_retention':ratio(float(y[bright]-yb),float(x[bright]-baseline)),
            'dark_contrast_retention':ratio(float(yb-y[dark]),float(baseline-x[dark])),
            'bright_peak_change_dn':float(y[bright]-x[bright]),'dark_peak_change_dn':float(y[dark]-x[dark]),
            'small_bright_region_retention':ratio(region_y,region_x)}
