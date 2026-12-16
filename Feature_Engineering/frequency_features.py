"""F8_frequency_optional: 2D DCT zig-zag coefficients (20) + FFT radial/directional power (12) = 32 dims."""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
from scipy.fft import dctn, fft2, fftshift

from Feature_Engineering.base_extractor import BaseFeatureExtractor, to_2d_intensity_plane


def _zigzag_indices(rows: int, cols: int, count: int) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for s in range(rows + cols - 1):
        diag = [(r, s - r) for r in range(max(0, s - cols + 1), min(rows, s + 1))]
        if s % 2 == 0:
            diag.reverse()
        for pt in diag:
            if pt != (0, 0):
                pairs.append(pt)
                if len(pairs) >= count:
                    return pairs
    return pairs


class FrequencyFeaturesExtractor(BaseFeatureExtractor):
    """F8_frequency_optional (32 dims): Top-20 low-freq DCT coeffs + 12 FFT spectral bands."""

    group_id = "F8_frequency_optional"

    def __init__(self) -> None:
        self._zz = _zigzag_indices(40, 24, 20)
        names = [f"{self.group_id}__dct_zz_{i:02d}" for i in range(20)]
        names.extend(f"{self.group_id}__fft_radial_r{i}" for i in range(4))
        names.extend(f"{self.group_id}__fft_angular_b{i}" for i in range(4))
        names.extend(
            [
                f"{self.group_id}__fft_hv_ratio",
                f"{self.group_id}__fft_dc_log_power",
                f"{self.group_id}__fft_high_low_ratio",
                f"{self.group_id}__fft_spectral_entropy",
            ]
        )
        self._names = names

        fy = np.fft.fftshift(np.fft.fftfreq(40))
        fx = np.fft.fftshift(np.fft.fftfreq(24))
        yy, xx = np.meshgrid(fy, fx, indexing="ij")
        rr = np.sqrt(yy * yy + xx * xx)
        ang = np.abs(np.arctan2(yy, xx))  # [0, pi]
        self._radial_masks = [
            (rr > 0.0) & (rr <= 0.125),
            (rr > 0.125) & (rr <= 0.25),
            (rr > 0.25) & (rr <= 0.375),
            rr > 0.375,
        ]
        ang_fold = np.minimum(ang, np.pi - ang)  # [0, pi/2]
        self._ang_masks = [
            (rr > 0.0) & (ang_fold <= np.pi / 8.0),
            (rr > 0.0) & (ang_fold > np.pi / 8.0) & (ang_fold <= np.pi / 4.0),
            (rr > 0.0) & (ang_fold > np.pi / 4.0) & (ang_fold <= 3.0 * np.pi / 8.0),
            (rr > 0.0) & (ang_fold > 3.0 * np.pi / 8.0),
        ]
        self._low_mask = (rr > 0.0) & (rr <= 0.20)
        self._high_mask = rr > 0.20

    @property
    def feature_names(self) -> List[str]:
        return self._names

    def extract_single(self, image: np.ndarray) -> np.ndarray:
        plane = to_2d_intensity_plane(image).astype(np.float64, copy=False)
        dct = dctn(plane, type=2, norm="ortho")
        dct_feats = [float(np.log1p(abs(dct[r, c]))) for r, c in self._zz]

        power = np.abs(fftshift(fft2(plane))) ** 2
        tot_ac = float(np.sum(power[self._low_mask | self._high_mask])) + 1.0e-8
        radial_feats = [float(np.log1p(np.sum(power[m]))) for m in self._radial_masks]
        ang_feats = [float(np.sum(power[m]) / tot_ac) for m in self._ang_masks]

        hv_ratio = float((np.sum(power[self._ang_masks[0]]) + 1.0e-8) / (np.sum(power[self._ang_masks[3]]) + 1.0e-8))
        dc_power = float(np.log1p(power[20, 12]))
        high_low = float((np.sum(power[self._high_mask]) + 1.0e-8) / (np.sum(power[self._low_mask]) + 1.0e-8))
        p_norm = power.ravel() / (float(np.sum(power)) + 1.0e-12)
        p_nz = p_norm[p_norm > 0.0]
        spec_ent = float(-np.sum(p_nz * np.log2(p_nz)))

        vec = np.array(
            dct_feats + radial_feats + ang_feats + [hv_ratio, dc_power, high_low, spec_ent],
            dtype=np.float32,
        )
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
