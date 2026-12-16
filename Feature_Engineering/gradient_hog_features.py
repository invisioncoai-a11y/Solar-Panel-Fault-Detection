"""F6_gradient_hog: Sobel summaries (10), multi-threshold edge densities (6), compact HOG (192) = 208 dims."""

from __future__ import annotations

from typing import List
import cv2
import numpy as np
from skimage.feature import hog

from Feature_Engineering.base_extractor import BaseFeatureExtractor, to_2d_intensity_plane


class GradientHogExtractor(BaseFeatureExtractor):
    """Extracts 208 gradient, edge-density, and HOG shape descriptors on native (40, 24) planes."""

    group_id = "F6_gradient_hog"

    def __init__(self, orientations: int = 6) -> None:
        self.orientations = int(orientations)
        names: List[str] = [
            f"{self.group_id}__gx_mean",
            f"{self.group_id}__gx_std",
            f"{self.group_id}__gx_p95",
            f"{self.group_id}__gy_mean",
            f"{self.group_id}__gy_std",
            f"{self.group_id}__gy_p95",
            f"{self.group_id}__gmag_mean",
            f"{self.group_id}__gmag_std",
            f"{self.group_id}__gmag_p95",
            f"{self.group_id}__gx_gy_energy_ratio",
            f"{self.group_id}__edge_low_full",
            f"{self.group_id}__edge_med_full",
            f"{self.group_id}__edge_high_full",
            f"{self.group_id}__edge_low_interior",
            f"{self.group_id}__edge_med_interior",
            f"{self.group_id}__edge_high_interior",
        ]
        # 5x3 cells with 2x2 blocks -> 4x2=8 blocks * 4 cells * 6 orientations = 192 dims
        hog_len = 8 * 4 * self.orientations
        names.extend(f"{self.group_id}__hog_{i:03d}" for i in range(hog_len))
        self._names = names

    @property
    def feature_names(self) -> List[str]:
        return self._names

    def extract_single(self, image: np.ndarray) -> np.ndarray:
        plane = to_2d_intensity_plane(image).astype(np.float32, copy=False)
        gx = cv2.Sobel(plane, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT)
        gy = cv2.Sobel(plane, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT)
        ax = np.abs(gx)
        ay = np.abs(gy)
        mag = np.sqrt(gx * gx + gy * gy)

        ex = float(np.sum(gx * gx))
        ey = float(np.sum(gy * gy))
        ratio = ex / (ey + 1.0e-8)

        sobel_feats = [
            float(np.mean(ax)),
            float(np.std(ax, ddof=0)),
            float(np.percentile(ax, 95.0)),
            float(np.mean(ay)),
            float(np.std(ay, ddof=0)),
            float(np.percentile(ay, 95.0)),
            float(np.mean(mag)),
            float(np.std(mag, ddof=0)),
            float(np.percentile(mag, 95.0)),
            ratio,
        ]

        # Multi-threshold gradient/Canny edge density full vs interior (6 dims)
        mag_std = float(np.std(mag, ddof=0))
        mag_mean = float(np.mean(mag))
        if mag_std <= 1.0e-8:
            edge_feats = [0.0] * 6
        else:
            thresholds = [mag_mean + 0.5 * mag_std, mag_mean + 1.0 * mag_std, mag_mean + 1.5 * mag_std]
            full = [float(np.mean(mag > t)) for t in thresholds]
            interior_mag = mag[3:-3, 3:-3]
            interior = [float(np.mean(interior_mag > t)) for t in thresholds]
            edge_feats = full + interior

        hog_vec = hog(
            plane,
            orientations=self.orientations,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        ).astype(np.float32)

        out = np.concatenate(
            [np.array(sobel_feats + edge_feats, dtype=np.float32), hog_vec]
        ).astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
