"""F7_thermal_blob: Model-independent relative anomaly region descriptors (26 dims)."""

from __future__ import annotations

from typing import List
import cv2
import numpy as np
from scipy.ndimage import maximum_filter

from Feature_Engineering.base_extractor import BaseFeatureExtractor, to_2d_intensity_plane


class ThermalBlobExtractor(BaseFeatureExtractor):
    """Extracts 26 morphological descriptors of bright/dark z-score anomaly candidates."""

    group_id = "F7_thermal_blob"
    _KEYS = [
        "hot_frac_k15",
        "hot_frac_k20",
        "hot_frac_k25",
        "cold_frac_k15",
        "num_hot_comp_k15",
        "num_hot_comp_k20",
        "largest_hot_area_frac_k15",
        "mean_hot_area_frac_k15",
        "largest_hot_aspect_k15",
        "largest_hot_solidity_k15",
        "largest_hot_cy_norm_k15",
        "largest_hot_cx_norm_k15",
        "largest_hot_contrast_z_k15",
        "hot_comp_centroid_spread_k15",
        "largest_hot_area_frac_k20",
        "largest_hot_contrast_z_k20",
        "num_cold_comp_k15",
        "largest_cold_area_frac_k15",
        "largest_cold_aspect_k15",
        "cold_border_overlap_k15",
        "num_local_peaks_k15",
        "num_local_peaks_k20",
        "max_local_peak_z",
        "mean_local_peak_z",
        "peak_centroid_spread",
        "peak_border_frac",
    ]

    def __init__(self) -> None:
        self._names = [f"{self.group_id}__{k}" for k in self._KEYS]
        self._border_mask = np.ones((40, 24), dtype=bool)
        self._border_mask[3:-3, 3:-3] = False

    @property
    def feature_names(self) -> List[str]:
        return self._names

    @staticmethod
    def _analyze_mask(mask: np.ndarray, z_img: np.ndarray, border_mask: np.ndarray) -> dict[str, float]:
        n_pix = float(mask.size)
        if not np.any(mask):
            return {
                "count": 0.0,
                "largest_area_frac": 0.0,
                "mean_area_frac": 0.0,
                "largest_aspect": 1.0,
                "largest_solidity": 0.0,
                "largest_cy": 0.5,
                "largest_cx": 0.5,
                "largest_contrast_z": 0.0,
                "centroid_spread": 0.0,
                "border_overlap": 0.0,
            }
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        n_comp = max(0, num_labels - 1)
        if n_comp == 0:
            return {
                "count": 0.0,
                "largest_area_frac": 0.0,
                "mean_area_frac": 0.0,
                "largest_aspect": 1.0,
                "largest_solidity": 0.0,
                "largest_cy": 0.5,
                "largest_cx": 0.5,
                "largest_contrast_z": 0.0,
                "centroid_spread": 0.0,
                "border_overlap": 0.0,
            }
        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
        best_idx = int(np.argmax(areas)) + 1
        best_area = float(stats[best_idx, cv2.CC_STAT_AREA])
        bw = float(max(1, stats[best_idx, cv2.CC_STAT_WIDTH]))
        bh = float(max(1, stats[best_idx, cv2.CC_STAT_HEIGHT]))
        aspect = max(bw, bh) / min(bw, bh)
        solidity = best_area / (bw * bh)
        cx, cy = float(centroids[best_idx, 0]) / 24.0, float(centroids[best_idx, 1]) / 40.0

        comp_mask = labels == best_idx
        bg_mask = ~mask
        bg_mean = float(np.mean(z_img[bg_mask])) if np.any(bg_mask) else 0.0
        contrast_z = float(np.mean(z_img[comp_mask]) - bg_mean)

        if n_comp >= 2:
            cy_all = centroids[1:, 1] / 40.0
            cx_all = centroids[1:, 0] / 24.0
            spread = float(np.sqrt(np.var(cy_all) + np.var(cx_all)))
        else:
            spread = 0.0
        border_overlap = float(np.mean(border_mask[mask]))
        return {
            "count": float(n_comp),
            "largest_area_frac": best_area / n_pix,
            "mean_area_frac": float(np.mean(areas)) / n_pix,
            "largest_aspect": float(aspect),
            "largest_solidity": float(solidity),
            "largest_cy": cy,
            "largest_cx": cx,
            "largest_contrast_z": contrast_z,
            "centroid_spread": spread,
            "border_overlap": border_overlap,
        }

    def extract_single(self, image: np.ndarray) -> np.ndarray:
        plane = to_2d_intensity_plane(image).astype(np.float64, copy=False)
        mean = float(np.mean(plane))
        std = float(np.std(plane, ddof=0))
        if std <= 1.0e-8:
            z = np.zeros(plane.shape, dtype=np.float64)
        else:
            z = (plane - mean) / std

        hot15 = z > 1.5
        hot20 = z > 2.0
        hot25 = z > 2.5
        cold15 = z < -1.5

        h15 = self._analyze_mask(hot15, z, self._border_mask)
        h20 = self._analyze_mask(hot20, z, self._border_mask)
        c15 = self._analyze_mask(cold15, -z, self._border_mask)

        # 3x3 local maxima peaks (6 dims)
        is_max = (z == maximum_filter(z, size=3, mode="nearest")) & (std > 1.0e-8)
        peaks15 = is_max & hot15
        peaks20 = is_max & hot20
        n_p15 = int(np.sum(peaks15))
        n_p20 = int(np.sum(peaks20))
        if n_p15 > 0:
            p_vals = z[peaks15]
            max_pz = float(np.max(p_vals))
            mean_pz = float(np.mean(p_vals))
            ys, xs = np.nonzero(peaks15)
            spread_p = (
                float(np.sqrt(np.var(ys / 40.0) + np.var(xs / 24.0)))
                if n_p15 >= 2
                else 0.0
            )
            p_border = float(np.mean(self._border_mask[peaks15]))
        else:
            max_pz = 0.0
            mean_pz = 0.0
            spread_p = 0.0
            p_border = 0.0

        vec = np.array(
            [
                float(np.mean(hot15)),
                float(np.mean(hot20)),
                float(np.mean(hot25)),
                float(np.mean(cold15)),
                h15["count"],
                h20["count"],
                h15["largest_area_frac"],
                h15["mean_area_frac"],
                h15["largest_aspect"],
                h15["largest_solidity"],
                h15["largest_cy"],
                h15["largest_cx"],
                h15["largest_contrast_z"],
                h15["centroid_spread"],
                h20["largest_area_frac"],
                h20["largest_contrast_z"],
                c15["count"],
                c15["largest_area_frac"],
                c15["largest_aspect"],
                c15["border_overlap"],
                float(n_p15),
                float(n_p20),
                max_pz,
                mean_pz,
                spread_p,
                p_border,
            ],
            dtype=np.float32,
        )
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
