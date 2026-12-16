"""Read-only descriptive spatial intensity & profile accumulator on native (40, 24) arrays."""

from typing import Dict, Tuple

import numpy as np

from DAL.Dataset_Loading.label_encoder import IMMUTABLE_CLASS_MAPPING


class SpatialIntensityAccumulator:
    """Streaming spatial map accumulator (descriptive inspection only; never model features)."""

    def __init__(self, height: int = 40, width: int = 24) -> None:
        self.height = height
        self.width = width
        self.class_counts: Dict[str, int] = {c: 0 for c in IMMUTABLE_CLASS_MAPPING.keys()}
        self.class_sums: Dict[str, np.ndarray] = {
            c: np.zeros((height, width), dtype=np.float64) for c in IMMUTABLE_CLASS_MAPPING.keys()
        }
        self.class_sq_sums: Dict[str, np.ndarray] = {
            c: np.zeros((height, width), dtype=np.float64) for c in IMMUTABLE_CLASS_MAPPING.keys()
        }
        self.class_bright_frac_sum: Dict[str, float] = {c: 0.0 for c in IMMUTABLE_CLASS_MAPPING.keys()}
        self.class_dark_frac_sum: Dict[str, float] = {c: 0.0 for c in IMMUTABLE_CLASS_MAPPING.keys()}
        self.global_count = 0
        self.global_sum = np.zeros((height, width), dtype=np.float64)
        self.global_sq_sum = np.zeros((height, width), dtype=np.float64)

    def update(self, arr: np.ndarray, class_name: str) -> None:
        if arr is None or arr.shape != (self.height, self.width):
            return
        img = arr.astype(np.float64)
        self.global_count += 1
        self.global_sum += img
        self.global_sq_sum += img * img

        mean_val = float(img.mean())
        std_val = float(img.std(ddof=0))
        bright_frac = float(np.mean(img > (mean_val + 2.0 * std_val))) if std_val > 1e-6 else 0.0
        dark_frac = float(np.mean(img < (mean_val - 1.5 * std_val))) if std_val > 1e-6 else 0.0

        if class_name in self.class_counts:
            self.class_counts[class_name] += 1
            self.class_sums[class_name] += img
            self.class_sq_sums[class_name] += img * img
            self.class_bright_frac_sum[class_name] += bright_frac
            self.class_dark_frac_sum[class_name] += dark_frac

    def _center_border_metrics(self, mean_map: np.ndarray) -> Tuple[float, float, float]:
        r0, r1 = self.height // 4, (3 * self.height) // 4
        c0, c1 = self.width // 4, (3 * self.width) // 4
        center = mean_map[r0:r1, c0:c1]
        mask = np.ones_like(mean_map, dtype=bool)
        mask[r0:r1, c0:c1] = False
        border = mean_map[mask]
        c_mean = float(center.mean())
        b_mean = float(border.mean())
        return round(c_mean, 4), round(b_mean, 4), round(c_mean - b_mean, 4)

    def finalize(self) -> Dict[str, object]:
        mean_maps: Dict[str, np.ndarray] = {}
        std_maps: Dict[str, np.ndarray] = {}
        horiz_profiles: Dict[str, List[float]] = {} if False else {}
        vert_profiles: Dict[str, List[float]] = {}
        per_class_summary: Dict[str, Dict[str, object]] = {}

        for cls_name, cnt in self.class_counts.items():
            if cnt == 0:
                m_map = np.zeros((self.height, self.width), dtype=np.float64)
                s_map = np.zeros((self.height, self.width), dtype=np.float64)
            else:
                m_map = self.class_sums[cls_name] / float(cnt)
                var_map = np.maximum(0.0, (self.class_sq_sums[cls_name] / float(cnt)) - (m_map * m_map))
                s_map = np.sqrt(var_map)

            mean_maps[cls_name] = m_map
            std_maps[cls_name] = s_map
            horiz_profiles[cls_name] = [round(float(x), 4) for x in m_map.mean(axis=0)]
            vert_profiles[cls_name] = [round(float(x), 4) for x in m_map.mean(axis=1)]
            c_mean, b_mean, cb_diff = self._center_border_metrics(m_map)
            per_class_summary[cls_name] = {
                "count": cnt,
                "spatial_mean_min": round(float(m_map.min()), 4),
                "spatial_mean_max": round(float(m_map.max()), 4),
                "spatial_std_avg": round(float(s_map.mean()), 4),
                "center_mean": c_mean,
                "border_mean": b_mean,
                "center_minus_border": cb_diff,
                "avg_relative_bright_px_frac_gt2std": round(self.class_bright_frac_sum[cls_name] / float(max(1, cnt)), 6),
                "avg_relative_dark_px_frac_lt1_5std": round(self.class_dark_frac_sum[cls_name] / float(max(1, cnt)), 6),
            }

        if self.global_count > 0:
            g_mean = self.global_sum / float(self.global_count)
            g_var = np.maximum(0.0, (self.global_sq_sum / float(self.global_count)) - (g_mean * g_mean))
            g_std = np.sqrt(g_var)
        else:
            g_mean = np.zeros((self.height, self.width), dtype=np.float64)
            g_std = np.zeros((self.height, self.width), dtype=np.float64)

        g_c, g_b, g_diff = self._center_border_metrics(g_mean)
        return {
            "descriptive_only_note": "Descriptive inspection statistics ONLY; never used as model input features or masks.",
            "global_sample_count": self.global_count,
            "global_spatial_summary": {
                "center_mean": g_c,
                "border_mean": g_b,
                "center_minus_border": g_diff,
                "mean_of_spatial_std_map": round(float(g_std.mean()), 4),
            },
            "global_mean_map": g_mean,
            "global_std_map": g_std,
            "class_mean_maps": mean_maps,
            "class_std_maps": std_maps,
            "horizontal_profiles": horiz_profiles,
            "vertical_profiles": vert_profiles,
            "per_class_spatial_summary": per_class_summary,
        }
