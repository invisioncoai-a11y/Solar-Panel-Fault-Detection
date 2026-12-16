"""F1 raw_960, F2 global thermal intensity statistics (18 dims), and F3 quantized histograms (19 dims)."""

from __future__ import annotations

from typing import List
import numpy as np
from scipy.stats import kurtosis, skew

from Feature_Engineering.base_extractor import BaseFeatureExtractor, to_2d_intensity_plane


class RawPixelExtractor(BaseFeatureExtractor):
    """F1_raw_960: Row-major flattened native (40, 24) float32 pixel baseline (960 dims)."""

    group_id = "F1_raw_960"

    def __init__(self) -> None:
        self._names = [f"{self.group_id}__p_{r:02d}_{c:02d}" for r in range(40) for c in range(24)]

    @property
    def feature_names(self) -> List[str]:
        return self._names

    def extract_single(self, image: np.ndarray) -> np.ndarray:
        plane = to_2d_intensity_plane(image)
        return np.ascontiguousarray(plane.ravel(), dtype=np.float32)


class GlobalStatsExtractor(BaseFeatureExtractor):
    """F2_global_stats: 18 global intensity, dispersion, percentile, and shape descriptors."""

    group_id = "F2_global_stats"
    _STAT_KEYS = [
        "mean",
        "std",
        "variance",
        "mad",
        "iqr",
        "range",
        "cv",
        "min",
        "max",
        "p01",
        "p05",
        "p25",
        "p50",
        "p75",
        "p95",
        "p99",
        "skewness",
        "excess_kurtosis",
    ]

    def __init__(self) -> None:
        self._names = [f"{self.group_id}__{k}" for k in self._STAT_KEYS]

    @property
    def feature_names(self) -> List[str]:
        return self._names

    def extract_single(self, image: np.ndarray) -> np.ndarray:
        plane = to_2d_intensity_plane(image).astype(np.float64, copy=False).ravel()
        mean = float(np.mean(plane))
        std = float(np.std(plane, ddof=0))
        var = float(std * std)
        p01, p05, p25, p50, p75, p95, p99 = [
            float(v) for v in np.percentile(plane, [1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0])
        ]
        mad = float(np.median(np.abs(plane - p50)))
        iqr = p75 - p25
        vmin = float(np.min(plane))
        vmax = float(np.max(plane))
        vrange = vmax - vmin
        cv = float(std / (abs(mean) + 1.0e-6))
        if std <= 1.0e-8:
            sk = 0.0
            ku = 0.0
        else:
            sk_val = float(skew(plane, bias=True))
            ku_val = float(kurtosis(plane, fisher=True, bias=True))
            sk = 0.0 if not np.isfinite(sk_val) else sk_val
            ku = 0.0 if not np.isfinite(ku_val) else ku_val
        return np.array(
            [mean, std, var, mad, iqr, vrange, cv, vmin, vmax, p01, p05, p25, p50, p75, p95, p99, sk, ku],
            dtype=np.float32,
        )


class HistogramFeaturesExtractor(BaseFeatureExtractor):
    """F3_hist_features: 16-bin normalized intensity histogram + 3 relative tail ratios (19 dims)."""

    group_id = "F3_hist_features"

    def __init__(self, nbins: int = 16) -> None:
        self.nbins = int(nbins)
        self._names = [f"{self.group_id}__bin_{i:02d}" for i in range(self.nbins)] + [
            f"{self.group_id}__frac_above_mu_1std",
            f"{self.group_id}__frac_above_mu_2std",
            f"{self.group_id}__frac_below_mu_1std",
        ]

    @property
    def feature_names(self) -> List[str]:
        return self._names

    def extract_single(self, image: np.ndarray) -> np.ndarray:
        plane = to_2d_intensity_plane(image).astype(np.float64, copy=False).ravel()
        mean = float(np.mean(plane))
        std = float(np.std(plane, ddof=0))
        if std <= 1.0e-8:
            hist = np.zeros(self.nbins, dtype=np.float64)
            hist[self.nbins // 2] = 1.0
            tail = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        else:
            # Map per-sample standardized intensity clipped to [-4, 4] into uniform histogram bins
            z = (plane - mean) / std
            hist, _ = np.histogram(np.clip(z, -4.0, 4.0), bins=self.nbins, range=(-4.0, 4.0))
            hist = hist.astype(np.float64) / float(plane.size)
            tail = np.array(
                [
                    float(np.mean(z > 1.0)),
                    float(np.mean(z > 2.0)),
                    float(np.mean(z < -1.0)),
                ],
                dtype=np.float64,
            )
        return np.concatenate([hist, tail]).astype(np.float32)
