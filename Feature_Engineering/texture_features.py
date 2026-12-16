"""F5_texture: GLCM Haralick (18), uniform LBP R=1,2 (20), and oriented Gabor filters (18) = 56 dims."""

from __future__ import annotations

from typing import List
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from Feature_Engineering.base_extractor import BaseFeatureExtractor, to_2d_intensity_plane


def _quantize_for_texture(plane: np.ndarray, levels: int = 16) -> np.ndarray:
    f64 = plane.astype(np.float64, copy=False)
    pmin = float(np.min(f64))
    pmax = float(np.max(f64))
    if pmax - pmin <= 1.0e-8:
        return np.zeros(f64.shape, dtype=np.uint8)
    scaled = (f64 - pmin) / (pmax - pmin)
    q = np.floor(scaled * float(levels - 1) + 1.0e-9).astype(np.uint8)
    return np.clip(q, 0, levels - 1)


class TextureFeaturesExtractor(BaseFeatureExtractor):
    """F5_texture (56 dims): GLCM (18) + uniform LBP (20) + multi-scale Gabor (18)."""

    group_id = "F5_texture"
    _GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
    _ANGLES = (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)

    def __init__(self, glcm_levels: int = 16) -> None:
        self.glcm_levels = int(glcm_levels)
        self._gabor_kernels = []
        for lam in (4.0, 8.0):
            for deg in (0, 45, 90, 135):
                theta = np.deg2rad(float(deg))
                kern = cv2.getGaborKernel(
                    ksize=(7, 7),
                    sigma=0.56 * lam,
                    theta=theta,
                    lambd=lam,
                    gamma=0.5,
                    psi=0.0,
                    ktype=cv2.CV_32F,
                )
                norm = float(np.sum(np.abs(kern)))
                if norm > 0.0:
                    kern = kern / norm
                self._gabor_kernels.append((lam, deg, kern))

        names: List[str] = []
        for d in (1, 2):
            for prop in self._GLCM_PROPS:
                names.append(f"{self.group_id}__glcm_d{d}_{prop}_mean")
        for prop in self._GLCM_PROPS:
            names.append(f"{self.group_id}__glcm_anisotropy_{prop}")
        for r in (1, 2):
            for b in range(10):
                names.append(f"{self.group_id}__lbp_r{r}_b{b}")
        for lam in (4, 8):
            for deg in (0, 45, 90, 135):
                names.append(f"{self.group_id}__gabor_l{lam}_a{deg}_mean")
                names.append(f"{self.group_id}__gabor_l{lam}_a{deg}_std")
        names.extend(
            [
                f"{self.group_id}__gabor_dom_ratio_l4",
                f"{self.group_id}__gabor_dom_ratio_l8",
            ]
        )
        self._names = names

    @property
    def feature_names(self) -> List[str]:
        return self._names

    def extract_single(self, image: np.ndarray) -> np.ndarray:
        plane = to_2d_intensity_plane(image).astype(np.float32, copy=False)
        q = _quantize_for_texture(plane, levels=self.glcm_levels)

        # GLCM (distances 1 & 2 -> 12 mean + 6 anisotropy at d=1 |0-90| = 18 dims)
        glcm = graycomatrix(
            q,
            distances=[1, 2],
            angles=list(self._ANGLES),
            levels=self.glcm_levels,
            symmetric=True,
            normed=True,
        )
        feats: List[float] = []
        aniso: List[float] = []
        for prop in self._GLCM_PROPS:
            mat = graycoprops(glcm, prop)  # shape (2, 4)
            feats.append(float(np.mean(mat[0])))
        for prop in self._GLCM_PROPS:
            mat = graycoprops(glcm, prop)
            feats.append(float(np.mean(mat[1])))
            aniso.append(float(abs(mat[0, 0] - mat[0, 2])))
        feats.extend(aniso)

        # Uniform LBP at R=1, 2 with P=8 -> 10 bins each = 20 dims
        for r in (1, 2):
            lbp = local_binary_pattern(q, P=8, R=r, method="uniform")
            hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0.0, 10.0))
            hist = hist.astype(np.float64) / float(lbp.size)
            feats.extend(float(v) for v in hist)

        # Oriented Gabor energy (16) + 2 orientation dominance ratios = 18 dims
        energies_by_lam: dict[float, List[float]] = {4.0: [], 8.0: []}
        for lam, _deg, kern in self._gabor_kernels:
            resp = cv2.filter2D(plane, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT)
            mag = np.abs(resp).astype(np.float64)
            m = float(np.mean(mag))
            s = float(np.std(mag, ddof=0))
            feats.extend([m, s])
            energies_by_lam[lam].append(m)

        for lam in (4.0, 8.0):
            vals = energies_by_lam[lam]
            tot = sum(vals) + 1.0e-8
            feats.append(float(max(vals) / tot))

        arr = np.nan_to_num(np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return arr
