"""F4_spatial_zoning: PV grid (5x3), column/row substring strips, and spatial asymmetry (52 dims)."""

from __future__ import annotations

from typing import List
import numpy as np

from Feature_Engineering.base_extractor import BaseFeatureExtractor, to_2d_intensity_plane


class SpatialZoningExtractor(BaseFeatureExtractor):
    """Extracts 52 PV geometry descriptors aligned with (H=40, W=24) cell matrix and diode strings."""

    group_id = "F4_spatial_zoning"

    def __init__(self) -> None:
        names: List[str] = []
        for r in range(5):
            for c in range(3):
                names.append(f"{self.group_id}__cell_{r}_{c}_mean")
                names.append(f"{self.group_id}__cell_{r}_{c}_std")
        for c in range(3):
            names.append(f"{self.group_id}__col_{c}_mean")
            names.append(f"{self.group_id}__col_{c}_std")
            names.append(f"{self.group_id}__col_{c}_max")
        for r in range(5):
            names.append(f"{self.group_id}__row_{r}_mean")
            names.append(f"{self.group_id}__row_{r}_std")
        names.extend(
            [
                f"{self.group_id}__lr_symmetry_l1",
                f"{self.group_id}__tb_symmetry_l1",
                f"{self.group_id}__border_interior_diff",
            ]
        )
        self._names = names

    @property
    def feature_names(self) -> List[str]:
        return self._names

    def extract_single(self, image: np.ndarray) -> np.ndarray:
        plane = to_2d_intensity_plane(image).astype(np.float64, copy=False)
        feats: List[float] = []

        # 5x3 grid of 8x8 cells (30 dims)
        grid = plane.reshape(5, 8, 3, 8).transpose(0, 2, 1, 3)  # (5, 3, 8, 8)
        g_mean = np.mean(grid, axis=(2, 3))
        g_std = np.std(grid, axis=(2, 3), ddof=0)
        for r in range(5):
            for c in range(3):
                feats.append(float(g_mean[r, c]))
                feats.append(float(g_std[r, c]))

        # 3 vertical column strips (width 8 px each -> 9 dims)
        cols = plane.reshape(40, 3, 8)
        for c in range(3):
            strip = cols[:, c, :]
            feats.append(float(np.mean(strip)))
            feats.append(float(np.std(strip, ddof=0)))
            feats.append(float(np.max(strip)))

        # 5 horizontal row strips (height 8 px each -> 10 dims)
        rows = plane.reshape(5, 8, 24)
        for r in range(5):
            strip = rows[r]
            feats.append(float(np.mean(strip)))
            feats.append(float(np.std(strip, ddof=0)))

        # Spatial asymmetry and border-vs-interior (3 dims)
        lr_sym = float(np.mean(np.abs(plane[:, :12] - np.fliplr(plane[:, 12:]))))
        tb_sym = float(np.mean(np.abs(plane[:20, :] - np.flipud(plane[20:, :]))))
        interior = plane[3:-3, 3:-3]
        border_mask = np.ones((40, 24), dtype=bool)
        border_mask[3:-3, 3:-3] = False
        border_diff = float(np.mean(plane[border_mask]) - np.mean(interior))
        feats.extend([lr_sym, tb_sym, border_diff])

        return np.array(feats, dtype=np.float32)
