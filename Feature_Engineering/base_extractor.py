"""Abstract BaseFeatureExtractor interface for deterministic PV infrared descriptors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Sequence
import numpy as np

from Contracts.feature_contracts import FeatureMatrix, FeatureSchema
from Utilities.hashing import compute_bytes_sha256


def to_2d_intensity_plane(image: np.ndarray) -> np.ndarray:
    """Extract canonical 2D (40, 24) float32 intensity plane from 2D or dual-channel (2, 40, 24) tensor."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape != (40, 24):
            raise ValueError(f"Expected 2D shape (40, 24), got {arr.shape}.")
        return arr
    if arr.ndim == 3 and arr.shape == (2, 40, 24):
        return arr[0]
    if arr.ndim == 3 and arr.shape == (1, 40, 24):
        return arr[0]
    raise ValueError(f"Unsupported image shape for native PV feature extraction: {arr.shape}.")


class BaseFeatureExtractor(ABC):
    """Contract for single-group domain feature extractors producing finite float32 vectors."""

    group_id: str = "base"
    version: str = "1.0.0"

    @property
    @abstractmethod
    def feature_names(self) -> List[str]:
        """Ordered prefixed feature names `<group_id>__<name>`."""

    @property
    def dim(self) -> int:
        return len(self.feature_names)

    @abstractmethod
    def extract_single(self, image: np.ndarray) -> np.ndarray:
        """Extract 1D float32 feature vector from one preprocessed image."""

    def extract_batch(
        self,
        images: Sequence[np.ndarray],
        split_role: str = "train",
        image_ids: Sequence[str] | None = None,
        y_12: np.ndarray | None = None,
        y_bin: np.ndarray | None = None,
        group_ids: Sequence[str] | None = None,
        preprocessing_id: str = "P1",
    ) -> FeatureMatrix:
        n = len(images)
        d = self.dim
        mat = np.empty((n, d), dtype=np.float32)
        for i, img in enumerate(images):
            vec = self.extract_single(img)
            if vec.shape != (d,):
                raise ValueError(f"{self.group_id} returned shape {vec.shape}, expected ({d},).")
            if not np.all(np.isfinite(vec)):
                raise ValueError(f"Non-finite feature value produced by {self.group_id} at sample {i}.")
            mat[i] = vec

        names = list(self.feature_names)
        schema = FeatureSchema(
            feature_set_id=self.group_id,
            feature_names=names,
            group_map={self.group_id: names},
            total_dim=d,
            preprocessing_id=preprocessing_id,
            extractor_version=self.version,
        )
        ids = list(image_ids) if image_ids is not None else [str(i) for i in range(n)]
        gids = list(group_ids) if group_ids is not None else [f"g_{i}" for i in range(n)]
        return FeatureMatrix(
            split_role=split_role,
            image_ids=ids,
            X=mat,
            y_12=y_12,
            y_bin=y_bin,
            group_ids=gids,
            schema=schema,
            matrix_sha256=compute_bytes_sha256(np.ascontiguousarray(mat).tobytes()),
        )
