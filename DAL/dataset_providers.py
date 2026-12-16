"""NumPy and PyTorch Dataset/DataLoader providers enforcing TestSetLock partition isolation."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

from DAL.Data_Preprocessing.Pipeline_Integration.composed_pipeline import (
    ComposedPreprocessingPipeline,
)
from DAL.Data_Preprocessing.Resolution_Transformation.resolution_operations import resize_float
from Utilities.phase_guard import assert_phase_approved

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


class PVTensorDataset(Dataset):
    """On-demand or cached PyTorch Dataset for native (C, 40, 24) or 224x224 transfer inputs."""

    def __init__(
        self,
        raw_uint8_images: Sequence[np.ndarray],
        labels: Sequence[int],
        pipeline: ComposedPreprocessingPipeline,
        split_role: str = "train",
        resize_mode: Optional[str] = None,  # None | 'warp224' | 'pad224'
        rgb_imagenet: bool = False,
        precompute_native: bool = False,
        final_eval_gate_token: Optional[dict] = None,
    ) -> None:
        if split_role not in ("train", "validation", "test"):
            raise ValueError(f"Unsupported split_role '{split_role}'.")
        if split_role == "test":
            if not (isinstance(final_eval_gate_token, dict) and final_eval_gate_token.get("authorized") is True):
                assert_phase_approved("10")
        self.raw_images = raw_uint8_images
        self.labels = np.asarray(labels, dtype=np.int64)
        self.pipeline = pipeline
        self.split_role = split_role
        self.resize_mode = resize_mode
        self.rgb_imagenet = bool(rgb_imagenet)
        self._cached_tensors: Optional[torch.Tensor] = None
        if precompute_native and resize_mode is None:
            arrs = []
            for img in raw_uint8_images:
                a = pipeline.transform(img)
                if a.ndim == 2:
                    a = a[None, :, :]
                arrs.append(a)
            self._cached_tensors = torch.from_numpy(np.ascontiguousarray(np.stack(arrs, axis=0)))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._cached_tensors is not None:
            return self._cached_tensors[idx], torch.tensor(int(self.labels[idx]), dtype=torch.long)
        arr = self.pipeline.transform(self.raw_images[idx])  # (40, 24) or (2, 40, 24) or (224, 224)
        if self.resize_mode is not None and arr.ndim == 2 and arr.shape == (40, 24):
            padded = self.resize_mode == "pad224"
            arr = resize_float(arr.astype(np.float32, copy=False), (224, 224), "bilinear", padded=padded)
        if arr.ndim == 2:
            arr = arr[None, :, :]  # (1, H, W)
        if self.rgb_imagenet and arr.shape[0] == 1:
            # Map standardized plane monotonically into [0,1]-like range then apply ImageNet stats
            scaled01 = np.clip((arr + 3.0) / 6.0, 0.0, 1.0).astype(np.float32)
            rgb = np.repeat(scaled01, 3, axis=0)
            arr = ((rgb - _IMAGENET_MEAN) / _IMAGENET_STD).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(arr)), torch.tensor(int(self.labels[idx]), dtype=torch.long)
