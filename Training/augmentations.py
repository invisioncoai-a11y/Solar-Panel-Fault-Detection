"""Train-only physically symmetric H/V flip and bounded Gaussian noise augmentations."""

from __future__ import annotations

import torch


class PVTrainAugmentor:
    """Deterministic seed-respecting augmentations applied strictly inside training batches."""

    def __init__(
        self,
        policy: str = "hv_flips",
        h_flip_p: float = 0.5,
        v_flip_p: float = 0.5,
        noise_std: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.policy = str(policy)
        self.h_flip_p = float(h_flip_p)
        self.v_flip_p = float(v_flip_p)
        self.noise_std = float(noise_std)
        self.gen = torch.Generator()
        self.gen.manual_seed(int(seed))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.policy == "none":
            return x
        out = x.clone()
        b = out.shape[0]
        if self.h_flip_p > 0.0:
            mask_h = torch.rand(b, generator=self.gen) < self.h_flip_p
            if mask_h.any():
                out[mask_h] = torch.flip(out[mask_h], dims=[-1])
        if self.v_flip_p > 0.0:
            mask_v = torch.rand(b, generator=self.gen) < self.v_flip_p
            if mask_v.any():
                out[mask_v] = torch.flip(out[mask_v], dims=[-2])
        if self.noise_std > 0.0 and "noise" in self.policy:
            noise = torch.randn(out.shape, generator=self.gen, dtype=out.dtype) * self.noise_std
            out = out + noise
        return out
