"""DL-D Paper-inspired approximate SolarAttnNet comparator (explicitly NOT an exact claim)."""

from __future__ import annotations

import torch
import torch.nn as nn

from Models.deep_learning.native_pv_cnn import CBAMBlock


class SolarAttnNetApprox(nn.Module):
    """Paper-inspired approximate attention CNN comparator on resized inputs (is_approximate_lit_ref=True)."""

    is_approximate_lit_ref = True

    def __init__(self, in_channels: int = 3, num_classes: int = 12, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            CBAMBlock(64, reduction=8, spatial_kernel=7),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            CBAMBlock(128, reduction=8, spatial_kernel=7),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, int(num_classes)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
