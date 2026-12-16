"""DL-B ResNet-18 (warp/pad) & DL-C MobileNetV3-Small controlled transfer learning backbones."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class ResNet18PVClassifier(nn.Module):
    """Controlled ResNet-18 classifier handling 3-ch ImageNet transfer or 1-ch native adaptation."""

    def __init__(
        self,
        num_classes: int = 12,
        pretrained: bool = True,
        in_channels: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.pretrained_used = False
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            backbone = models.resnet18(weights=weights)
            self.pretrained_used = bool(pretrained)
        except Exception:
            backbone = models.resnet18(weights=None)
            self.pretrained_used = False

        if in_channels != 3:
            old_conv = backbone.conv1
            new_conv = nn.Conv2d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            with torch.no_grad():
                if in_channels == 1:
                    new_conv.weight.copy_(old_conv.weight.sum(dim=1, keepdim=True))
                else:
                    nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
            backbone.conv1 = new_conv

        in_feats = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(in_feats, int(num_classes)),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class MobileNetV3SmallPVClassifier(nn.Module):
    """DL-C Lightweight MobileNetV3-Small transfer comparator (~1.5M-2.5M params)."""

    def __init__(
        self,
        num_classes: int = 12,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.pretrained_used = False
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            backbone = models.mobilenet_v3_small(weights=weights)
            self.pretrained_used = bool(pretrained)
        except Exception:
            backbone = models.mobilenet_v3_small(weights=None)
            self.pretrained_used = False

        in_feats = backbone.classifier[-1].in_features
        backbone.classifier[-1] = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(in_feats, int(num_classes)),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
