"""DL-A PVNativeCNN (1x40x24) and DL-E PVNativeCBAMCNN compact native-resolution PyTorch models."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention2D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(4, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_p = F.adaptive_avg_pool2d(x, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(x, 1).flatten(1)
        scale = torch.sigmoid(self.mlp(avg_p) + self.mlp(max_p)).unsqueeze(-1).unsqueeze(-1)
        return x * scale


class SpatialAttention2D(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_c = torch.mean(x, dim=1, keepdim=True)
        max_c, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg_c, max_c], dim=1)))
        return x * attn


class CBAMBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8, spatial_kernel: int = 7) -> None:
        super().__init__()
        self.ca = ChannelAttention2D(channels, reduction=reduction)
        self.sa = SpatialAttention2D(kernel_size=spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sa(self.ca(x))


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_cbam: bool = False) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.proj = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.cbam = CBAMBlock(out_ch) if use_cbam else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.cbam(out)
        return F.relu(out + self.proj(x), inplace=True)


class PVNativeCNN(nn.Module):
    """DL-A Native-Resolution Compact CNN for (B, C, 40, 24) PV infrared imagery."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 12,
        dropout: float = 0.3,
        use_cbam: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = _ConvBlock(32, 32, use_cbam=use_cbam)
        self.pool1 = nn.MaxPool2d(2)  # (20, 12)
        self.stage2 = _ConvBlock(32, 64, use_cbam=use_cbam)
        self.pool2 = nn.MaxPool2d(2)  # (10, 6)
        self.stage3 = _ConvBlock(64, 128, use_cbam=use_cbam)
        self.pool3 = nn.MaxPool2d(2)  # (5, 3)
        self.stage4 = _ConvBlock(128, 192, use_cbam=use_cbam)
        self.drop = nn.Dropout(p=float(dropout))
        self.fc1 = nn.Linear(192 * 2, 128)
        self.fc2 = nn.Linear(128, self.num_classes)

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.pool1(self.stage1(x))
        x = self.pool2(self.stage2(x))
        x = self.pool3(self.stage3(x))
        x = self.stage4(x)
        avg_p = F.adaptive_avg_pool2d(x, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(x, 1).flatten(1)
        return torch.cat([avg_p, max_p], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.extract_embedding(x)
        h = F.relu(self.fc1(self.drop(emb)), inplace=True)
        return self.fc2(self.drop(h))


class PVNativeCBAMCNN(PVNativeCNN):
    """DL-E Native-Resolution CNN with Channel & Spatial Attention (CBAM) directly at 40x24."""

    def __init__(self, in_channels: int = 1, num_classes: int = 12, dropout: float = 0.3) -> None:
        super().__init__(in_channels=in_channels, num_classes=num_classes, dropout=dropout, use_cbam=True)
