"""3D U-Net for volumetric BraTS segmentation.

Same architectural idea as the 2D U-Net but with 3D convolutions and pooling.
Smaller base channels to fit in 6 GB VRAM at patch size 128 x 128 x 96.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool3d(2)
        self.conv = DoubleConv3d(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True)
        self.conv = DoubleConv3d(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # pad if sizes drift on odd inputs
        dz = skip.size(2) - x.size(2)
        dy = skip.size(3) - x.size(3)
        dx = skip.size(4) - x.size(4)
        if dz or dy or dx:
            x = F.pad(x, [dx // 2, dx - dx // 2,
                          dy // 2, dy - dy // 2,
                          dz // 2, dz - dz // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class UNet3D(nn.Module):
    """3D U-Net with 4 encoder / 4 decoder stages.

    Default base=16 keeps the model around ~5M params and fits a single
    128 x 128 x 96 patch with batch=1 in 6 GB VRAM under AMP.
    """

    def __init__(self, in_channels: int = 4, num_classes: int = 4, base: int = 16):
        super().__init__()
        self.inc = DoubleConv3d(in_channels, base)
        self.d1 = Down3d(base, base * 2)
        self.d2 = Down3d(base * 2, base * 4)
        self.d3 = Down3d(base * 4, base * 8)
        self.d4 = Down3d(base * 8, base * 16)

        self.u1 = Up3d(base * 16 + base * 8, base * 8)
        self.u2 = Up3d(base * 8 + base * 4, base * 4)
        self.u3 = Up3d(base * 4 + base * 2, base * 2)
        self.u4 = Up3d(base * 2 + base, base)
        self.outc = nn.Conv3d(base, num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.d1(x1)
        x3 = self.d2(x2)
        x4 = self.d3(x3)
        x5 = self.d4(x4)
        y = self.u1(x5, x4)
        y = self.u2(y, x3)
        y = self.u3(y, x2)
        y = self.u4(y, x1)
        return self.outc(y)
