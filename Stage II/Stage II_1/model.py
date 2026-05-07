# -*- coding: utf-8 -*-
"""
Neural network model for patch-based stratigraphic condition classification.

The model is a UNet-style encoder/decoder followed by global pooling and an MLP
classification head. The output is logits of shape (B, K).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two 3x3 convolution layers with GroupNorm and ReLU."""

    def __init__(self, in_ch: int, out_ch: int, num_groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(num_groups, out_ch), num_channels=out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(num_groups, out_ch), num_channels=out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetClassifier(nn.Module):
    """
    UNet-style encoder/decoder followed by global pooling + MLP classification head.

    Parameters
    ----------
    in_ch:
        Number of input channels.
    n_classes:
        Number of output classes.
    """

    def __init__(self, in_ch: int, n_classes: int):
        super().__init__()

        self.enc1 = ConvBlock(in_ch, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = ConvBlock(256, 512)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(512, 1024)
        self.drop_bottleneck = nn.Dropout(0.5)

        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = ConvBlock(1024, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = ConvBlock(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = ConvBlock(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = ConvBlock(128, 64)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(64, 256)
        self.drop1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, 128)
        self.drop2 = nn.Dropout(0.2)
        self.head = nn.Linear(128, n_classes)

    @staticmethod
    def _center_crop(layer: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Center-crop `layer` to match the spatial size of `target`."""
        _, _, h, w = layer.size()
        _, _, th, tw = target.size()
        dy, dx = (h - th) // 2, (w - tw) // 2
        return layer[:, :, dy : dy + th, dx : dx + tw]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        b = self.drop_bottleneck(self.bottleneck(self.pool4(e4)))

        d4 = self.up4(b)
        d4 = torch.cat([d4, self._center_crop(e4, d4)], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, self._center_crop(e3, d3)], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, self._center_crop(e2, d2)], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, self._center_crop(e1, d1)], dim=1)
        d1 = self.dec1(d1)

        feat = self.global_pool(d1).view(x.size(0), -1)
        feat = torch.relu(self.fc1(feat))
        feat = self.drop1(feat)
        feat = torch.relu(self.fc2(feat))
        feat = self.drop2(feat)
        return self.head(feat)