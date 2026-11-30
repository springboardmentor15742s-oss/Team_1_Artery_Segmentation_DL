"""ARCADE-compatible five-level U-Net.

Architecture and state-dict naming match Team 2's pretrained
ARCADE U-Net checkpoints. Kept separate from Team 1's CT models.
"""

import torch
import torch.nn as nn


class ArcadeConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ArcadeUNet(nn.Module):
    """Five-level U-Net compatible with Team 2's ARCADE checkpoints."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base: int = 16,
    ):
        super().__init__()

        self.pool = nn.MaxPool2d(2)

        self.enc0 = ArcadeConvBlock(in_channels, base)
        self.enc1 = ArcadeConvBlock(base, base * 2)
        self.enc2 = ArcadeConvBlock(base * 2, base * 4)
        self.enc3 = ArcadeConvBlock(base * 4, base * 8)
        self.bridge = ArcadeConvBlock(base * 8, base * 16)

        self.up3 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec3 = ArcadeConvBlock(base * 16, base * 8)

        self.up2 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec2 = ArcadeConvBlock(base * 8, base * 4)

        self.up1 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec1 = ArcadeConvBlock(base * 4, base * 2)

        self.up0 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec0 = ArcadeConvBlock(base * 2, base)

        self.head = nn.Conv2d(base, out_channels, 1)

    def forward(self, x):
        x0 = self.enc0(x)
        x1 = self.enc1(self.pool(x0))
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))

        bridge = self.bridge(self.pool(x3))

        x = self.dec3(torch.cat((self.up3(bridge), x3), dim=1))
        x = self.dec2(torch.cat((self.up2(x), x2), dim=1))
        x = self.dec1(torch.cat((self.up1(x), x1), dim=1))
        x = self.dec0(torch.cat((self.up0(x), x0), dim=1))

        return self.head(x)
