"""PyTorch U-Net model definitions."""

from math import gcd

import torch
from torch import nn
from torch.nn import functional as F


def _groups(channels: int) -> int:
    return gcd(channels, 8)


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.layers(value)


class AttentionGate(nn.Module):
    def __init__(self, skip_channels: int, gate_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.skip_projection = nn.Conv2d(skip_channels, hidden_channels, 1, bias=False)
        self.gate_projection = nn.Conv2d(gate_channels, hidden_channels, 1, bias=False)
        self.attention = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        gate = F.interpolate(gate, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        coefficient = self.attention(
            self.skip_projection(skip) + self.gate_projection(gate)
        )
        return skip * coefficient


class UNet(nn.Module):
    """Four-level U-Net that returns one-channel, unnormalized logits."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 32):
        super().__init__()
        channels = [base_channels * (2**level) for level in range(5)]
        self.encoders = nn.ModuleList(
            DoubleConv(in_channels if level == 0 else channels[level - 1], channels[level])
            for level in range(4)
        )
        self.bottleneck = DoubleConv(channels[3], channels[4])
        self.decoders = nn.ModuleList(
            DoubleConv(channels[level + 1] + channels[level], channels[level])
            for level in reversed(range(4))
        )
        self.output = nn.Conv2d(channels[0], out_channels, kernel_size=1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        skips = []
        for encoder in self.encoders:
            value = encoder(value)
            skips.append(value)
            value = self.pool(value)
        value = self.bottleneck(value)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            value = F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            value = decoder(torch.cat((skip, value), dim=1))
        return self.output(value)


class AttentionUNet(nn.Module):
    """U-Net with attention gates on the encoder skip connections."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 32):
        super().__init__()
        channels = [base_channels * (2**level) for level in range(5)]
        self.encoders = nn.ModuleList(
            DoubleConv(in_channels if level == 0 else channels[level - 1], channels[level])
            for level in range(4)
        )
        self.bottleneck = DoubleConv(channels[3], channels[4])
        self.gates = nn.ModuleList(
            AttentionGate(channels[level], channels[level + 1], channels[level] // 2)
            for level in reversed(range(4))
        )
        self.decoders = nn.ModuleList(
            DoubleConv(channels[level + 1] + channels[level], channels[level])
            for level in reversed(range(4))
        )
        self.output = nn.Conv2d(channels[0], out_channels, kernel_size=1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        skips = []
        for encoder in self.encoders:
            value = encoder(value)
            skips.append(value)
            value = self.pool(value)
        value = self.bottleneck(value)
        for gate, decoder, skip in zip(
            self.gates, self.decoders, reversed(skips)
        ):
            attended = gate(skip, value)
            value = F.interpolate(
                value, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            value = decoder(torch.cat((attended, value), dim=1))
        return self.output(value)


def build_model(name: str, base_channels: int = 32) -> nn.Module:
    models = {"unet": UNet, "attention_unet": AttentionUNet}
    try:
        model_type = models[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown model {name!r}; choose one of: {', '.join(models)}."
        ) from exc
    return model_type(base_channels=base_channels)
