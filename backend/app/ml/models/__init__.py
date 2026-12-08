"""Model initialization module.

Provides a unified interface to build:
- Standard U-Net
- Attention U-Net
- ARCADE-compatible five-level U-Net
"""

try:
    from .arcade_unet import ArcadeUNet
    from .attention_unet import AttentionGate, AttentionUNet
    from .unet import ConvBlock, UNet
except ImportError:
    from models.arcade_unet import ArcadeUNet
    from models.attention_unet import AttentionGate, AttentionUNet
    from models.unet import ConvBlock, UNet


def build_model(
    name: str = "attention_unet",
    in_channels: int = 1,
    out_channels: int = 1,
    base: int = 16,
):
    name = name.lower().replace("-", "_")

    if name in ("unet", "standard_unet"):
        return UNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base=base,
        )

    elif name in ("attention_unet", "attentionunet", "att_unet"):
        return AttentionUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base=base,
        )

    elif name in ("arcade_unet", "arcade", "arcade_vessel", "arcade_stenosis"):
        return ArcadeUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base=base,
        )

    else:
        raise ValueError(
            f"Unknown model name: '{name}'. "
            "Available: ['attention_unet', 'unet', 'arcade_unet']"
        )


__all__ = [
    "build_model",
    "UNet",
    "AttentionUNet",
    "ArcadeUNet",
    "ConvBlock",
    "AttentionGate",
]
