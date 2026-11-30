"""Model checkpoint loading and single-image inference."""

from pathlib import Path
from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError


def load_model_checkpoint(checkpoint_path: str | Path, device_name: str = "auto"):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Segmentation checkpoint not found: {checkpoint_path}")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed. Install backend requirements before inference."
        ) from exc

    from app.segmentation.models import build_model

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_name == "auto"
        else torch.device(device_name)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested, but no CUDA-enabled device is available.")
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint must contain a model_state_dict.")
    model_name = checkpoint.get("model_name", "unet")
    base_channels = int(checkpoint.get("base_channels", 32))
    image_size = int(checkpoint.get("image_size", 512))
    model = build_model(model_name, base_channels=base_channels)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, device, image_size, checkpoint


def decode_image(image_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
    try:
        with Image.open(BytesIO(image_bytes)) as source:
            original = source.convert("RGB")
            grayscale = np.asarray(source.convert("L"), dtype=np.uint8)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Uploaded content is not a supported image: {exc}") from exc
    return grayscale, original


def predict_mask(
    model,
    device,
    image: np.ndarray,
    image_size: int,
    threshold: float = 0.5,
) -> np.ndarray:
    import cv2
    import torch

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")
    resized = cv2.resize(
        image, (image_size, image_size), interpolation=cv2.INTER_AREA
    ).astype(np.float32) / 255.0
    tensor = torch.from_numpy(resized[None, None, ...]).to(device)
    with torch.inference_mode():
        probabilities = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
    binary = (probabilities >= threshold).astype(np.uint8)
    restored = cv2.resize(
        binary, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
    )
    return (restored > 0).astype(np.uint8) * 255
