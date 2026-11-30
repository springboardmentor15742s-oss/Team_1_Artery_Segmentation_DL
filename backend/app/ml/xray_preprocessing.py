"""X-ray angiography preprocessing and post-processing.

Separate from CT/HU preprocessing. Compatible with the ARCADE
grayscale U-Net checkpoints trained at 128x128 resolution.
"""


import numpy as np
import torch
from PIL import Image

DEFAULT_XRAY_SIZE = 128


def normalize_xray_frame(
    frame: np.ndarray,
) -> np.ndarray:
    """Normalize a grayscale angiography frame to float32 [0, 1].

    Supports uint8 images and numeric grayscale arrays.
    Does not apply CT Hounsfield Unit windowing.
    """
    arr = np.asarray(frame)

    if arr.ndim == 3:
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        elif arr.shape[-1] in (3, 4):
            arr = np.asarray(
                Image.fromarray(arr.astype(np.uint8)).convert("L")
            )
        else:
            raise ValueError(
                f"Unsupported X-ray frame shape: {arr.shape}"
            )

    if arr.ndim != 2:
        raise ValueError(
            f"Expected a 2D grayscale frame, got {arr.shape}"
        )

    arr = arr.astype(np.float32)

    if not np.all(np.isfinite(arr)):
        raise ValueError("X-ray frame contains NaN or infinite values.")

    min_value = float(arr.min())
    max_value = float(arr.max())

    if min_value < 0:
        raise ValueError(
            "X-ray pixel values must be non-negative."
        )

    if max_value <= 1.0:
        normalized = arr
    elif max_value <= 255.0:
        normalized = arr / 255.0
    else:
        # Scale higher-bit-depth grayscale images to [0, 1].
        if max_value == min_value:
            normalized = np.zeros_like(arr, dtype=np.float32)
        else:
            normalized = (
                (arr - min_value) / (max_value - min_value)
            )

    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def prepare_xray_tensor(
    frame: np.ndarray | Image.Image,
    target_size: int = DEFAULT_XRAY_SIZE,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Convert an angiography frame to [1, 1, H, W] model input."""
    if target_size < 32 or target_size % 16 != 0:
        raise ValueError(
            "target_size must be a multiple of 16 and at least 32."
        )

    if isinstance(frame, Image.Image):
        frame = np.asarray(frame.convert("L"))

    normalized = normalize_xray_frame(frame)
    original_shape = normalized.shape

    resized = Image.fromarray(normalized, mode="F").resize(
        (target_size, target_size),
        Image.Resampling.BILINEAR,
    )

    resized_arr = np.asarray(resized, dtype=np.float32)
    tensor = torch.from_numpy(resized_arr[None, None].copy())

    return tensor, original_shape


def postprocess_xray_prediction(
    logits: torch.Tensor,
    original_shape: tuple[int, int] | None = None,
    threshold: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Convert X-ray segmentation logits into probabilities and masks."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[1] != 1:
        raise ValueError(
            f"Expected logits shaped [1, 1, H, W], got {tuple(logits.shape)}"
        )

    with torch.inference_mode():
        probabilities = torch.sigmoid(logits)[0, 0].cpu().numpy()

    probabilities = probabilities.astype(np.float32)
    mask = (probabilities >= threshold).astype(np.uint8) * 255

    probability_native = None
    mask_native = None

    if original_shape is not None and original_shape != probabilities.shape:
        probability_image = Image.fromarray(
            probabilities, mode="F"
        )
        resized = probability_image.resize(
            (original_shape[1], original_shape[0]),
            Image.Resampling.BILINEAR,
        )
        probability_native = np.asarray(
            resized, dtype=np.float32
        )
        mask_native = (
            probability_native >= threshold
        ).astype(np.uint8) * 255

    return probabilities, mask, probability_native, mask_native
