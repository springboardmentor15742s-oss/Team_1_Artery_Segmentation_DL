"""Binary segmentation metrics."""

import numpy as np


def dice_iou(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    prediction = np.asarray(prediction) > 0
    target = np.asarray(target) > 0
    if prediction.shape != target.shape:
        raise ValueError(f"Mask dimensions differ: {prediction.shape} vs {target.shape}.")
    intersection = int(np.logical_and(prediction, target).sum())
    predicted = int(prediction.sum())
    actual = int(target.sum())
    dice_denominator = predicted + actual
    union = predicted + actual - intersection
    return {
        "dice": 1.0 if dice_denominator == 0 else 2 * intersection / dice_denominator,
        "iou": 1.0 if union == 0 else intersection / union,
    }
