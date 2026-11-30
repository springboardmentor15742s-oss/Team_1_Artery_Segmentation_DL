"""Training and validation loops for U-Net artery segmentation."""

import json
import os
import random
from pathlib import Path

import numpy as np


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _dice_loss(logits, targets):
    import torch

    probabilities = torch.sigmoid(logits)
    intersection = (probabilities * targets).sum(dim=(1, 2, 3))
    denominator = probabilities.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return (1 - (2 * intersection + 1e-7) / (denominator + 1e-7)).mean()


def _run_epoch(model, loader, device, optimizer=None):
    import torch
    from torch.nn import BCEWithLogitsLoss

    training = optimizer is not None
    model.train(training)
    criterion = BCEWithLogitsLoss()
    total_loss = 0.0
    intersection = predicted_pixels = target_pixels = union = 0.0
    batches = 0
    context = torch.enable_grad if training else torch.inference_mode
    with context():
        for images, masks in loader:
            images = images.to(device, dtype=torch.float32)
            masks = masks.to(device, dtype=torch.float32)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks) + _dice_loss(logits, masks)
            if training:
                loss.backward()
                optimizer.step()

            predictions = torch.sigmoid(logits) >= 0.5
            targets = masks >= 0.5
            intersection += torch.logical_and(predictions, targets).sum().item()
            predicted_pixels += predictions.sum().item()
            target_pixels += targets.sum().item()
            union += torch.logical_or(predictions, targets).sum().item()
            total_loss += loss.item()
            batches += 1
    if batches == 0:
        raise ValueError("A training or validation loader produced no batches.")
    denominator = predicted_pixels + target_pixels
    return {
        "loss": total_loss / batches,
        "dice": 1.0 if denominator == 0 else 2 * intersection / denominator,
        "iou": 1.0 if union == 0 else intersection / union,
    }


def train_model(
    train_dataset,
    validation_dataset,
    output_checkpoint: str | Path,
    history_path: str | Path,
    model_name: str = "unet",
    image_size: int = 512,
    base_channels: int = 32,
    batch_size: int = 4,
    learning_rate: float = 1e-4,
    epochs: int = 50,
    num_workers: int = 0,
    device_name: str = "auto",
    seed: int = 42,
) -> list[dict]:
    import torch
    from torch.utils.data import DataLoader

    from app.segmentation.models import build_model

    if len(train_dataset) == 0 or len(validation_dataset) == 0:
        raise ValueError("Training and validation splits must both contain samples.")
    if batch_size < 1 or epochs < 1 or learning_rate <= 0 or num_workers < 0:
        raise ValueError("Batch size, epochs, learning rate, and worker count must be positive.")
    _seed_everything(seed)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_name == "auto"
        else torch.device(device_name)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested, but no CUDA-enabled device is available.")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    model = build_model(model_name, base_channels=base_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    checkpoint_path = Path(output_checkpoint)
    history_file = Path(history_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_file.parent.mkdir(parents=True, exist_ok=True)

    history = []
    best_dice = -1.0
    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(model, train_loader, device, optimizer)
        validation_metrics = _run_epoch(model, validation_loader, device)
        record = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(record)
        history_file.write_text(json.dumps(history, indent=2), encoding="utf-8")

        if validation_metrics["dice"] > best_dice:
            best_dice = validation_metrics["dice"]
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_name": model_name,
                "base_channels": base_channels,
                "image_size": image_size,
                "best_validation_dice": best_dice,
                "epoch": epoch,
            }
            temporary_path = checkpoint_path.with_name(
                f"{checkpoint_path.name}.tmp"
            )
            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, checkpoint_path)
        print(
            f"Epoch {epoch}/{epochs} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={validation_metrics['loss']:.4f} "
            f"val_dice={validation_metrics['dice']:.4f} "
            f"val_iou={validation_metrics['iou']:.4f}"
        )
    return history
