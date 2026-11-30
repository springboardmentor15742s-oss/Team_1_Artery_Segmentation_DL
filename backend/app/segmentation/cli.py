"""Command-line entry points for training and mask generation."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from app.segmentation.dataset import ArterySegmentationDataset
from app.segmentation.inference import (
    decode_image,
    load_model_checkpoint,
    predict_mask,
)
from app.segmentation.metrics import dice_iou
from app.segmentation.postprocessing import analyze_vessel_mask, postprocess_mask


def _train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train an artery segmentation model.")
    parser.add_argument("--train-images", required=True)
    parser.add_argument("--train-annotations", required=True, help="COCO JSON file or paired-mask directory")
    parser.add_argument("--train-category-ids", help="Comma-separated artery category IDs for multi-category COCO JSON")
    parser.add_argument("--validation-images", required=True)
    parser.add_argument("--validation-annotations", required=True, help="COCO JSON file or paired-mask directory")
    parser.add_argument("--validation-category-ids", help="Comma-separated artery category IDs for multi-category COCO JSON")
    parser.add_argument("--model", choices=("unet", "attention_unet"), default="unet")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, or a PyTorch device such as cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default="models/unet_best.pth")
    parser.add_argument("--history", default="models/training_history.json")
    return parser


def _assert_not_test_split(path: str, label: str) -> None:
    parts = (part.lower() for part in Path(path).parts[-2:])
    if any(
        re.search(r"(?:^|[_\-.])(test|testing|testset)(?:[_\-.]|$)", part)
        for part in parts
    ):
        raise ValueError(f"{label} must not point to the test split: {path}")


def _parse_category_ids(value: str | None) -> set[int] | None:
    if value is None:
        return None
    try:
        category_ids = {int(part.strip()) for part in value.split(",") if part.strip()}
    except ValueError as exc:
        raise ValueError("Category IDs must be comma-separated integers.") from exc
    if not category_ids:
        raise ValueError("Provide at least one COCO category ID.")
    return category_ids


def train_command(argv: list[str] | None = None) -> None:
    args = _train_parser().parse_args(argv)
    for label, path in (
        ("training images", args.train_images),
        ("training annotations", args.train_annotations),
        ("validation images", args.validation_images),
        ("validation annotations", args.validation_annotations),
    ):
        _assert_not_test_split(path, label)
    train_data = ArterySegmentationDataset(
        args.train_images,
        args.train_annotations,
        args.image_size,
        augment=True,
        category_ids=_parse_category_ids(args.train_category_ids),
    )
    validation_data = ArterySegmentationDataset(
        args.validation_images,
        args.validation_annotations,
        args.image_size,
        category_ids=_parse_category_ids(args.validation_category_ids),
    )
    training_paths = {
        sample[0].resolve() for sample in train_data.samples
    }
    validation_paths = {
        sample[0].resolve() for sample in validation_data.samples
    }
    overlapping_paths = training_paths & validation_paths
    if overlapping_paths:
        raise ValueError(
            "Training and validation splits contain the same image paths: "
            + ", ".join(map(str, sorted(overlapping_paths)))
        )
    train_model_kwargs = {
        "train_dataset": train_data,
        "validation_dataset": validation_data,
        "output_checkpoint": args.checkpoint,
        "history_path": args.history,
        "model_name": args.model,
        "image_size": args.image_size,
        "base_channels": args.base_channels,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "epochs": args.epochs,
        "num_workers": args.num_workers,
        "device_name": args.device,
        "seed": args.seed,
    }
    from app.segmentation.training import train_model

    train_model(**train_model_kwargs)


def _overlay(image: Image.Image, mask: np.ndarray) -> Image.Image:
    base = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    selected = mask > 0
    base[selected] = (
        base[selected].astype(np.float32) * 0.5
        + np.array([255, 0, 0], dtype=np.float32) * 0.5
    ).astype(np.uint8)
    return Image.fromarray(base)


def predict_command(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate and post-process artery masks.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="An image file or directory of images")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--opening-size", type=int, default=1)
    parser.add_argument("--opening-iterations", type=int, default=1)
    parser.add_argument("--closing-size", type=int, default=1)
    parser.add_argument("--closing-iterations", type=int, default=1)
    parser.add_argument("--min-component-size", type=int, default=0)
    parser.add_argument("--max-hole-size", type=int, default=0)
    parser.add_argument("--ground-truth-dir", help="Optional paired masks for raw/processed Dice and IoU")
    args = parser.parse_args(argv)

    source = Path(args.input)
    if source.is_dir():
        images = sorted(
            path for path in source.iterdir()
            if path.is_file() and path.suffix.lower() in {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
        )
    elif source.is_file():
        images = [source]
    else:
        raise FileNotFoundError(f"Input image or directory does not exist: {source}")
    if not images:
        raise ValueError(f"No supported images found in {source}")
    model, device, image_size, _ = load_model_checkpoint(args.checkpoint, args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluation = []
    for path in images:
        image_bytes = path.read_bytes()
        grayscale, original = decode_image(image_bytes)
        raw = predict_mask(model, device, grayscale, image_size, args.threshold)
        processed = postprocess_mask(
            raw,
            opening_size=args.opening_size,
            opening_iterations=args.opening_iterations,
            closing_size=args.closing_size,
            closing_iterations=args.closing_iterations,
            min_component_size=args.min_component_size,
            max_hole_size=args.max_hole_size,
        )
        analysis = analyze_vessel_mask(processed, min_component_size=0)
        processed = analysis["cleaned_mask"]
        stem = path.stem
        Image.fromarray(raw).save(output_dir / f"{stem}_raw.png")
        Image.fromarray(processed).save(output_dir / f"{stem}_processed.png")
        Image.fromarray(analysis["centerline"]).save(
            output_dir / f"{stem}_skeleton.png"
        )
        Image.fromarray(analysis["centerline_overlay"]).save(
            output_dir / f"{stem}_centerline_overlay.png"
        )
        Image.fromarray(analysis["diameter_visualization"]).save(
            output_dir / f"{stem}_diameter_visualization.png"
        )
        _overlay(original, processed).save(output_dir / f"{stem}_overlay.png")
        (output_dir / f"{stem}_measurements.json").write_text(
            json.dumps(analysis["report"], indent=2), encoding="utf-8"
        )

        if args.ground_truth_dir:
            ground_truth_path = next(
                (
                    path for path in Path(args.ground_truth_dir).iterdir()
                    if path.is_file() and path.stem == stem
                    and path.suffix.lower() in {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
                ),
                None,
            )
            if ground_truth_path is None:
                raise FileNotFoundError(
                    f"No ground-truth mask matching {stem!r} in {args.ground_truth_dir}"
                )
            with Image.open(ground_truth_path) as source_mask:
                target = np.asarray(source_mask.convert("L"), dtype=np.uint8)
            if target.shape != raw.shape:
                raise ValueError(
                    f"Ground-truth dimensions for {stem} do not match prediction: "
                    f"{target.shape} vs {raw.shape}."
                )
            scores = {
                "image": path.name,
                "raw": dice_iou(raw, target),
                "processed": dice_iou(processed, target),
            }
            evaluation.append(scores)
            print(json.dumps(scores))
    if evaluation:
        (output_dir / "evaluation.json").write_text(
            json.dumps(evaluation, indent=2), encoding="utf-8"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Artery segmentation tools.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("train", add_help=False)
    subparsers.add_parser("predict", add_help=False)
    args, remaining = parser.parse_known_args(argv)
    if args.command == "train":
        train_command(remaining)
    else:
        predict_command(remaining)


if __name__ == "__main__":
    main()
