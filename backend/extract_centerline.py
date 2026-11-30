"""Extract and save a centerline image from a binary artery mask."""

import argparse
import json
from pathlib import Path

from PIL import Image

from app.segmentation.postprocessing import (
    analyze_vessel_mask,
    decode_binary_mask,
    write_measurements_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract a centerline from a binary artery mask."
    )
    parser.add_argument("mask", type=Path, help="Path to a binary mask image")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output image path (defaults to <mask>_centerline.png)",
    )
    parser.add_argument(
        "--min-component-size",
        type=int,
        default=2,
        help="Minimum component area in pixels; use 0 to preserve every component.",
    )
    parser.add_argument(
        "--opening-size",
        type=int,
        default=1,
        help="Odd morphological opening kernel size; use 1 to preserve thin vessels.",
    )
    parser.add_argument(
        "--closing-size",
        type=int,
        default=1,
        help="Odd morphological closing kernel size; use 1 to disable closing.",
    )
    args = parser.parse_args()

    if not args.mask.is_file():
        raise FileNotFoundError(f"Mask image does not exist: {args.mask}")

    output_path = args.output or args.mask.with_name(
        f"{args.mask.stem}_centerline.png"
    )
    if args.mask.resolve() == output_path.resolve():
        raise ValueError("The output path must not overwrite the input mask.")

    mask = decode_binary_mask(args.mask.read_bytes())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    analysis = analyze_vessel_mask(
        mask,
        min_component_size=args.min_component_size,
        opening_size=args.opening_size,
        closing_size=args.closing_size,
    )
    output_stem = output_path.with_suffix("")
    outputs = {
        "centerline": output_path,
        "cleaned_mask": output_stem.with_name(f"{output_stem.name}_cleaned_mask.png"),
        "centerline_overlay": output_stem.with_name(
            f"{output_stem.name}_overlay.png"
        ),
        "diameter_visualization": output_stem.with_name(
            f"{output_stem.name}_diameter_visualization.png"
        ),
        "measurements_json": output_stem.with_name(
            f"{output_stem.name}_measurements.json"
        ),
        "measurements_csv": output_stem.with_name(
            f"{output_stem.name}_measurements.csv"
        ),
    }
    if any(args.mask.resolve() == path.resolve() for path in outputs.values()):
        raise ValueError("An output path must not overwrite the input mask.")

    Image.fromarray(analysis["centerline"]).save(outputs["centerline"])
    Image.fromarray(analysis["cleaned_mask"]).save(outputs["cleaned_mask"])
    Image.fromarray(analysis["centerline_overlay"]).save(
        outputs["centerline_overlay"]
    )
    Image.fromarray(analysis["diameter_visualization"]).save(
        outputs["diameter_visualization"]
    )
    outputs["measurements_json"].write_text(
        json.dumps(analysis["report"], indent=2), encoding="utf-8"
    )
    write_measurements_csv(analysis["report"], outputs["measurements_csv"])
    for label, path in outputs.items():
        print(f"Saved {label.replace('_', ' ')}: {path}")


if __name__ == "__main__":
    main()
