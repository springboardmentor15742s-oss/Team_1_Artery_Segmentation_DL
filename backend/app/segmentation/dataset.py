"""Dataset loading and annotation conversion for artery segmentation."""

import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def _image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {directory}")
    files = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise ValueError(f"No supported images found in {directory}")
    return files


def _decode_uncompressed_rle(segmentation: dict[str, Any]) -> np.ndarray:
    size = segmentation.get("size")
    counts = segmentation.get("counts")
    if not isinstance(size, list) or len(size) != 2 or not isinstance(counts, list):
        raise ValueError(
            "Only COCO polygon and uncompressed-RLE annotations are supported; "
            "compressed RLE requires pycocotools."
        )
    height, width = (int(size[0]), int(size[1]))
    if height <= 0 or width <= 0:
        raise ValueError("COCO RLE dimensions must be positive.")

    flat = np.zeros(height * width, dtype=np.uint8)
    offset = 0
    foreground = False
    for run in counts:
        run_length = int(run)
        if run_length < 0 or offset + run_length > flat.size:
            raise ValueError("Invalid run length in COCO RLE annotation.")
        if foreground:
            flat[offset:offset + run_length] = 1
        offset += run_length
        foreground = not foreground
    if offset != flat.size:
        raise ValueError("COCO RLE counts do not match the declared dimensions.")
    return flat.reshape((height, width), order="F")


def annotation_to_mask(
    segmentation: Any,
    height: int,
    width: int,
    annotation_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Convert a COCO polygon or uncompressed RLE segmentation to a binary mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if isinstance(segmentation, dict):
        decoded = _decode_uncompressed_rle(segmentation)
        mask_height, mask_width = decoded.shape
        if (mask_height, mask_width) != (height, width):
            decoded = cv2.resize(
                decoded, (width, height), interpolation=cv2.INTER_NEAREST
            )
        return (decoded > 0).astype(np.uint8)

    if not isinstance(segmentation, list):
        raise ValueError(f"Unsupported COCO segmentation value: {type(segmentation).__name__}")
    source_height, source_width = annotation_size or (height, width)
    scale_x = width / source_width
    scale_y = height / source_height
    for polygon in segmentation:
        points = np.asarray(polygon, dtype=np.float64)
        if points.ndim != 1 or points.size < 6 or points.size % 2:
            raise ValueError("Each COCO polygon must contain at least 3 (x, y) points.")
        points = points.reshape(-1, 2)
        points[:, 0] *= scale_x
        points[:, 1] *= scale_y
        cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], color=1)
    return mask


def _coco_samples(
    image_dir: Path,
    annotation_file: Path,
    category_ids: set[int] | None = None,
) -> list[tuple[Path, np.ndarray]]:
    try:
        with annotation_file.open("r", encoding="utf-8") as source:
            coco = json.load(source)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read COCO annotation file {annotation_file}: {exc}") from exc

    if not isinstance(coco, dict) or not isinstance(coco.get("images"), list):
        raise ValueError(f"{annotation_file} is not a COCO instances JSON file.")
    categories = coco.get("categories", [])
    available_category_ids = {
        int(category["id"]) for category in categories if "id" in category
    }
    if category_ids is None and len(available_category_ids) > 1:
        raise ValueError(
            "This COCO file contains multiple categories. Specify the artery category "
            "IDs explicitly instead of merging unrelated labels."
        )
    selected_category_ids = category_ids
    if selected_category_ids is None and available_category_ids:
        selected_category_ids = available_category_ids
    if selected_category_ids is not None and available_category_ids:
        unknown_ids = selected_category_ids - available_category_ids
        if unknown_ids:
            raise ValueError(
                f"Unknown COCO category ID(s): {', '.join(map(str, sorted(unknown_ids)))}."
            )
    image_files = _image_files(image_dir)
    by_name = {path.name: path for path in image_files}
    by_stem: dict[str, list[Path]] = {}
    for path in image_files:
        by_stem.setdefault(path.stem, []).append(path)

    declared_images: dict[int, dict[str, Any]] = {}
    resolved: dict[int, Path] = {}
    for record in coco["images"]:
        try:
            image_id = int(record["id"])
            filename = Path(record["file_name"]).name
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Each COCO image entry needs an integer id and file_name.") from exc
        candidate = by_name.get(filename)
        if candidate is None:
            matches = by_stem.get(Path(filename).stem, [])
            if len(matches) == 1:
                candidate = matches[0]
        if candidate is None:
            raise ValueError(f"COCO image {filename!r} is not present in {image_dir}.")
        if image_id in declared_images:
            raise ValueError(f"Duplicate COCO image id: {image_id}")
        declared_images[image_id] = record
        resolved[image_id] = candidate

    annotations_by_image: dict[int, list[dict[str, Any]]] = {
        image_id: [] for image_id in declared_images
    }
    annotations = coco.get("annotations", [])
    if not isinstance(annotations, list):
        raise ValueError("COCO 'annotations' must be a list.")
    for annotation in annotations:
        if selected_category_ids is not None:
            try:
                annotation_category_id = int(annotation["category_id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("COCO annotations need category_id when categories are selected.") from exc
            if annotation_category_id not in selected_category_ids:
                continue
        if annotation.get("iscrowd", 0):
            segmentation = annotation.get("segmentation")
            if isinstance(segmentation, dict) and isinstance(segmentation.get("counts"), str):
                raise ValueError(
                    "Compressed COCO RLE is not supported; convert it to polygons or "
                    "uncompressed RLE (or install/use pycocotools)."
                )
        image_id = int(annotation.get("image_id", -1))
        if image_id not in annotations_by_image:
            raise ValueError(f"COCO annotation refers to unknown image id {image_id}.")
        annotations_by_image[image_id].append(annotation)

    samples = []
    for image_id, record in declared_images.items():
        try:
            with Image.open(resolved[image_id]) as image:
                width, height = image.size
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(f"Could not read image {resolved[image_id]}: {exc}") from exc
        mask = np.zeros((height, width), dtype=np.uint8)
        declared_size = (int(record.get("height", height)), int(record.get("width", width)))
        for annotation in annotations_by_image[image_id]:
            if "segmentation" not in annotation:
                raise ValueError(f"COCO annotation for image id {image_id} has no segmentation.")
            mask |= annotation_to_mask(
                annotation["segmentation"], height, width, declared_size
            )
        samples.append((resolved[image_id], mask))
    if not samples:
        raise ValueError(f"No image annotations found in {annotation_file}.")
    return samples


def _paired_mask_samples(image_dir: Path, mask_dir: Path) -> list[tuple[Path, Path]]:
    image_files = _image_files(image_dir)
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"Mask directory does not exist: {mask_dir}")
    masks_by_stem: dict[str, list[Path]] = {}
    for path in mask_dir.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            masks_by_stem.setdefault(path.stem, []).append(path)

    samples = []
    for image_path in image_files:
        candidates = masks_by_stem.get(image_path.stem, [])
        if len(candidates) != 1:
            raise ValueError(
                f"Expected exactly one mask matching {image_path.name} in {mask_dir}; "
                f"found {len(candidates)}."
            )
        samples.append((image_path, candidates[0]))
    return samples


class ArterySegmentationDataset:
    """Map-style dataset returning normalized grayscale arrays and binary masks."""

    def __init__(
        self,
        image_dir: str | Path,
        annotations: str | Path,
        image_size: int = 512,
        augment: bool = False,
        category_ids: set[int] | None = None,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.annotations = Path(annotations)
        self.image_size = image_size
        self.augment = augment
        self.category_ids = category_ids
        if image_size < 16 or image_size % 16:
            raise ValueError("image_size must be at least 16 and divisible by 16.")
        if self.annotations.is_file():
            self.samples: list[Any] = _coco_samples(
                self.image_dir, self.annotations, self.category_ids
            )
            self.coco = True
        elif self.annotations.is_dir():
            self.samples = _paired_mask_samples(self.image_dir, self.annotations)
            self.coco = False
        else:
            raise FileNotFoundError(f"Annotation path does not exist: {self.annotations}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        image_path, mask_data = self.samples[index]
        try:
            with Image.open(image_path) as source:
                image = np.asarray(source.convert("L"), dtype=np.uint8)
            if self.coco:
                mask = mask_data
            else:
                with Image.open(mask_data) as source:
                    mask = np.asarray(source.convert("L"), dtype=np.uint8)
                if mask.shape != image.shape:
                    raise ValueError(
                        f"Image/mask dimensions differ for {image_path.name}: "
                        f"{image.shape} versus {mask.shape}."
                    )
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(f"Could not read sample {image_path}: {exc}") from exc

        image = cv2.resize(
            image, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA
        ).astype(np.float32) / 255.0
        mask = cv2.resize(
            mask.astype(np.uint8),
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_NEAREST,
        )
        mask = (mask > 0).astype(np.float32)

        if self.augment:
            if random.random() < 0.5:
                image, mask = np.fliplr(image), np.fliplr(mask)
            if random.random() < 0.5:
                image, mask = np.flipud(image), np.flipud(mask)
            turns = random.randrange(4)
            image, mask = np.rot90(image, turns), np.rot90(mask, turns)
        return np.ascontiguousarray(image[None, ...]), np.ascontiguousarray(mask[None, ...])
