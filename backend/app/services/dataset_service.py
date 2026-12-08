import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from app.core.config import settings


class DatasetError(RuntimeError):
    pass


DATASETS = {
    "arcade_syntax": ("syntax", "Syntax"),
    "arcade_stenosis": ("stenosis", "Stenosis"),
}
SPLITS = ("train", "val", "test")
QUALITY_WARNINGS = (
    "Split provenance is unverified.",
    "Three stenosis training images have no annotation records: 218.png, 738.png, and 888.png.",
    "stenosis/train/images/218.png and stenosis/val/images/58.png are known duplicate content.",
    "Syntax and stenosis test splits contain known identical image content overlap.",
)


@dataclass(frozen=True)
class DatasetRef:
    dataset_id: str
    task_dir: str
    display_name: str


def dataset_ref(dataset_id: str) -> DatasetRef:
    try:
        task_dir, display_name = DATASETS[dataset_id]
    except KeyError as exc:
        raise DatasetError("Unknown dataset") from exc
    return DatasetRef(dataset_id, task_dir, display_name)


def dataset_root() -> Path:
    configured = Path(settings.ARCADE_DATA_ROOT)
    root = configured if configured.is_absolute() else Path(__file__).resolve().parents[3] / configured
    return root.resolve()


def _safe_file(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise DatasetError("Unsafe dataset path") from exc
    return candidate


def _load_split(ref: DatasetRef, split: str) -> tuple[Path, dict[str, Any]]:
    if split not in SPLITS:
        raise DatasetError("Invalid split")
    root = dataset_root() / ref.task_dir / split
    annotation_path = _safe_file(dataset_root(), f"{ref.task_dir}/{split}/annotations/{split}.json")
    if not annotation_path.is_file():
        raise DatasetError("Dataset annotation file is unavailable")
    try:
        with annotation_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError("Dataset annotation metadata is invalid") from exc
    if not isinstance(payload, dict):
        raise DatasetError("Dataset annotation metadata is invalid")
    return root, payload


def _categories(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [category for category in payload.get("categories", []) if isinstance(category, dict)]


def _sample(
    ref: DatasetRef,
    split: str,
    image: dict[str, Any],
    annotations: list[dict[str, Any]],
    categories: list[dict[str, Any]],
) -> dict[str, Any]:
    file_name = image.get("file_name")
    if not isinstance(file_name, str) or Path(file_name).name != file_name:
        file_name = ""
    image_path = _safe_file(dataset_root(), f"{ref.task_dir}/{split}/images/{file_name}") if file_name else None
    image_id = image.get("id")
    matching = [a for a in annotations if a.get("image_id") == image_id]
    category_map = {c.get("id"): c for c in categories}
    category_values = [category_map[a.get("category_id")] for a in matching if a.get("category_id") in category_map]
    sample_id = f"{split}::{file_name}"
    return {
        "sample_id": sample_id,
        "dataset_id": ref.dataset_id,
        "task": ref.display_name.lower(),
        "split": split,
        "file_name": file_name,
        "image_id": image_id,
        "width": image.get("width"),
        "height": image.get("height"),
        "image_format": Path(file_name).suffix.lower().lstrip(".") if file_name else None,
        "annotation_count": len(matching),
        "has_annotations": bool(matching),
        "annotation_file_available": image_path is not None and image_path.is_file(),
        "categories": category_values,
        "annotations": matching,
    }


def samples(
    dataset_id: str,
    *,
    split: str | None = None,
    search: str | None = None,
    page: int = 1,
    page_size: int = 25,
) -> dict[str, Any]:
    ref = dataset_ref(dataset_id)
    selected = [split] if split else list(SPLITS)
    all_samples: list[dict[str, Any]] = []
    for current_split in selected:
        _, payload = _load_split(ref, current_split)
        images = payload.get("images", [])
        annotations = [item for item in payload.get("annotations", []) if isinstance(item, dict)]
        categories = _categories(payload)
        all_samples.extend(
            _sample(ref, current_split, image, annotations, categories)
            for image in images
            if isinstance(image, dict)
        )
    if search:
        needle = search.lower()
        all_samples = [
            item
            for item in all_samples
            if needle in item["file_name"].lower() or needle in item["sample_id"].lower()
        ]
    total = len(all_samples)
    start = (page - 1) * page_size
    items = [
        {key: value for key, value in item.items() if key != "annotations"}
        for item in all_samples[start : start + page_size]
    ]
    return {"items": items, "total": total, "page": page, "page_size": page_size}


def sample_detail(dataset_id: str, sample_id: str) -> dict[str, Any]:
    if "::" not in sample_id:
        raise DatasetError("Invalid sample identifier")
    split, file_name = sample_id.split("::", 1)
    if not file_name or Path(file_name).name != file_name:
        raise DatasetError("Invalid sample identifier")
    result = samples(dataset_id, split=split, page=1, page_size=10000)
    for item in result["items"]:
        if item["sample_id"] == sample_id:
            ref = dataset_ref(dataset_id)
            _, payload = _load_split(ref, split)
            annotations = [row for row in payload.get("annotations", []) if row.get("image_id") == item["image_id"]]
            item["annotations"] = annotations
            item["categories"] = _categories(payload)
            return item
    raise DatasetError("Sample not found")


def summaries() -> list[dict[str, Any]]:
    output = []
    for dataset_id in DATASETS:
        ref = dataset_ref(dataset_id)
        rows = samples(dataset_id, page=1, page_size=10000)["items"]
        output.append({
            "dataset_id": dataset_id,
            "task": ref.display_name.lower(),
            "display_name": f"ARCADE {ref.display_name}",
            "splits": list(SPLITS),
            "image_count": len(rows),
            "annotation_count": sum(row["annotation_count"] for row in rows),
            "annotation_file_count": len(SPLITS),
            "dimensions": {"width": 512, "height": 512},
            "quality_warnings": list(QUALITY_WARNINGS),
        })
    return output


def summary(dataset_id: str) -> dict[str, Any]:
    return next(item for item in summaries() if item["dataset_id"] == dataset_id)


def _open_sample_image(dataset_id: str, sample_id: str) -> Image.Image:
    item = sample_detail(dataset_id, sample_id)
    ref = dataset_ref(dataset_id)
    path = _safe_file(dataset_root(), f"{ref.task_dir}/{item['split']}/images/{item['file_name']}")
    if not path.is_file():
        raise DatasetError("Dataset image is unavailable")
    try:
        with Image.open(path) as source:
            return source.convert("RGB")
    except (OSError, ValueError) as exc:
        raise DatasetError("Dataset image is unreadable") from exc


def image_preview(dataset_id: str, sample_id: str) -> bytes:
    image = _open_sample_image(dataset_id, sample_id)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def annotation_preview(dataset_id: str, sample_id: str) -> bytes:
    detail = sample_detail(dataset_id, sample_id)
    image = _open_sample_image(dataset_id, sample_id).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for annotation in detail.get("annotations", []):
        segmentation = annotation.get("segmentation", [])
        for polygon in segmentation if isinstance(segmentation, list) else []:
            if not isinstance(polygon, list) or len(polygon) < 6:
                continue
            try:
                points = [
                    (float(polygon[index]), float(polygon[index + 1]))
                    for index in range(0, len(polygon) - 1, 2)
                ]
            except (TypeError, ValueError):
                continue
            draw.polygon(points, fill=(30, 180, 255, 85), outline=(30, 180, 255, 255))
    image = Image.alpha_composite(image, layer).convert("RGB")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()
