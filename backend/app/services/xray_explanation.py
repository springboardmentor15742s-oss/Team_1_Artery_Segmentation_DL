"""Persistence and retrieval helpers for case-linked X-ray explanations."""
from __future__ import annotations

import hashlib
import io
import math
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as PILImage
from sqlalchemy.orm import Session

from app.models.models import Case, Image, User, XRayExplanation, utcnow
from app.services import storage


def _case_image_root(image: Image) -> Path:
    root = storage.image_dir(image.case_id, image.storage_key).resolve()
    original = Path(image.original_path).resolve(strict=True)
    try:
        original.relative_to(root)
    except ValueError as exc:
        raise ValueError("Stored X-ray image is outside its case storage directory") from exc
    return root


def source_sha256(image: Image) -> str:
    path = Path(image.original_path).resolve(strict=True)
    _case_image_root(image)
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_stored_xray(image: Image) -> PILImage.Image:
    path = Path(image.original_path).resolve(strict=True)
    _case_image_root(image)
    with PILImage.open(path) as decoded:
        decoded.load()
        grayscale = decoded.convert("L")
    if min(grayscale.size) < 8:
        raise ValueError("Stored X-ray image is too small for explanation")
    return grayscale


def _png_bytes(array: np.ndarray, *, heatmap: bool = False) -> bytes:
    values = np.asarray(array)
    if values.ndim == 2 and heatmap:
        values = np.clip(values * 255.0, 0, 255)
    values = np.asarray(values, dtype=np.uint8)
    buffer = io.BytesIO()
    PILImage.fromarray(values, mode="RGB" if values.ndim == 3 else "L").save(buffer, format="PNG")
    return buffer.getvalue()


def _json_safe(value: Any) -> Any:
    """Recursively convert metadata to values accepted by ``json.dumps``."""
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, dict):
        return {_json_safe_key(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _json_safe_key(value: Any) -> Any:
    """Return a JSON-compatible dictionary key without changing normal keys."""
    safe_key = _json_safe(value)
    if safe_key is None or isinstance(safe_key, (str, int, float, bool)):
        return safe_key
    return str(safe_key)


def _artifact_path(folder: Path, name: str) -> Path:
    path = (folder / name).resolve()
    path.relative_to(folder.resolve())
    return path


def save_explanation(
    db: Session,
    case: Case,
    image: Image,
    user: User,
    result: dict[str, Any],
) -> XRayExplanation:
    """Atomically replace the current explanation for one case image.

    Grad-CAM is required. Geometry is optional and is persisted explicitly as
    unavailable when its downstream analysis fails.
    """
    if case.id != image.case_id:
        raise ValueError("X-ray image does not belong to the requested case")
    root = _case_image_root(image)
    source_fingerprint = source_sha256(image)
    stage = root / f".xai-staging-{uuid.uuid4().hex}"
    final = root / f"xai-{uuid.uuid4().hex}"
    old_paths: list[Path] = []
    try:
        heatmap = result.get("heatmap_native")
        overlay = result.get("overlay_native")
        if heatmap is None or overlay is None:
            raise ValueError("Grad-CAM result is missing required visualizations")

        stage.mkdir(parents=True)
        _artifact_path(stage, "gradcam_heatmap.png").write_bytes(_png_bytes(heatmap, heatmap=True))
        _artifact_path(stage, "gradcam_overlay.png").write_bytes(_png_bytes(overlay))

        geometry_status = str(result.get("geometry_status", "unavailable"))
        geometry_error = result.get("geometry_error")
        geometry = result.get("geometry") if geometry_status == "success" else None
        geometry_paths: dict[str, str | None] = {
            "centerline_overlay_path": None,
            "candidate_heatmap_path": None,
            "candidate_localization_path": None,
        }
        if geometry is not None:
            try:
                for key, filename in (
                    ("centerline_overlay_rgb", "centerline_overlay.png"),
                    ("candidate_heatmap_rgb", "candidate_heatmap.png"),
                    ("candidate_localization_rgb", "candidate_localization.png"),
                ):
                    if geometry.get(key) is None:
                        raise ValueError(f"Geometry result is missing {key}")
                    target = _artifact_path(stage, filename)
                    target.write_bytes(_png_bytes(geometry[key]))
                    geometry_paths[f"{key.removesuffix('_rgb')}_path"] = str(target)
            except (KeyError, TypeError, ValueError) as exc:
                geometry_status = "unavailable"
                geometry_error = f"Incomplete geometry result: {exc}"
                geometry = None
                geometry_paths = {
                    "centerline_overlay_path": None,
                    "candidate_heatmap_path": None,
                    "candidate_localization_path": None,
                }

        stage.rename(final)
        paths = {
            "heatmap_path": str(_artifact_path(final, "gradcam_heatmap.png")),
            "overlay_path": str(_artifact_path(final, "gradcam_overlay.png")),
            **{
                key: (str(_artifact_path(final, Path(value).name)) if value else None)
                for key, value in geometry_paths.items()
            },
        }
        existing = db.query(XRayExplanation).filter_by(case_id=case.id, image_id=image.id).one_or_none()
        if existing:
            old_paths = [Path(value) for value in (
                existing.heatmap_path,
                existing.overlay_path,
                existing.centerline_overlay_path,
                existing.candidate_heatmap_path,
                existing.candidate_localization_path,
            ) if value]
            row = existing
        else:
            row = XRayExplanation(case_id=case.id, image_id=image.id, created_by=user.id)
            db.add(row)

        orig_h, orig_w = result["input_dimensions"]["original_shape"]
        row.status = "success"
        row.method = str(result["method"])
        row.model_name = str(result["model_name"])
        row.model_architecture = str(result["model_architecture"])
        row.target_layer = str(result["target_layer"])
        row.target_type = str(result["target_type"])
        row.target_description = str(result["target_description"])
        row.normalization = str(result["normalization"])
        row.original_dimensions = {"height": int(orig_h), "width": int(orig_w)}
        row.model_input_shape = [int(item) for item in result["input_dimensions"]["model_shape"]]
        row.explanation_duration_ms = float(result["explanation_duration_ms"])
        row.heatmap_path = paths["heatmap_path"]
        row.overlay_path = paths["overlay_path"]
        row.centerline_overlay_path = paths["centerline_overlay_path"]
        row.candidate_heatmap_path = paths["candidate_heatmap_path"]
        row.candidate_localization_path = paths["candidate_localization_path"]
        row.geometry_status = geometry_status
        row.geometry_error = str(geometry_error) if geometry_error else None
        row.geometry_metadata = _json_safe(geometry) if geometry is not None else None
        row.disclaimer = (
            "This persisted explanation is a research visualization, not a diagnosis "
            "or calibrated physical measurement."
        )
        row.source_sha256 = source_fingerprint
        row.created_by = user.id
        row.created_at = utcnow()
        db.flush()
        db.commit()
        for old_path in old_paths:
            if old_path.parent.name.startswith("xai-") and old_path.parent != final:
                shutil.rmtree(old_path.parent, ignore_errors=True)
        db.refresh(row)
        return row
    except Exception:
        db.rollback()
        shutil.rmtree(stage, ignore_errors=True)
        shutil.rmtree(final, ignore_errors=True)
        raise


def _read_base64(path_value: str | None, image: Image) -> str | None:
    if not path_value:
        return None
    path = Path(path_value).resolve(strict=True)
    try:
        path.relative_to(_case_image_root(image))
    except ValueError as exc:
        raise FileNotFoundError("Saved visualization is outside case storage") from exc
    raw = path.read_bytes()
    import base64
    return base64.b64encode(raw).decode("ascii")


def to_response(row: XRayExplanation, image: Image, *, current_source_sha256: str | None = None) -> dict[str, Any]:
    """Convert a persisted row to the existing API response shape."""
    if current_source_sha256 is not None and row.source_sha256 != current_source_sha256:
        raise ValueError("Saved X-ray explanation is stale because the source image changed")
    try:
        heatmap = _read_base64(row.heatmap_path, image)
        overlay = _read_base64(row.overlay_path, image)
    except (FileNotFoundError, OSError) as exc:
        raise FileNotFoundError("Saved Grad-CAM visualization is unavailable") from exc
    if heatmap is None or overlay is None:
        raise FileNotFoundError("Saved Grad-CAM visualization is unavailable")

    geometry_status = row.geometry_status
    geometry_error = row.geometry_error
    geometry = row.geometry_metadata
    centerline = candidate_heatmap = candidate_localization = None
    if geometry_status == "success":
        try:
            centerline = _read_base64(row.centerline_overlay_path, image)
            candidate_heatmap = _read_base64(row.candidate_heatmap_path, image)
            candidate_localization = _read_base64(row.candidate_localization_path, image)
            if not all((centerline, candidate_heatmap, candidate_localization, geometry)):
                raise FileNotFoundError("Saved geometry visualization is incomplete")
        except (FileNotFoundError, OSError, TypeError):
            geometry_status = "unavailable"
            geometry_error = "Saved geometry visualization is incomplete"
            geometry = None

    return {
        "modality": "xray",
        "method": row.method,
        "model_name": row.model_name,
        "model_architecture": row.model_architecture,
        "target_layer": row.target_layer,
        "target_type": row.target_type,
        "target_description": row.target_description,
        "normalization": row.normalization,
        "original_dimensions": row.original_dimensions,
        "model_input_shape": row.model_input_shape,
        "explanation_duration_ms": row.explanation_duration_ms,
        "heatmap_png_base64": heatmap,
        "overlay_png_base64": overlay,
        "geometry_status": geometry_status,
        "geometry_error": geometry_error,
        "centerline_overlay_png_base64": centerline,
        "candidate_heatmap_png_base64": candidate_heatmap,
        "candidate_localization_png_base64": candidate_localization,
        "geometry": geometry,
        "disclaimer": row.disclaimer,
        "explanation_id": row.id,
        "case_id": row.case_id,
        "image_id": row.image_id,
        "created_at": row.created_at,
        "persisted": True,
    }
