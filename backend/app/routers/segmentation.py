"""Authenticated artery segmentation inference endpoint."""

import base64
import io
import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool
import numpy as np
from PIL import Image

from app.core.config import settings
from app.models.db_models import User
from app.routers.auth import get_current_user
from app.segmentation.inference import (
    decode_image,
    load_model_checkpoint,
    predict_mask,
)
from app.segmentation.postprocessing import (
    analyze_vessel_mask,
    decode_binary_mask,
    postprocess_mask,
    write_measurements_csv,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/segmentation", tags=["Segmentation"])
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "models" / "unet_best.pth"


@lru_cache(maxsize=2)
def _load_cached_model(checkpoint: str, device: str):
    return load_model_checkpoint(checkpoint, device)


def _png_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _save_analysis_outputs(analysis: dict, analysis_id: str) -> dict[str, str]:
    """Persist non-destructive analysis images and a JSON report."""
    relative_directory = Path("processed") / "vascular_analysis" / analysis_id
    output_directory = Path(settings.get_upload_path()).parent / relative_directory
    output_directory.mkdir(parents=True, exist_ok=True)

    filenames = {
        "cleaned_mask": "cleaned_mask.png",
        "centerline": "centerline.png",
        "centerline_overlay": "centerline_overlay.png",
        "diameter_visualization": "diameter_visualization.png",
    }
    for key, filename in filenames.items():
        Image.fromarray(analysis[key]).save(output_directory / filename)

    saved_outputs = {
        key: (relative_directory / filename).as_posix()
        for key, filename in filenames.items()
    }
    saved_outputs["measurements_csv"] = (
        relative_directory / "measurements.csv"
    ).as_posix()
    saved_outputs["measurements_json"] = (
        relative_directory / "measurements.json"
    ).as_posix()
    write_measurements_csv(analysis["report"], output_directory / "measurements.csv")
    report = {
        "analysis_id": analysis_id,
        **analysis["report"],
        "saved_outputs": saved_outputs,
    }
    (output_directory / "measurements.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return saved_outputs


def _predict(
    checkpoint: str,
    content: bytes,
    threshold: float,
    device: str,
    opening_size: int,
    closing_size: int,
    min_component_size: int,
    max_hole_size: int,
) -> dict:
    try:
        model, torch_device, image_size, _ = _load_cached_model(checkpoint, device)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Segmentation model is unavailable: {exc}",
        ) from exc
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        logger.exception("Could not load segmentation checkpoint %s", checkpoint)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Could not load segmentation model: {exc}",
        ) from exc

    try:
        grayscale, original = decode_image(content)
        raw = predict_mask(model, torch_device, grayscale, image_size, threshold)
        processed = postprocess_mask(
            raw,
            opening_size=opening_size,
            closing_size=closing_size,
            min_component_size=min_component_size,
            max_hole_size=max_hole_size,
        )
        analysis = analyze_vessel_mask(processed, min_component_size=0)
        saved_outputs = _save_analysis_outputs(analysis, uuid4().hex)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    except (ImportError, RuntimeError, OSError) as exc:
        logger.exception("Segmentation inference failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Segmentation inference failed: {exc}",
        ) from exc

    original_array = np.asarray(original, dtype=np.uint8).copy()
    selected = processed > 0
    original_array[selected] = (
        original_array[selected].astype(np.float32) * 0.5
        + np.array([255, 0, 0], dtype=np.float32) * 0.5
    ).astype(np.uint8)
    overlay = Image.fromarray(original_array)
    return {
        "message": "Segmentation completed. Prediction quality has not been validated.",
        "width": original.width,
        "height": original.height,
        "threshold": threshold,
        "raw_mask_png_base64": _png_base64(Image.fromarray(raw)),
        "processed_mask_png_base64": _png_base64(
            Image.fromarray(analysis["cleaned_mask"])
        ),
        "skeleton_png_base64": _png_base64(
            Image.fromarray(analysis["centerline"])
        ),
        "centerline_overlay_png_base64": _png_base64(
            Image.fromarray(analysis["centerline_overlay"])
        ),
        "diameter_visualization_png_base64": _png_base64(
            Image.fromarray(analysis["diameter_visualization"])
        ),
        "overlay_png_base64": _png_base64(overlay),
        "measurements": analysis["centerline_measurements"],
        "vessel_diameter": analysis["report"]["vessel_diameter"],
        "saved_outputs": saved_outputs,
    }


@router.post(
    "/predict",
    summary="Generate an artery mask, processed mask, and vessel skeleton",
)
async def predict_segmentation(
    file: UploadFile = File(..., description="An angiography image"),
    threshold: float = Form(0.5, ge=0.0, le=1.0),
    device: str = Form("auto"),
    opening_size: int = Form(1),
    closing_size: int = Form(1),
    min_component_size: int = Form(0),
    max_hole_size: int = Form(0),
    current_user: User = Depends(get_current_user),
):
    del current_user
    content = await file.read(settings.MAX_UPLOAD_SIZE_BYTES + 1)
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="The uploaded file is empty."
        )
    if len(content) > settings.MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="The uploaded image exceeds the configured upload limit.",
        )
    try:
        decode_image(content)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    checkpoint = os.getenv("SEGMENTATION_CHECKPOINT", str(DEFAULT_CHECKPOINT))
    return await run_in_threadpool(
        _predict,
        checkpoint,
        content,
        threshold,
        device,
        opening_size,
        closing_size,
        min_component_size,
        max_hole_size,
    )


@router.post(
    "/analyze-mask",
    summary="Extract a vessel centerline and estimate pixel-based diameters from a mask",
)
async def analyze_segmented_mask(
    file: UploadFile = File(..., description="An existing segmented artery mask"),
    min_component_size: int = Form(
        2,
        ge=0,
        description="Minimum component area in pixels; the default removes isolated single-pixel noise.",
    ),
    opening_size: int = Form(
        1,
        ge=1,
        description="Optional odd kernel size for morphological opening; 1 disables it to preserve thin vessels.",
    ),
    closing_size: int = Form(
        1,
        ge=1,
        description="Optional odd kernel size for morphological closing; 1 disables it.",
    ),
    current_user: User = Depends(get_current_user),
):
    del current_user
    content = await file.read(settings.MAX_UPLOAD_SIZE_BYTES + 1)
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded mask file is empty.",
        )
    if len(content) > settings.MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="The uploaded mask exceeds the configured upload limit.",
        )

    try:
        mask = decode_binary_mask(content)
        analysis = analyze_vessel_mask(
            mask,
            min_component_size=min_component_size,
            opening_size=opening_size,
            closing_size=closing_size,
        )
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not analyze the uploaded mask: {exc}",
        ) from exc

    analysis_id = uuid4().hex
    try:
        saved_outputs = _save_analysis_outputs(analysis, analysis_id)
    except OSError as exc:
        logger.exception("Could not save vessel analysis outputs")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not save analysis outputs: {exc}",
        ) from exc

    return {
        "message": "Mask analysis completed; measurements are approximate and not diagnostic.",
        "analysis_id": analysis_id,
        "measurements": analysis["report"],
        "saved_outputs": saved_outputs,
    }
