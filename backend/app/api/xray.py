"""X-ray Angiography (ARCADE) Analysis API Routes."""
import base64
import io
import logging
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from app.api.deps import writers
from app.core.config import settings
from app.models.models import User
from app.schemas.schemas import (
    XRayAnalysisOut,
    XRayExplainOut,
    XRayGeometryMetadata,
    XRayModelOutput,
)
from app.services.ai_engine import ai_engine
from app.services.stenosis_severity import analyze_stenosis_candidates

log = logging.getLogger("artery.api.xray")

router = APIRouter(prefix="/api/xray", tags=["xray"])

ALLOWED_XRAY_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
ALLOWED_XRAY_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/bmp",
    "image/tiff",
    "image/x-ms-bmp",
    "application/octet-stream",  # Allow generic binary upload when extension is valid
}


def _mask_to_png_base64(mask: np.ndarray) -> str:
    """Encode a 2D uint8 binary mask as a base64-encoded PNG string."""
    buf = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8), mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _array_to_png_base64(array: np.ndarray) -> str:
    """Encode a grayscale or RGB uint8 array as a base64 PNG."""
    buf = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _validate_and_decode_xray(file: UploadFile) -> Image.Image:
    """Validate uploaded X-ray angiography image and decode to grayscale PIL Image."""
    filename = file.filename or ""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_XRAY_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{ext or 'unknown'}'. "
                f"Allowed image formats: {', '.join(sorted(ALLOWED_XRAY_EXTENSIONS))}"
            ),
        )

    if file.content_type and file.content_type.lower() not in ALLOWED_XRAY_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{file.content_type}'. Expected an image file.",
        )

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    raw_bytes = file.file.read(max_bytes + 1)
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.MAX_UPLOAD_MB} MB limit.")

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
        grayscale = img.convert("L")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail="Invalid or corrupted image file; could not decode X-ray image.",
        ) from exc

    width, height = grayscale.size
    if min(width, height) < 8:
        raise HTTPException(
            status_code=422,
            detail=f"Image dimensions ({height}x{width}) are too small for segmentation (minimum 8x8).",
        )

    return grayscale


@router.post("/analyze", response_model=XRayAnalysisOut, status_code=200)
def analyze_xray(
    file: UploadFile = File(..., description="2D X-ray angiography image (.png, .jpg, .jpeg, .bmp, .tif, .tiff)"),
    threshold: float = Query(default=0.50, ge=0.0, le=1.0, description="Probability threshold in [0.0, 1.0]"),
    _: User = Depends(writers),
):
    """Run ARCADE vessel segmentation and experimental stenosis-candidate segmentation on an X-ray image.

    **RESEARCH PROTOTYPE – NOT FOR CLINICAL USE.**
    The stenosis-candidate output is experimental and is not a clinical diagnosis or stenosis quantification.
    """
    grayscale_img = _validate_and_decode_xray(file)

    try:
        vessel_res = ai_engine.predict_xray_vessel(
            grayscale_img, threshold=threshold, return_native_resolution=True
        )
        stenosis_res = ai_engine.predict_xray_stenosis(
            grayscale_img, threshold=threshold, return_native_resolution=True
        )
    except FileNotFoundError as exc:
        log.error("ARCADE checkpoint missing during X-ray inference: %s", exc)
        raise HTTPException(status_code=503, detail=f"Model checkpoint unavailable: {exc}") from exc
    except (ValueError, RuntimeError) as exc:
        log.error("ARCADE X-ray inference failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"X-ray inference failed: {exc}") from exc

    orig_h, orig_w = vessel_res["input_dimensions"]["original_shape"]
    total_ms = round(
        float(vessel_res["inference_duration_ms"]) + float(stenosis_res["inference_duration_ms"]),
        2,
    )
    try:
        stenosis_assessment = analyze_stenosis_candidates(
            vessel_res["mask_native"], stenosis_res["mask_native"]
        )
    except (TypeError, ValueError) as exc:
        log.warning("X-ray stenosis geometry unavailable: %s", exc)
        stenosis_assessment = {
            "assessment_status": "invalid_geometry",
            "overall_severity": None,
            "overall_percentage_narrowing": None,
            "candidates": [],
            "disclaimer": "Research geometry assessment unavailable; no severity was assigned.",
            "error": str(exc),
        }

    return XRayAnalysisOut(
        modality="xray",
        device=vessel_res["device"],
        original_dimensions={"height": int(orig_h), "width": int(orig_w)},
        model_input_shape=vessel_res["input_dimensions"]["model_shape"],
        total_inference_duration_ms=total_ms,
        vessel_segmentation=XRayModelOutput(
            model_name=vessel_res["model_name"],
            task=vessel_res["task"],
            is_experimental=bool(vessel_res["is_experimental"]),
            threshold=float(vessel_res["threshold"]),
            inference_duration_ms=float(vessel_res["inference_duration_ms"]),
            foreground_pixels_128=int(vessel_res["foreground_pixels_128"]),
            foreground_pixels_native=int(vessel_res["foreground_pixels_native"]),
            mask_png_base64=_mask_to_png_base64(vessel_res["mask_native"]),
        ),
        stenosis_candidate=XRayModelOutput(
            model_name=stenosis_res["model_name"],
            task=stenosis_res["task"],
            is_experimental=bool(stenosis_res["is_experimental"]),
            threshold=float(stenosis_res["threshold"]),
            inference_duration_ms=float(stenosis_res["inference_duration_ms"]),
            foreground_pixels_128=int(stenosis_res["foreground_pixels_128"]),
            foreground_pixels_native=int(stenosis_res["foreground_pixels_native"]),
            mask_png_base64=_mask_to_png_base64(stenosis_res["mask_native"]),
        ),
        stenosis_assessment=stenosis_assessment,
    )


@router.post("/explain", response_model=XRayExplainOut, status_code=200)
def explain_xray(
    file: UploadFile = File(..., description="2D X-ray angiography image"),
    _: User = Depends(writers),
):
    """Generate a global vessel-segmentation Grad-CAM explanation."""
    grayscale_img = _validate_and_decode_xray(file)

    try:
        result = ai_engine.explain_xray_vessel(grayscale_img)
    except FileNotFoundError as exc:
        log.error("ARCADE checkpoint missing during X-ray explanation: %s", exc)
        raise HTTPException(status_code=503, detail=f"Model checkpoint unavailable: {exc}") from exc
    except ValueError as exc:
        log.warning("X-ray explanation unavailable: %s", exc)
        raise HTTPException(status_code=422, detail=f"X-ray explanation unavailable: {exc}") from exc
    except RuntimeError as exc:
        log.error("X-ray Grad-CAM failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"X-ray explanation failed: {exc}") from exc

    orig_h, orig_w = result["input_dimensions"]["original_shape"]
    geometry_status = result.get("geometry_status", "unavailable")
    geometry_error = result.get("geometry_error")
    geometry_metadata = None
    centerline_png = None
    candidate_heatmap_png = None
    candidate_localization_png = None

    if geometry_status == "success":
        geometry = result.get("geometry")
        try:
            if not isinstance(geometry, dict):
                raise ValueError("Geometry result is missing structured metadata.")
            geometry_metadata = XRayGeometryMetadata(
                geometry_method=geometry["geometry_method"],
                mask_shape=geometry["mask_shape"],
                centerline_pixels=geometry["centerline_pixels"],
                centerline_components=geometry["centerline_components"],
                mask_components=geometry["mask_components"],
                endpoints=geometry["endpoints"],
                branchpoints=geometry["branchpoints"],
                branchpoint_interpretation=geometry["branchpoint_interpretation"],
                centerline_status=geometry["centerline_status"],
                reference_percentile=geometry["reference_percentile"],
                aggregate_reference_radius_px=geometry["aggregate_reference_radius_px"],
                narrowing_radius_fraction=geometry["narrowing_radius_fraction"],
                min_centerline_pixels=geometry["min_centerline_pixels"],
                component_profiles=geometry["component_profiles"],
                candidate_pixels=geometry["candidate_pixels"],
                candidate_regions=geometry["candidate_regions"],
                explainability_distinction=geometry["explainability_distinction"],
                physical_measurements_available=geometry["physical_measurements_available"],
                disclaimer=geometry["disclaimer"],
            )
            centerline_png = _array_to_png_base64(geometry["centerline_overlay_rgb"])
            candidate_heatmap_png = _array_to_png_base64(geometry["candidate_heatmap_rgb"])
            candidate_localization_png = _array_to_png_base64(geometry["candidate_localization_rgb"])
        except (KeyError, TypeError, ValueError) as exc:
            log.error("Incomplete X-ray geometry result: %s", exc)
            geometry_status = "unavailable"
            geometry_error = f"Incomplete geometry result: {exc}"
            geometry_metadata = None
            centerline_png = None
            candidate_heatmap_png = None
            candidate_localization_png = None

    return XRayExplainOut(
        method=result["method"],
        model_name=result["model_name"],
        model_architecture=result["model_architecture"],
        target_layer=result["target_layer"],
        target_type=result["target_type"],
        target_description=result["target_description"],
        normalization=result["normalization"],
        original_dimensions={"height": int(orig_h), "width": int(orig_w)},
        model_input_shape=result["input_dimensions"]["model_shape"],
        explanation_duration_ms=float(result["explanation_duration_ms"]),
        heatmap_png_base64=_array_to_png_base64(
            (result["heatmap_native"] * 255.0).clip(0, 255)
        ),
        overlay_png_base64=_array_to_png_base64(result["overlay_native"]),
        geometry_status=geometry_status,
        geometry_error=geometry_error,
        centerline_overlay_png_base64=centerline_png,
        candidate_heatmap_png_base64=candidate_heatmap_png,
        candidate_localization_png_base64=candidate_localization_png,
        geometry=geometry_metadata,
    )
