"""Focused tests for the global vessel-segmentation Grad-CAM path."""

import base64
import io
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from app.ml.models.arcade_unet import ArcadeUNet
from app.services.ai_engine import ai_engine


def _dummy_model() -> ArcadeUNet:
    torch.manual_seed(7)
    model = ArcadeUNet(base=2)
    model.eval()
    return model


def test_explain_xray_vessel_returns_global_dec0_gradcam():
    frame = np.linspace(0, 255, 64 * 80, dtype=np.float32).reshape(64, 80)

    with patch.object(ai_engine, "load_model", return_value=_dummy_model()):
        result = ai_engine.explain_xray_vessel(frame)

    assert result["method"] == "Grad-CAM"
    assert result["model_name"] == "arcade_vessel"
    assert result["target_layer"] == "dec0"
    assert result["target_type"] == "vessel_global"
    assert result["input_dimensions"] == {
        "original_shape": [64, 80],
        "model_shape": [128, 128],
    }
    assert result["heatmap_native"].shape == (64, 80)
    assert result["overlay_native"].shape == (64, 80, 3)
    assert np.all(np.isfinite(result["heatmap_native"]))
    assert result["heatmap_native"].min() >= 0.0
    assert result["heatmap_native"].max() <= 1.0
    assert result["overlay_native"].dtype == np.uint8


def test_explain_xray_vessel_rejects_constant_heatmap():
    model = _dummy_model()
    for parameter in model.parameters():
        parameter.data.zero_()

    with patch.object(ai_engine, "load_model", return_value=model):
        with pytest.raises(ValueError, match="heatmap is constant"):
            ai_engine.explain_xray_vessel(np.zeros((64, 64), dtype=np.uint8))


def test_explain_xray_vessel_propagates_missing_checkpoint():
    with patch.object(
        ai_engine,
        "load_model",
        side_effect=FileNotFoundError("checkpoint missing"),
    ):
        with pytest.raises(FileNotFoundError, match="checkpoint missing"):
            ai_engine.explain_xray_vessel(np.zeros((64, 64), dtype=np.uint8))


def test_explain_xray_vessel_preserves_gradcam_when_geometry_fails():
    prediction = {"mask_native": np.zeros((64, 64), dtype=np.uint8)}
    with (
        patch.object(ai_engine, "load_model", return_value=_dummy_model()),
        patch.object(ai_engine, "predict_xray_vessel", return_value=prediction),
        patch(
            "app.services.ai_engine.analyze_xray_geometry",
            side_effect=ValueError("invalid geometry mask"),
        ),
    ):
        result = ai_engine.explain_xray_vessel(np.zeros((64, 64), dtype=np.uint8))

    assert result["method"] == "Grad-CAM"
    assert result["heatmap_native"].shape == (64, 64)
    assert result["geometry_status"] == "unavailable"
    assert result["geometry"] is None
    assert "invalid geometry mask" in result["geometry_error"]


def test_xray_explain_api_returns_metadata_and_pngs(client, researcher):
    frame = np.full((32, 48), 120, dtype=np.uint8)
    image_bytes = io.BytesIO()
    Image.fromarray(frame, mode="L").save(image_bytes, format="PNG")
    result = {
        "method": "Grad-CAM",
        "model_name": "arcade_vessel",
        "model_architecture": "ArcadeUNet",
        "target_layer": "dec0",
        "target_type": "vessel_global",
        "target_description": "Mean sigmoid vessel-segmentation output over the model image.",
        "normalization": "per-image min-max",
        "input_dimensions": {"original_shape": [32, 48], "model_shape": [128, 128]},
        "explanation_duration_ms": 12.3,
        "heatmap_native": np.full((32, 48), 0.5, dtype=np.float32),
        "overlay_native": np.zeros((32, 48, 3), dtype=np.uint8),
    }

    with patch("app.api.xray.ai_engine.explain_xray_vessel", return_value=result):
        response = client.post(
            "/api/xray/explain",
            files={"file": ("angio.png", image_bytes.getvalue(), "image/png")},
            headers=researcher,
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["method"] == "Grad-CAM"
    assert body["target_layer"] == "dec0"
    assert body["original_dimensions"] == {"height": 32, "width": 48}
    for key in ("heatmap_png_base64", "overlay_png_base64"):
        decoded = Image.open(io.BytesIO(base64.b64decode(body[key])))
        assert decoded.format == "PNG"
        assert decoded.size == (48, 32)


def test_xray_explain_api_returns_geometry_visuals_and_metadata(client, researcher):
    frame = np.full((32, 48), 120, dtype=np.uint8)
    image_bytes = io.BytesIO()
    Image.fromarray(frame, mode="L").save(image_bytes, format="PNG")
    geometry = {
        "geometry_method": "EDT radius profile over skeletonized vessel mask",
        "mask_shape": [32, 48],
        "centerline_pixels": 20,
        "centerline_components": 1,
        "mask_components": 1,
        "endpoints": 2,
        "branchpoints": 0,
        "branchpoint_interpretation": "Approximate pixel-topology indicator; not an anatomical bifurcation count.",
        "centerline_status": "SUITABLE_FOR_GEOMETRIC_PROFILE",
        "reference_percentile": 90.0,
        "aggregate_reference_radius_px": 4.0,
        "narrowing_radius_fraction": 0.62,
        "min_centerline_pixels": 10,
        "component_profiles": [{
            "skeleton_component": 1,
            "centerline_pixels": 20,
            "reference_radius_px": 4.0,
            "coordinates_yx": [[1, 2]],
            "radius_profile_px": [4.0],
        }],
        "candidate_pixels": 3,
        "candidate_regions": [{"region_id": 1, "area_pixels": 3}],
        "explainability_distinction": "Geometric narrowing candidates; not neural Grad-CAM attribution.",
        "physical_measurements_available": False,
        "disclaimer": "Exploratory 2D pixel geometry only; calibration required.",
        "centerline_overlay_rgb": np.zeros((32, 48, 3), dtype=np.uint8),
        "candidate_heatmap_rgb": np.zeros((32, 48, 3), dtype=np.uint8),
        "candidate_localization_rgb": np.zeros((32, 48, 3), dtype=np.uint8),
    }
    result = {
        "method": "Grad-CAM",
        "model_name": "arcade_vessel",
        "model_architecture": "ArcadeUNet",
        "target_layer": "dec0",
        "target_type": "vessel_global",
        "target_description": "Mean sigmoid vessel-segmentation output over the model image.",
        "normalization": "per-image min-max",
        "input_dimensions": {"original_shape": [32, 48], "model_shape": [128, 128]},
        "explanation_duration_ms": 12.3,
        "heatmap_native": np.full((32, 48), 0.5, dtype=np.float32),
        "overlay_native": np.zeros((32, 48, 3), dtype=np.uint8),
        "geometry_status": "success",
        "geometry_error": None,
        "geometry": geometry,
    }

    with patch("app.api.xray.ai_engine.explain_xray_vessel", return_value=result):
        response = client.post(
            "/api/xray/explain",
            files={"file": ("angio.png", image_bytes.getvalue(), "image/png")},
            headers=researcher,
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["geometry_status"] == "success"
    assert body["geometry"]["narrowing_radius_fraction"] == 0.62
    assert body["geometry"]["component_profiles"]
    for key in (
        "centerline_overlay_png_base64",
        "candidate_heatmap_png_base64",
        "candidate_localization_png_base64",
    ):
        decoded = Image.open(io.BytesIO(base64.b64decode(body[key])))
        assert decoded.size == (48, 32)
    assert "cleaned_mask" not in body["geometry"]
