"""Focused tests for persisted case-linked X-ray explanations."""
import base64
import io
import json
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.services.xray_explanation import _json_safe


def test_json_safe_recursively_converts_numpy_metadata():
    converted = _json_safe(
        {
            "array": np.array([[np.int64(1), np.float32(2.5)]]),
        "nested": {"tuple": (np.int32(3), [np.float64(4.5), np.nan, np.inf])},
            "boolean": np.bool_(True),
        }
    )

    assert converted == {
        "array": [[1, 2.5]],
        "nested": {"tuple": [3, [4.5, None, None]]},
        "boolean": True,
    }
    json.dumps(converted, allow_nan=False)


def make_png_bytes(width=64, height=64):
    buffer = io.BytesIO()
    Image.fromarray(np.full((height, width), 128, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def mock_prediction(model_name, task, experimental=False):
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:20, 10:20] = 255
    return {
        "model_name": model_name,
        "modality": "xray",
        "task": task,
        "is_experimental": experimental,
        "threshold": 0.50,
        "device": "cpu",
        "inference_duration_ms": 12.5,
        "input_dimensions": {"original_shape": [64, 64], "model_shape": [128, 128]},
        "foreground_pixels_128": 100,
        "foreground_pixels_native": 100,
        "mask_128": mask,
        "probability_map_128": (mask > 0).astype(np.float32),
        "mask_native": mask,
        "probability_map_native": (mask > 0).astype(np.float32),
    }


def create_coronary_case(client, researcher):
    patient = client.post(
        "/api/patients",
        json={"patient_code": "P-XRAY-PERSIST-001", "age": 61, "gender": "female"},
        headers=researcher,
    )
    assert patient.status_code == 201, patient.text
    case = client.post(
        "/api/cases",
        json={"case_code": "C-XRAY-PERSIST-001", "patient_id": patient.json()["id"]},
        headers=researcher,
    )
    assert case.status_code == 201, case.text
    return case.json()


def _gradcam_result(geometry_status="success"):
    geometry = None
    if geometry_status == "success":
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        rgb[20:24, 20:24] = [255, 0, 0]
        geometry = {
            "geometry_method": "skeletonize + distance transform",
            "mask_shape": [64, 64],
            "centerline_pixels": 4,
            "centerline_components": 1,
            "mask_components": 1,
            "endpoints": 2,
            "branchpoints": 0,
            "branchpoint_interpretation": "Approximate pixel-topology indicator.",
            "centerline_status": "SUITABLE",
            "reference_percentile": 75.0,
            "aggregate_reference_radius_px": 4.0,
            "narrowing_radius_fraction": 0.62,
            "min_centerline_pixels": 10,
            "component_profiles": [{"component_id": 1, "radii_px": [4.0, 3.0]}],
            "candidate_pixels": 2,
            "candidate_regions": [{"component_id": 1, "pixel_count": 2}],
            "explainability_distinction": "Geometry-derived, not neural Grad-CAM.",
            "physical_measurements_available": False,
            "disclaimer": "Experimental pixel geometry only.",
            "nested_numpy_metadata": {
                "radius_samples": np.array([np.float32(4.0), np.float64(np.nan)]),
                "pixel_count": np.int64(2),
            },
            "cleaned_mask": np.array([[True, False], [False, True]]),
            "distance_transform_px": np.array([[np.float32(1.0), np.float32(np.inf)]]),
            "centerline": np.array([[True, False]]),
            "candidate_mask": np.array([[False, True]]),
            "centerline_overlay_rgb": rgb,
            "candidate_heatmap_rgb": rgb,
            "candidate_localization_rgb": rgb,
        }
    return {
        "method": "Grad-CAM",
        "model_name": "arcade_vessel",
        "model_architecture": "ArcadeUNet",
        "target_layer": "dec0",
        "target_type": "vessel_global",
        "target_description": "Global vessel probability.",
        "normalization": "per-image min-max",
        "input_dimensions": {"original_shape": [64, 64], "model_shape": [128, 128]},
        "explanation_duration_ms": 12.0,
        "heatmap_native": np.full((64, 64), 0.5, dtype=np.float32),
        "overlay_native": np.zeros((64, 64, 3), dtype=np.uint8),
        "geometry_status": geometry_status,
        "geometry_error": None if geometry_status == "success" else "geometry unavailable",
        "geometry": geometry,
    }


def _prepare_case(client, researcher):
    case = create_coronary_case(client, researcher)
    prediction = mock_prediction("arcade_vessel", "vessel_segmentation")
    stenosis = mock_prediction("arcade_stenosis", "stenosis_candidate_segmentation", experimental=True)
    with (
        patch("app.api.cases.ai_engine.predict_xray_vessel", return_value=prediction),
        patch("app.api.cases.ai_engine.predict_xray_stenosis", return_value=stenosis),
    ):
        response = client.post(
            f"/api/cases/{case['id']}/xray/analyze",
            files={"file": ("angiogram.png", make_png_bytes(), "image/png")},
            headers=researcher,
        )
    assert response.status_code == 200, response.text
    return case


def test_persist_retrieve_and_deduplicate_xai(client, researcher):
    case = _prepare_case(client, researcher)
    with patch("app.api.cases.ai_engine.explain_xray_vessel", return_value=_gradcam_result()) as explain:
        first = client.post(f"/api/cases/{case['id']}/xray/explain", headers=researcher)
        second = client.post(f"/api/cases/{case['id']}/xray/explain", headers=researcher)
    assert first.status_code == second.status_code == 200
    assert first.json()["persisted"] is True
    assert first.json()["explanation_id"] == second.json()["explanation_id"]
    assert explain.call_count == 1

    retrieved = client.get(f"/api/cases/{case['id']}/xray/explain", headers=researcher)
    assert retrieved.status_code == 200
    assert retrieved.json()["image_id"] == first.json()["image_id"]
    decoded = Image.open(io.BytesIO(base64.b64decode(retrieved.json()["heatmap_png_base64"])))
    assert decoded.size == (64, 64)
    json.dumps(retrieved.json()["geometry"], allow_nan=False)

    from app.db.session import SessionLocal
    from app.models.models import XRayExplanation

    with SessionLocal() as db:
        row = db.get(XRayExplanation, first.json()["explanation_id"])
        assert row is not None
        assert row.geometry_metadata["nested_numpy_metadata"] == {
            "radius_samples": [4.0, None],
            "pixel_count": 2,
        }
        json.dumps(row.geometry_metadata, allow_nan=False)


def test_regeneration_replaces_same_record(client, researcher):
    case = _prepare_case(client, researcher)
    with patch("app.api.cases.ai_engine.explain_xray_vessel", return_value=_gradcam_result()) as explain:
        first = client.post(f"/api/cases/{case['id']}/xray/explain", headers=researcher)
        regenerated = client.post(
            f"/api/cases/{case['id']}/xray/explain?regenerate=true",
            headers=researcher,
        )
    assert first.status_code == regenerated.status_code == 200
    assert first.json()["explanation_id"] == regenerated.json()["explanation_id"]
    assert explain.call_count == 2


def test_geometry_unavailable_is_persisted_without_losing_gradcam(client, researcher):
    case = _prepare_case(client, researcher)
    with patch(
        "app.api.cases.ai_engine.explain_xray_vessel",
        return_value=_gradcam_result("unavailable"),
    ):
        response = client.post(f"/api/cases/{case['id']}/xray/explain", headers=researcher)
    assert response.status_code == 200
    body = response.json()
    assert body["persisted"] is True
    assert body["geometry_status"] == "unavailable"
    assert body["heatmap_png_base64"]
    assert body["geometry"] is None


def test_failed_gradcam_does_not_create_saved_explanation(client, researcher):
    case = _prepare_case(client, researcher)
    with patch(
        "app.api.cases.ai_engine.explain_xray_vessel",
        side_effect=RuntimeError("Grad-CAM failed"),
    ):
        response = client.post(f"/api/cases/{case['id']}/xray/explain", headers=researcher)
    assert response.status_code == 500
    missing = client.get(f"/api/cases/{case['id']}/xray/explain", headers=researcher)
    assert missing.status_code == 404


def test_xai_requires_authentication_and_existing_analysis(client):
    assert client.get("/api/cases/1/xray/explain").status_code == 401
    assert client.post("/api/cases/1/xray/explain").status_code == 401


def test_missing_saved_visualization_is_reported(client, researcher):
    case = _prepare_case(client, researcher)
    with patch("app.api.cases.ai_engine.explain_xray_vessel", return_value=_gradcam_result()):
        created = client.post(f"/api/cases/{case['id']}/xray/explain", headers=researcher)
    assert created.status_code == 200
    from app.db.session import SessionLocal
    from app.models.models import XRayExplanation

    with SessionLocal() as db:
        row = db.get(XRayExplanation, created.json()["explanation_id"])
        assert row is not None
        path = row.heatmap_path
    import pathlib
    pathlib.Path(path).unlink()
    response = client.get(f"/api/cases/{case['id']}/xray/explain", headers=researcher)
    assert response.status_code == 500
