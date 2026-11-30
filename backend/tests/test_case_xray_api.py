import io
import time
from unittest.mock import patch

import numpy as np
from PIL import Image


def make_png_bytes(width=64, height=64):
    buffer = io.BytesIO()
    Image.fromarray(
        np.full((height, width), 128, dtype=np.uint8)
    ).save(buffer, format="PNG")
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
        "input_dimensions": {
            "original_shape": [64, 64],
            "model_shape": [128, 128],
        },
        "foreground_pixels_128": 100,
        "foreground_pixels_native": 100,
        "mask_128": mask,
        "probability_map_128": (mask > 0).astype(np.float32),
        "mask_native": mask,
        "probability_map_native": (mask > 0).astype(np.float32),
    }


def delayed_prediction(prediction):
    def _predict(*args, **kwargs):
        time.sleep(0.005)
        return prediction

    return _predict


def create_coronary_case(client, researcher):
    patient_response = client.post(
        "/api/patients",
        json={
            "patient_code": "P-XRAY-001",
            "age": 61,
            "gender": "female",
            "risk_factors": "hypertension",
        },
        headers=researcher,
    )
    assert patient_response.status_code == 201, patient_response.text

    case_response = client.post(
        "/api/cases",
        json={
            "case_code": "C-XRAY-001",
            "patient_id": patient_response.json()["id"],
        },
        headers=researcher,
    )
    assert case_response.status_code == 201, case_response.text

    return case_response.json()


def test_case_xray_analyze_success(client, researcher):
    case = create_coronary_case(client, researcher)
    png_bytes = make_png_bytes()

    vessel_mock = mock_prediction(
        "arcade_vessel",
        "vessel_segmentation",
    )
    stenosis_mock = mock_prediction(
        "arcade_stenosis",
        "stenosis_candidate_segmentation",
        experimental=True,
    )

    with (
        patch(
            "app.api.cases.ai_engine.predict_xray_vessel",
            side_effect=delayed_prediction(vessel_mock),
        ) as vessel,
        patch(
            "app.api.cases.ai_engine.predict_xray_stenosis",
            side_effect=delayed_prediction(stenosis_mock),
        ) as stenosis,
    ):
        response = client.post(
            f"/api/cases/{case['id']}/xray/analyze",
            files={"file": ("angiogram.png", png_bytes, "image/png")},
            headers=researcher,
        )

    assert response.status_code == 200, response.text
    vessel.assert_called_once()
    stenosis.assert_called_once()

    analysis = response.json()
    assert analysis["case_id"] == case["id"]
    assert analysis["status"] == "success"
    assert analysis["model_name"] == "arcade_vessel+arcade_stenosis"
    assert analysis["physical_spacing_available"] is False
    assert analysis["inference_duration_ms"] >= 10.0
    assert analysis["stenosis_measurements"]["candidates"]
    assert analysis["stenosis_measurements"]["overall_severity"] is None

    # Confirm the uploaded image was persisted.
    case_response = client.get(
        f"/api/cases/{case['id']}",
        headers=researcher,
    )
    assert case_response.status_code == 200
    images = case_response.json()["images"]
    assert len(images) == 1
    assert images[0]["file_format"] == "png"

    # Confirm the analysis was persisted and can be retrieved.
    saved_analysis = client.get(
        f"/api/cases/{case['id']}/analysis",
        headers=researcher,
    )
    assert saved_analysis.status_code == 200
    assert saved_analysis.json()["id"] == analysis["id"]
    assert saved_analysis.json()["inference_duration_ms"] == analysis["inference_duration_ms"]
    assert saved_analysis.json()["stenosis_measurements"] == analysis["stenosis_measurements"]

    report = client.get(f"/api/cases/{case['id']}/report/json", headers=researcher)
    assert report.status_code == 200, report.text
    assert "stenosis_candidates" in report.json()


def test_case_xray_rejects_wrong_modality(client, researcher):
    case = create_coronary_case(client, researcher)

    update_response = client.put(
        f"/api/cases/{case['id']}",
        json={"modality": "ccta"},
        headers=researcher,
    )
    assert update_response.status_code == 200, update_response.text

    response = client.post(
        f"/api/cases/{case['id']}/xray/analyze",
        files={"file": ("angiogram.png", make_png_bytes(), "image/png")},
        headers=researcher,
    )

    assert response.status_code == 400
    assert "coronary_angiography" in response.text


def test_case_xray_unauthorized(client):
    response = client.post(
        "/api/cases/1/xray/analyze",
        files={"file": ("angiogram.png", make_png_bytes(), "image/png")},
    )
    assert response.status_code == 401

def test_case_xray_inference_failure_rolls_back(client, researcher):
    case = create_coronary_case(client, researcher)

    with patch(
        "app.api.cases.ai_engine.predict_xray_vessel",
        side_effect=RuntimeError("Mock inference failure"),
    ):
        response = client.post(
            f"/api/cases/{case['id']}/xray/analyze",
            files={"file": ("angiogram.png", make_png_bytes(), "image/png")},
            headers=researcher,
        )

    assert response.status_code == 500
    assert "X-ray analysis failed" in response.text

    # Failed analysis must not leave an Image row or AnalysisResult behind.
    case_response = client.get(
        f"/api/cases/{case['id']}",
        headers=researcher,
    )
    assert case_response.status_code == 200
    assert case_response.json()["images"] == []

    analysis_response = client.get(
        f"/api/cases/{case['id']}/analysis",
        headers=researcher,
    )
    assert analysis_response.status_code == 404
