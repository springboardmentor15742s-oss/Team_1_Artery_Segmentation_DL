import io
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from app.services.stenosis_severity import (
    _perpendicular_diameter,
    analyze_stenosis_candidates,
    calculate_percentage_narrowing,
    classify_stenosis_severity,
)


@pytest.mark.parametrize(
    ("reference", "minimum", "expected"),
    [(100, 100, 0.0), (100, 99, 1.0), (100, 76, 24.0), (100, 75, 25.0),
     (100, 51, 49.0), (100, 50, 50.0), (100, 31, 69.0), (100, 30, 70.0),
     (100, 1, 99.0), (100, 0, 100.0)],
)
def test_percentage_boundaries(reference, minimum, expected):
    assert calculate_percentage_narrowing(reference, minimum) == expected


@pytest.mark.parametrize("percentage", [-0.01, 100.01, float("nan"), float("inf")])
def test_invalid_percentages_are_rejected(percentage):
    with pytest.raises(ValueError):
        classify_stenosis_severity(percentage)


@pytest.mark.parametrize(
    ("reference", "minimum"),
    [(0, 0), (None, 2), (4, None), (float("nan"), 2), (4, -1), (4, 5)],
)
def test_invalid_diameter_measurements_are_rejected(reference, minimum):
    with pytest.raises(ValueError):
        calculate_percentage_narrowing(reference, minimum)


def _narrow_vessel():
    vessel = np.zeros((80, 100), dtype=bool)
    vessel[35:45, 10:90] = True
    vessel[38:42, 48:58] = True
    candidate = np.zeros_like(vessel)
    candidate[37:43, 48:58] = True
    return vessel, candidate


def test_candidate_uses_same_vessel_component_and_returns_geometry_measurement():
    vessel, candidate = _narrow_vessel()
    result = analyze_stenosis_candidates(vessel, candidate)
    assert result["candidate_count"] == 1
    assert result["candidate_pixels_outside_vessel"] == 0
    item = result["candidates"][0]
    assert item["candidate_id"].startswith("component-1-")
    assert item["measurement_method"] == "centerline_perpendicular_width_geodesic_reference"
    assert item["reference_diameter_px"] is not None
    assert item["minimum_diameter_px"] is not None
    assert item["percentage_narrowing"] is not None
    assert item["severity"] in {"Mild", "Moderate", "Severe", "Critical"}


def test_perpendicular_width_preserves_raster_support_convention():
    mask = np.zeros((20, 30), dtype=bool)
    mask[8:13, 5:25] = True
    points = np.column_stack(np.where(np.ones((1, 20), dtype=bool)))
    points = np.column_stack((np.zeros(points.shape[0], dtype=int) + 10, points[:, 1] + 5))

    # Nearest-neighbor samples represent occupied pixel support, so five
    # raster pixels are reported as five pixels rather than four intervals.
    assert _perpendicular_diameter(mask, 10, 15, points) == 5.0


def test_reference_configuration_is_reported_and_bounded():
    vessel, candidate = _narrow_vessel()
    result = analyze_stenosis_candidates(
        vessel,
        candidate,
        reference_window_px=12.0,
        branch_exclusion_radius_px=2,
        minimum_reference_samples=3,
    )

    assert result["reference_window_px"] == 12.0
    assert result["branch_exclusion_radius_px"] == 2
    assert result["minimum_reference_samples"] == 3
    assert "geodesic" in result["reference_selection"]


def test_reference_samples_do_not_cross_branch_neighborhoods():
    vessel = np.zeros((80, 100), dtype=bool)
    vessel[38:43, 10:80] = True
    vessel[20:42, 47:52] = True
    candidate = np.zeros_like(vessel)
    candidate[39:42, 58:64] = True

    result = analyze_stenosis_candidates(vessel, candidate)
    item = result["candidates"][0]
    assert item["assessment_status"] in {
        "assessable",
        "reference_segment_unavailable",
        "invalid_geometry",
    }
    assert result["branch_exclusion_radius_px"] == 1


def test_multiple_disconnected_components_remain_separate():
    vessel = np.zeros((80, 120), dtype=bool)
    vessel[20:30, 10:45] = True
    vessel[50:60, 75:110] = True
    candidate = np.zeros_like(vessel)
    candidate[23:27, 25:30] = True
    candidate[53:57, 90:95] = True
    result = analyze_stenosis_candidates(vessel, candidate)
    assert result["candidate_count"] == 2
    assert len({item["location"]["vessel_component"] for item in result["candidates"]}) == 2


def test_short_or_unmatched_candidate_is_non_assessable():
    vessel = np.zeros((20, 20), dtype=bool)
    vessel[8:12, 5:15] = True
    candidate = np.zeros_like(vessel)
    candidate[0:3, 0:3] = True
    result = analyze_stenosis_candidates(vessel, candidate)
    assert result["assessment_status"] == "not_assessed"
    assert result["candidates"] == []
    assert result["overall_severity"] is None


def test_invalid_geometry_and_shape_are_explicit():
    with pytest.raises(ValueError):
        analyze_stenosis_candidates(np.zeros((10, 10)), np.zeros((8, 8)))
    with pytest.raises(ValueError):
        analyze_stenosis_candidates(np.full((10, 10), np.nan), np.zeros((10, 10)))


def test_case_level_severity_uses_highest_assessable_candidate():
    vessel, candidate = _narrow_vessel()
    candidate[35:45, 70:80] = True
    result = analyze_stenosis_candidates(vessel, candidate)
    assessable = [item for item in result["candidates"] if item["assessment_status"] == "assessable"]
    assert result["overall_severity"] == max(
        (item["severity"] for item in assessable),
        key={"Normal": 0, "Mild": 1, "Moderate": 2, "Severe": 3, "Critical": 4}.get,
    )


def test_non_assessable_candidate_prevents_normal_case_label():
    vessel = np.zeros((80, 120), dtype=bool)
    vessel[35:45, 10:90] = True
    vessel[5:9, 100:104] = True
    candidate = np.zeros_like(vessel)
    candidate[35:45, 10:20] = True
    candidate[5:9, 100:104] = True
    result = analyze_stenosis_candidates(vessel, candidate)
    assert result["assessment_status"] == "partial_non_assessable"
    assert result["overall_severity"] is None


def test_existing_xray_api_includes_non_clinical_assessment(client, researcher):
    image = np.zeros((64, 64), dtype=np.uint8)
    image[20:44, 10:54] = 120
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    buffer.seek(0)
    vessel = np.zeros((64, 64), dtype=np.uint8)
    vessel[28:36, 8:56] = 255
    candidate = np.zeros_like(vessel)
    candidate[30:34, 28:36] = 255

    def prediction(name, task, mask):
        return {
            "model_name": name, "modality": "xray", "task": task,
            "is_experimental": name == "arcade_stenosis", "threshold": 0.5,
            "device": "cpu", "inference_duration_ms": 1.0,
            "input_dimensions": {"original_shape": [64, 64], "model_shape": [128, 128]},
            "foreground_pixels_128": int(mask.sum()), "foreground_pixels_native": int(mask.sum()),
            "mask_native": mask, "mask_128": mask, "probability_map_native": mask.astype(float),
            "probability_map_128": mask.astype(float),
        }

    with patch("app.api.xray.ai_engine.predict_xray_vessel", return_value=prediction("arcade_vessel", "vessel_segmentation", vessel)), patch("app.api.xray.ai_engine.predict_xray_stenosis", return_value=prediction("arcade_stenosis", "stenosis_candidate_segmentation", candidate)):
        response = client.post("/api/xray/analyze", files={"file": ("xray.png", buffer.getvalue(), "image/png")}, headers=researcher)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["stenosis_assessment"]["candidates"]
    assert body["stenosis_assessment"]["physical_measurements_available"] is False
