"""Synthetic pixel-space validation for the research stenosis estimator.

The fixtures use raster masks with controlled centerlines and widths.  The
tests intentionally record rasterization and branch effects instead of
claiming that the implementation is clinically validated.
"""

import numpy as np
import pytest

from app.services.stenosis_severity import analyze_stenosis_candidates


def _straight_vessel(
    reference_width: int,
    minimum_width: int,
    *,
    candidate_start: int = 88,
    candidate_end: int = 112,
    height: int = 120,
    width: int = 220,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a horizontal vessel whose raster support has known widths."""
    vessel = np.zeros((height, width), dtype=bool)
    center = height // 2
    y0 = center - reference_width // 2
    vessel[y0 : y0 + reference_width, 20:200] = True
    vessel[:, candidate_start:candidate_end] = False
    minimum_y0 = center - minimum_width // 2
    vessel[minimum_y0 : minimum_y0 + minimum_width, candidate_start:candidate_end] = True

    candidate = np.zeros_like(vessel)
    candidate[:, candidate_start:candidate_end] = True
    return vessel, candidate


def _tube_from_centerline(
    xs: np.ndarray,
    ys: np.ndarray,
    radii: np.ndarray,
    *,
    candidate_range: tuple[float, float],
    shape: tuple[int, int] = (180, 240),
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize a disk tube and its candidate interval in memory."""
    yy, xx = np.indices(shape)
    vessel = np.zeros(shape, dtype=bool)
    candidate = np.zeros(shape, dtype=bool)
    for index, (x, y, radius) in enumerate(zip(xs, ys, radii)):
        disk = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
        vessel |= disk
        if candidate_range[0] <= index / (len(xs) - 1) <= candidate_range[1]:
            candidate |= disk
    return vessel, candidate


def _single_assessment(result: dict) -> dict:
    assert result["candidate_count"] == 1
    return result["candidates"][0]


@pytest.mark.parametrize(
    ("label", "minimum_width", "expected_percentage", "expected_severity"),
    [
        ("uniform", 20, 0.0, "Normal"),
        ("30-percent", 14, 30.0, "Mild"),
        ("50-percent", 10, 50.0, "Moderate"),
        ("70-percent", 6, 70.0, "Severe"),
        ("90-percent", 2, 90.0, "Severe"),
    ],
)
def test_straight_vessels_match_known_raster_widths(
    label: str,
    minimum_width: int,
    expected_percentage: float,
    expected_severity: str,
):
    vessel, candidate = _straight_vessel(20, minimum_width)
    result = analyze_stenosis_candidates(vessel, candidate)
    item = _single_assessment(result)

    assert item["assessment_status"] == "assessable", label
    assert item["reference_diameter_px"] == pytest.approx(20.0, abs=0.01)
    assert item["minimum_diameter_px"] == pytest.approx(minimum_width, abs=0.01)
    assert item["percentage_narrowing"] == pytest.approx(expected_percentage, abs=0.01)
    assert item["severity"] == expected_severity


@pytest.mark.parametrize(
    ("percentage", "expected"),
    [
        (0.0, "Normal"),
        (30.0, "Mild"),
        (50.0, "Moderate"),
        (69.0, "Moderate"),
        (70.0, "Severe"),
        (90.0, "Severe"),
        (99.0, "Severe"),
        (100.0, "Critical"),
    ],
)
def test_project_severity_boundaries_are_explicit(percentage: float, expected: str):
    from app.services.stenosis_severity import classify_stenosis_severity

    assert classify_stenosis_severity(percentage) == expected


def test_curved_uniform_vessel_is_non_assessable_within_raster_noise():
    xs = np.arange(20.0, 222.0, 2.0)
    ys = 70.0 + 20.0 * np.sin((xs - 20.0) / 200.0 * 2.0 * np.pi)
    vessel, candidate = _tube_from_centerline(
        xs,
        ys,
        np.full(xs.shape, 10.0),
        candidate_range=(0.375, 0.5),
    )
    item = _single_assessment(analyze_stenosis_candidates(vessel, candidate))

    assert item["assessment_status"] == "invalid_geometry"
    assert item["reference_diameter_px"] == pytest.approx(20.0, abs=1.0)
    assert item["minimum_diameter_px"] == pytest.approx(20.0, abs=1.0)
    assert item["percentage_narrowing"] is None
    assert item["severity"] is None
    assert "raster-noise tolerance" in item["limitations"][0]


def test_curved_known_narrowing_stays_within_raster_tolerance():
    xs = np.arange(20.0, 222.0, 2.0)
    ys = 70.0 + 20.0 * np.sin((xs - 20.0) / 200.0 * 2.0 * np.pi)
    radii = np.where((xs >= 95.0) & (xs <= 120.0), 7.0, 10.0)
    vessel, candidate = _tube_from_centerline(xs, ys, radii, candidate_range=(0.375, 0.5))
    item = _single_assessment(analyze_stenosis_candidates(vessel, candidate))

    assert item["assessment_status"] == "assessable"
    assert item["reference_diameter_px"] == pytest.approx(20.5, abs=1.0)
    assert item["minimum_diameter_px"] == pytest.approx(13.5, abs=1.0)
    assert item["percentage_narrowing"] == pytest.approx(30.0, abs=6.0)
    assert item["severity"] == "Mild"


def _branching_vessel() -> np.ndarray:
    yy, xx = np.indices((140, 220))
    vessel = np.zeros((140, 220), dtype=bool)
    for (x0, y0), (x1, y1), radius in [
        ((20, 70), (200, 70), 8),
        ((100, 70), (140, 30), 6),
    ]:
        for fraction in np.linspace(0.0, 1.0, 240):
            x = x0 + (x1 - x0) * fraction
            y = y0 + (y1 - y0) * fraction
            vessel |= (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
    return vessel


def test_candidate_away_from_branch_uses_branch_free_reference_samples():
    vessel = _branching_vessel()
    candidate = np.zeros_like(vessel)
    candidate[60:81, 40:60] = True
    item = _single_assessment(analyze_stenosis_candidates(vessel, candidate))

    assert item["assessment_status"] == "assessable"
    assert item["percentage_narrowing"] == pytest.approx(0.0, abs=0.01)
    assert item["severity"] == "Normal"


def test_candidate_adjacent_to_branch_is_not_silently_reported_normal():
    vessel = _branching_vessel()
    candidate = np.zeros_like(vessel)
    candidate[60:81, 100:112] = True
    item = _single_assessment(analyze_stenosis_candidates(vessel, candidate))

    assert item["assessment_status"] == "invalid_geometry"
    assert item["percentage_narrowing"] is None
    assert item["severity"] is None
    assert "branchpoint exclusion neighborhood" in item["limitations"][0]


def test_multiple_candidates_remain_associated_with_one_vessel_component():
    vessel = np.zeros((100, 220), dtype=bool)
    vessel[40:60, 10:210] = True
    vessel[:, 50:62] = False
    vessel[47:53, 50:62] = True
    vessel[:, 140:152] = False
    vessel[43:57, 140:152] = True
    candidate = np.zeros_like(vessel)
    candidate[:, 50:62] = True
    candidate[:, 140:152] = True

    result = analyze_stenosis_candidates(vessel, candidate)
    assert result["candidate_count"] == 2
    assert [item["percentage_narrowing"] for item in result["candidates"]] == [30.0, 70.0]
    assert [item["severity"] for item in result["candidates"]] == ["Mild", "Severe"]
    assert {item["location"]["vessel_component"] for item in result["candidates"]} == {1}


def test_short_vessel_with_insufficient_reference_samples_is_not_assessable():
    vessel = np.zeros((50, 80), dtype=bool)
    vessel[20:30, 10:30] = True
    candidate = np.zeros_like(vessel)
    candidate[:, 20:30] = True

    result = analyze_stenosis_candidates(
        vessel,
        candidate,
        reference_window_px=8.0,
        minimum_reference_samples=5,
    )
    item = _single_assessment(result)
    assert result["assessment_status"] == "no_assessable_candidate"
    assert item["assessment_status"] == "reference_segment_unavailable"
    assert item["severity"] is None
    assert item["percentage_narrowing"] is None


def test_diagonal_vessel_is_assessable_but_has_rasterization_error():
    shape = (180, 180)
    yy, xx = np.indices(shape)
    vessel = np.zeros(shape, dtype=bool)
    candidate = np.zeros(shape, dtype=bool)
    for index, fraction in enumerate(np.linspace(0.0, 1.0, 400)):
        x = 20.0 + 130.0 * fraction
        y = 20.0 + 130.0 * fraction
        radius = 5.0 if 0.45 <= fraction <= 0.55 else 10.0
        disk = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
        vessel |= disk
        if 0.45 <= fraction <= 0.55:
            candidate |= disk

    item = _single_assessment(analyze_stenosis_candidates(vessel, candidate))
    assert item["assessment_status"] == "assessable"
    assert item["reference_diameter_px"] == pytest.approx(21.5, abs=1.0)
    assert item["minimum_diameter_px"] == pytest.approx(9.5, abs=1.0)
    assert item["percentage_narrowing"] == pytest.approx(50.0, abs=7.0)
    assert item["severity"] == "Moderate"


def test_asymmetric_narrowing_is_measured_in_the_same_pixel_coordinate_system():
    vessel = np.zeros((100, 220), dtype=bool)
    vessel[40:60, 10:210] = True
    vessel[:, 80:100] = False
    vessel[40:52, 80:100] = True
    candidate = np.zeros_like(vessel)
    candidate[:, 80:100] = True

    item = _single_assessment(analyze_stenosis_candidates(vessel, candidate))
    assert item["assessment_status"] == "assessable"
    assert item["reference_diameter_px"] == pytest.approx(20.0, abs=2.0)
    assert item["minimum_diameter_px"] == pytest.approx(12.0, abs=1.0)
    assert item["percentage_narrowing"] == pytest.approx(40.0, abs=5.0)
    assert item["severity"] == "Mild"


def test_candidate_outside_vessel_is_excluded_from_measurement():
    vessel = np.zeros((100, 160), dtype=bool)
    vessel[40:60, 10:150] = True
    candidate = np.zeros_like(vessel)
    candidate[20:80, 70:90] = True

    result = analyze_stenosis_candidates(vessel, candidate)
    item = _single_assessment(result)
    assert result["candidate_pixels_outside_vessel"] > 0
    assert result["candidate_pixels_inside_vessel"] > 0
    assert item["reference_diameter_px"] == pytest.approx(20.0, abs=0.01)
    assert item["minimum_diameter_px"] == pytest.approx(20.0, abs=0.01)
    assert item["percentage_narrowing"] == 0.0


def test_disconnected_candidate_geometry_is_not_reclassified_as_normal():
    vessel = np.zeros((100, 180), dtype=bool)
    vessel[40:60, 10:150] = True
    candidate = np.zeros_like(vessel)
    candidate[40:60, 50:60] = True
    candidate[0:5, 0:5] = True

    result = analyze_stenosis_candidates(vessel, candidate)
    assert result["candidate_pixels_outside_vessel"] == 25
    assert result["candidate_count"] == 1
    assert result["candidates"][0]["severity"] == "Normal"
