"""Focused tests for native-resolution X-ray geometry analysis."""

import numpy as np
import pytest

from app.ml.xray_geometry import analyze_xray_geometry


def _vertical_vessel(shape=(96, 128), radius=8):
    yy, xx = np.indices(shape)
    return (np.abs(xx - shape[1] // 2) <= radius).astype(np.uint8) * 255


def test_empty_mask_is_safe_and_visuals_are_aligned():
    result = analyze_xray_geometry(np.zeros((40, 60), dtype=np.uint8))

    assert result["centerline_status"] == "NO_VESSEL_DETECTED"
    assert result["candidate_pixels"] == 0
    assert result["candidate_regions"] == []
    for key in ("centerline_overlay_rgb", "candidate_heatmap_rgb", "candidate_localization_rgb"):
        assert result[key].shape == (40, 60, 3)


def test_boolean_mask_is_accepted():
    result = analyze_xray_geometry(np.eye(32, dtype=bool))

    assert result["mask_shape"] == [32, 32]
    assert result["cleaned_mask"].dtype == bool


@pytest.mark.parametrize(
    "invalid_mask",
    [
        np.zeros(10, dtype=np.uint8),
        np.zeros((0, 10), dtype=np.uint8),
        np.array([[np.nan]], dtype=np.float32),
        np.array([[np.inf]], dtype=np.float32),
        np.array([[1 + 2j]], dtype=np.complex64),
    ],
    ids=["one-dimensional", "empty", "nan", "infinity", "complex"],
)
def test_invalid_masks_are_rejected_safely(invalid_mask):
    with pytest.raises(ValueError):
        analyze_xray_geometry(invalid_mask)


def test_disconnected_components_are_reported_separately():
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[10:70, 15:25] = 255
    mask[25:65, 70:80] = 255
    result = analyze_xray_geometry(mask, min_component_size=5)

    assert result["mask_components"] == 2
    assert result["centerline_components"] == 2
    assert len(result["component_profiles"]) == 2
    assert result["visualization_shape"] == [80, 100]


def test_branching_vessel_reports_branchpoints():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[48:53, 15:85] = 255
    for offset in range(0, 35):
        mask[50 - offset : 55 - offset, 50 + offset : 55 + offset] = 255
    result = analyze_xray_geometry(mask)

    assert result["centerline_pixels"] > 0
    assert result["branchpoints"] > 0
    assert result["centerline_status"] == "SUITABLE_FOR_GEOMETRIC_PROFILE"
    assert "pixel-topology" in result["branchpoint_interpretation"]
    assert "not an anatomical bifurcation count" in result["branchpoint_interpretation"]


def test_noisy_mask_can_filter_small_components_and_preserve_alignment():
    mask = _vertical_vessel()
    mask[2, 2] = 255
    mask[6, 110] = 255
    result = analyze_xray_geometry(mask, min_component_size=20)

    assert result["mask_components"] == 1
    assert not result["cleaned_mask"][2, 2]
    assert not result["cleaned_mask"][6, 110]
    assert result["candidate_localization_rgb"].shape[:2] == mask.shape


def test_short_centerline_does_not_produce_candidate_claim():
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[9:11, 8:12] = 255
    result = analyze_xray_geometry(mask, min_centerline_pixels=10)

    assert result["centerline_status"] == "SHORT_CENTERLINE"
    assert result["candidate_pixels"] == 0
    assert all(not profile["eligible_for_candidate_analysis"] for profile in result["component_profiles"])


def test_narrowing_rule_is_configurable_and_geometric_not_gradcam():
    mask = _vertical_vessel(shape=(120, 120), radius=10)
    mask[45:75, :] = 0
    mask[45:75, 55:65] = 255
    result = analyze_xray_geometry(mask, narrowing_radius_fraction=0.90)

    assert result["narrowing_radius_fraction"] == 0.90
    assert result["candidate_pixels"] > 0
    assert "not neural Grad-CAM" in result["explainability_distinction"]
    assert result["physical_measurements_available"] is False
    assert "calibration" in result["disclaimer"]


def test_component_profiles_are_coordinate_associated_not_path_ordered():
    result = analyze_xray_geometry(_vertical_vessel(shape=(96, 96), radius=8))
    profile = result["component_profiles"][0]

    assert len(profile["coordinates_yx"]) == len(profile["radius_profile_px"])
    assert "not anatomically path-ordered" in profile["profile_order"]
    assert "aggregate_reference_radius_px" in result
    assert "reference_radius_px" not in result


@pytest.mark.parametrize(
    "mask",
    [
        _vertical_vessel(shape=(64, 96), radius=3),
        _vertical_vessel(shape=(128, 64), radius=12),
        np.pad(np.ones((30, 30), dtype=np.uint8) * 255, ((10, 10), (20, 20))),
    ],
)
def test_different_vessel_shapes_keep_native_visual_dimensions(mask):
    result = analyze_xray_geometry(mask, image_arr=np.full(mask.shape, 127, dtype=np.uint8))

    assert result["mask_shape"] == list(mask.shape)
    for key in ("centerline_overlay_rgb", "candidate_heatmap_rgb", "candidate_localization_rgb"):
        assert result[key].shape[:2] == mask.shape
