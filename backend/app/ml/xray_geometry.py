"""Native-resolution geometric analysis for X-ray vessel masks.

This module intentionally keeps geometric narrowing candidates separate from
neural attribution.  Its outputs are derived only from a vessel mask, a
Euclidean distance transform, and a skeletonized centerline; they are not
Grad-CAM, stenosis diagnoses, or calibrated physical measurements.  Radius
profiles are coordinate-associated in NumPy skeleton-pixel order, not
anatomically path-ordered along a vessel graph.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

DEFAULT_REFERENCE_PERCENTILE = 90.0
DEFAULT_NARROWING_RADIUS_FRACTION = 0.62
DEFAULT_HEATMAP_SIGMA = 8.0


def analyze_xray_geometry(
    mask_arr: np.ndarray,
    image_arr: np.ndarray | Image.Image | None = None,
    *,
    reference_percentile: float = DEFAULT_REFERENCE_PERCENTILE,
    narrowing_radius_fraction: float = DEFAULT_NARROWING_RADIUS_FRACTION,
    min_component_size: int = 1,
    min_centerline_pixels: int = 10,
    heatmap_sigma: float = DEFAULT_HEATMAP_SIGMA,
    candidate_dilation_iterations: int = 3,
) -> dict[str, Any]:
    """Analyze a native-resolution X-ray vessel mask and create aligned visuals.

    The 0.62 default is Team 2's exploratory candidate rule: centerline
    radius below ``0.62 * component_reference_radius``.  It is configurable
    and is reported in the result so downstream code cannot confuse it with
    a validated stenosis threshold.
    """
    mask = _validate_mask(mask_arr)
    if not 0.0 < reference_percentile <= 100.0:
        raise ValueError("reference_percentile must be in (0, 100].")
    if not 0.0 < narrowing_radius_fraction < 1.0:
        raise ValueError("narrowing_radius_fraction must be in (0, 1).")
    if min_component_size < 1:
        raise ValueError("min_component_size must be at least 1.")
    if min_centerline_pixels < 1:
        raise ValueError("min_centerline_pixels must be at least 1.")
    if heatmap_sigma < 0.0:
        raise ValueError("heatmap_sigma must be non-negative.")
    if candidate_dilation_iterations < 0:
        raise ValueError("candidate_dilation_iterations must be non-negative.")

    cleaned_mask, component_labels, component_count = _clean_components(
        mask, min_component_size
    )
    distance_transform = ndi.distance_transform_edt(cleaned_mask)
    centerline = skeletonize(cleaned_mask)
    skeleton_labels, skeleton_components = ndi.label(
        centerline, structure=np.ones((3, 3), dtype=np.uint8)
    )
    endpoints, branchpoints = _topology_counts(centerline)

    radii = distance_transform[centerline]
    candidate_mask = np.zeros_like(cleaned_mask, dtype=bool)
    component_profiles: list[dict[str, Any]] = []

    for skeleton_id in range(1, skeleton_components + 1):
        points = skeleton_labels == skeleton_id
        point_y, point_x = np.where(points)
        component_radii = distance_transform[points]
        if component_radii.size == 0:
            continue

        reference_radius = float(np.percentile(component_radii, reference_percentile))
        eligible = point_y.size >= min_centerline_pixels and reference_radius > 0.0
        component_candidates = (
            points
            & (distance_transform < reference_radius * narrowing_radius_fraction)
            if eligible
            else np.zeros_like(points)
        )
        candidate_mask |= component_candidates
        component_profiles.append(
            {
                "skeleton_component": skeleton_id,
                "centerline_pixels": int(point_y.size),
                "reference_radius_px": round(reference_radius, 4),
                "minimum_radius_px": round(float(component_radii.min()), 4),
                "maximum_radius_px": round(float(component_radii.max()), 4),
                "candidate_pixels": int(component_candidates.sum()),
                "eligible_for_candidate_analysis": bool(eligible),
                "coordinates_yx": np.column_stack((point_y, point_x)).tolist(),
                "radius_profile_px": component_radii.astype(float).round(4).tolist(),
                "profile_order": (
                    "Coordinate-associated NumPy skeleton-pixel order; not anatomically path-ordered."
                ),
            }
        )

    candidate_regions = _candidate_regions(
        candidate_mask,
        distance_transform,
        skeleton_labels,
    )
    original_rgb = _prepare_original_rgb(image_arr, mask.shape)
    centerline_overlay = _centerline_overlay(original_rgb, centerline)
    candidate_heatmap = _candidate_heatmap(
        original_rgb,
        candidate_mask,
        sigma=heatmap_sigma,
    )
    candidate_localization = _candidate_localization(
        original_rgb,
        centerline,
        candidate_mask,
        dilation_iterations=candidate_dilation_iterations,
    )

    if not np.any(cleaned_mask):
        status = "NO_VESSEL_DETECTED"
    elif int(centerline.sum()) < min_centerline_pixels:
        status = "SHORT_CENTERLINE"
    else:
        status = "SUITABLE_FOR_GEOMETRIC_PROFILE"

    return {
        "modality": "xray",
        "geometry_method": "EDT radius profile over skeletonized vessel mask",
        "mask_shape": [int(mask.shape[0]), int(mask.shape[1])],
        "cleaned_mask": cleaned_mask,
        "distance_transform_px": distance_transform.astype(np.float32),
        "centerline": centerline,
        "centerline_pixels": int(centerline.sum()),
        "centerline_components": int(skeleton_components),
        "mask_components": int(component_count),
        "endpoints": int(endpoints),
        "branchpoints": int(branchpoints),
        "branchpoint_interpretation": (
            "Approximate pixel-topology indicator; not an anatomical bifurcation count."
        ),
        "centerline_status": status,
        "reference_percentile": float(reference_percentile),
        "narrowing_radius_fraction": float(narrowing_radius_fraction),
        "min_centerline_pixels": int(min_centerline_pixels),
        "aggregate_reference_radius_px": (
            round(float(np.percentile(radii, reference_percentile)), 4)
            if radii.size
            else None
        ),
        "component_profiles": component_profiles,
        "candidate_mask": candidate_mask,
        "candidate_pixels": int(candidate_mask.sum()),
        "candidate_regions": candidate_regions,
        "centerline_overlay_rgb": centerline_overlay,
        "candidate_heatmap_rgb": candidate_heatmap,
        "candidate_localization_rgb": candidate_localization,
        "visualization_shape": [int(mask.shape[0]), int(mask.shape[1])],
        "explainability_distinction": (
            "Geometric narrowing candidates derived from mask radius profiles; "
            "not neural Grad-CAM attribution."
        ),
        "physical_measurements_available": False,
        "disclaimer": (
            "Exploratory 2D pixel geometry only. No physical measurement or "
            "clinically validated stenosis detection is claimed without verified "
            "calibration and validation."
        ),
    }


def _validate_mask(mask_arr: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask_arr)
    if mask.ndim != 2:
        raise ValueError(f"X-ray vessel mask must be 2D, got shape {mask.shape}.")
    if mask.size == 0:
        raise ValueError("X-ray vessel mask must not be empty.")
    is_boolean = np.issubdtype(mask.dtype, np.bool_)
    is_real_numeric = np.issubdtype(mask.dtype, np.number) and not np.issubdtype(
        mask.dtype, np.complexfloating
    )
    if not (is_boolean or is_real_numeric):
        raise ValueError("X-ray vessel mask must contain Boolean or finite real numeric values.")
    if is_real_numeric and not np.all(np.isfinite(mask)):
        raise ValueError("X-ray vessel mask must contain finite real numeric values.")
    return mask > 0


def _clean_components(mask: np.ndarray, min_component_size: int) -> tuple[np.ndarray, np.ndarray, int]:
    labels, count = ndi.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        return np.zeros_like(mask, dtype=bool), labels, 0
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_component_size
    keep[0] = False
    cleaned = keep[labels]
    return cleaned, labels * keep[labels], int(keep[1:].sum())


def _topology_counts(centerline: np.ndarray) -> tuple[int, int]:
    neighbors = ndi.convolve(
        centerline.astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8),
        mode="constant",
    ) - centerline.astype(np.uint8)
    return int(((neighbors == 1) & centerline).sum()), int(((neighbors >= 3) & centerline).sum())


def _candidate_regions(
    candidate_mask: np.ndarray,
    distance_transform: np.ndarray,
    skeleton_labels: np.ndarray,
) -> list[dict[str, Any]]:
    labels, count = ndi.label(
        candidate_mask,
        structure=np.ones((3, 3), dtype=np.uint8),
    )
    regions: list[dict[str, Any]] = []
    for region_id in range(1, count + 1):
        yy, xx = np.where(labels == region_id)
        if yy.size == 0:
            continue
        radii = distance_transform[labels == region_id]
        skeleton_ids = skeleton_labels[labels == region_id]
        regions.append(
            {
                "region_id": region_id,
                "bbox_px": {
                    "x": int(xx.min()),
                    "y": int(yy.min()),
                    "width": int(xx.max() - xx.min() + 1),
                    "height": int(yy.max() - yy.min() + 1),
                },
                "area_pixels": int(yy.size),
                "minimum_radius_px": round(float(radii.min()), 4),
                "skeleton_components": sorted({int(value) for value in skeleton_ids if value}),
            }
        )
    regions.sort(key=lambda region: (region["minimum_radius_px"], -region["area_pixels"]))
    return regions


def _prepare_original_rgb(
    image_arr: np.ndarray | Image.Image | None,
    shape: tuple[int, int],
) -> np.ndarray:
    if image_arr is None:
        gray = np.zeros(shape, dtype=np.uint8)
    else:
        gray_or_rgb = np.asarray(image_arr.convert("L") if isinstance(image_arr, Image.Image) else image_arr)
        if gray_or_rgb.ndim == 3:
            if gray_or_rgb.shape[-1] not in (3, 4):
                raise ValueError(f"Unsupported X-ray image shape: {gray_or_rgb.shape}.")
            gray_or_rgb = np.asarray(Image.fromarray(gray_or_rgb.astype(np.uint8)).convert("L"))
        if gray_or_rgb.shape != shape:
            raise ValueError(
                f"Original X-ray image shape {gray_or_rgb.shape} does not match mask shape {shape}."
            )
        gray = _normalize_to_uint8(gray_or_rgb)
    return np.repeat(gray[..., None], 3, axis=2)


def _normalize_to_uint8(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError("Original X-ray image must contain finite values.")
    low, high = float(values.min()), float(values.max())
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip((values - low) / (high - low) * 255.0, 0, 255).astype(np.uint8)


def _jet(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    return (
        np.stack(
            (
                np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0),
                np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0),
                np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0),
            ),
            axis=-1,
        )
        * 255.0
    ).astype(np.uint8)


def _blend(original: np.ndarray, color: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    blended = original.astype(np.float32) * (1.0 - alpha) + color.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def _centerline_overlay(original: np.ndarray, centerline: np.ndarray) -> np.ndarray:
    output = original.copy()
    output[centerline] = np.array([255, 220, 45], dtype=np.uint8)
    return output


def _candidate_heatmap(original: np.ndarray, candidate_mask: np.ndarray, sigma: float) -> np.ndarray:
    if not np.any(candidate_mask):
        return original.copy()
    raw = (
        ndi.gaussian_filter(candidate_mask.astype(np.float32), sigma=sigma)
        if sigma
        else candidate_mask.astype(np.float32)
    )
    low, high = float(raw.min()), float(raw.max())
    normalized = np.zeros_like(raw) if high <= low else (raw - low) / (high - low)
    return _blend(original, _jet(normalized))


def _candidate_localization(
    original: np.ndarray,
    centerline: np.ndarray,
    candidate_mask: np.ndarray,
    dilation_iterations: int,
) -> np.ndarray:
    output = original.copy()
    output[centerline] = np.array([255, 220, 45], dtype=np.uint8)
    if np.any(candidate_mask):
        localized = ndi.binary_dilation(candidate_mask, iterations=dilation_iterations)
        outline = localized & ~ndi.binary_erosion(localized)
        output[outline] = np.array([255, 40, 70], dtype=np.uint8)
        inside = localized & ~outline
        output[inside] = (
            output[inside].astype(np.float32) * 0.35 + np.array([255, 80, 80]) * 0.65
        ).astype(np.uint8)
    return output
