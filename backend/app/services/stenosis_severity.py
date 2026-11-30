"""Research-only diameter narrowing and severity classification.

This module measures pixel-space geometry from a vessel mask and a separate
stenosis-candidate mask.  It is not a trained severity classifier and does not
claim clinical stenosis detection or calibrated physical measurements.
"""

from __future__ import annotations

from heapq import heappop, heappush
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

ASSESSABLE = "assessable"
STATUS_NO_CANDIDATE = "not_assessed"
STATUS_INSUFFICIENT_BOUNDARY = "insufficient_vessel_boundary"
STATUS_REFERENCE_UNAVAILABLE = "reference_segment_unavailable"
STATUS_INVALID_GEOMETRY = "invalid_geometry"
STATUS_LOW_QUALITY = "low_segmentation_quality"
DEFAULT_REFERENCE_WINDOW_PX = 40.0
DEFAULT_BRANCH_EXCLUSION_RADIUS_PX = 1
# Width differences at or below this level cannot be distinguished reliably
# from the half-pixel raster sampling convention used by this estimator.
RASTER_WIDTH_NOISE_TOLERANCE_PX = 1.5
MEASUREMENT_METHOD = "centerline_perpendicular_width_geodesic_reference"


def calculate_percentage_narrowing(
    reference_diameter_px: float | int | None,
    minimum_diameter_px: float | int | None,
) -> float:
    """Return rounded pixel-space diameter reduction as a percentage.

    A zero minimum diameter is accepted as total occlusion only when it is
    supported by a valid non-empty vessel geometry.  Empty masks are rejected
    by the assessment engine before this function is called.
    """
    if reference_diameter_px is None or minimum_diameter_px is None:
        raise ValueError("Both reference and minimum diameters are required")
    try:
        reference = float(reference_diameter_px)
        minimum = float(minimum_diameter_px)
    except (TypeError, ValueError) as exc:
        raise ValueError("Diameters must be finite real numbers") from exc
    if not np.isfinite(reference) or not np.isfinite(minimum):
        raise ValueError("Diameters must be finite real numbers")
    if reference <= 0.0:
        raise ValueError("Reference diameter must be greater than zero")
    if minimum < 0.0:
        raise ValueError("Minimum diameter cannot be negative")
    if minimum > reference:
        raise ValueError("Minimum diameter cannot exceed reference diameter")
    percentage = ((reference - minimum) / reference) * 100.0
    if -1e-9 < percentage < 0.0:
        percentage = 0.0
    if 100.0 < percentage <= 100.0 + 1e-9:
        percentage = 100.0
    return round(percentage, 4)


def classify_stenosis_severity(percentage: float | int) -> str:
    """Map a valid percentage to the project's five research-facing classes."""
    try:
        value = float(percentage)
    except (TypeError, ValueError) as exc:
        raise ValueError("Percentage must be a finite number in [0, 100]") from exc
    if not np.isfinite(value) or value < 0.0 or value > 100.0:
        raise ValueError("Percentage must be a finite number in [0, 100]")
    if value == 0.0:
        return "Normal"
    if value < 50.0:
        return "Mild"
    if value < 70.0:
        return "Moderate"
    if value < 100.0:
        return "Severe"
    return "Critical"


def cad_rads_range(percentage: float | int) -> str:
    """Return original CAD-RADS numeric subrange metadata, not a project class."""
    value = float(percentage)
    if not np.isfinite(value) or value < 0.0 or value > 100.0:
        raise ValueError("Percentage must be a finite number in [0, 100]")
    if value == 0.0:
        return "0%"
    if value < 25.0:
        return "1-24%"
    if value < 50.0:
        return "25-49%"
    if value < 70.0:
        return "50-69%"
    if value < 100.0:
        return "70-99%"
    return "100%"


def _finite_mask(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty 2D mask")
    if (
        np.issubdtype(array.dtype, np.complexfloating)
        or not np.issubdtype(array.dtype, np.number)
        and not np.issubdtype(array.dtype, np.bool_)
    ):
        raise ValueError(f"{name} must contain real numeric or Boolean values")
    if np.issubdtype(array.dtype, np.number) and not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    return array > 0


def _branchpoints(skeleton: np.ndarray) -> np.ndarray:
    neighbors = ndi.convolve(skeleton.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), mode="constant") - skeleton
    return skeleton & (neighbors >= 3)


def _perpendicular_diameter(mask: np.ndarray, y: int, x: int, points: np.ndarray) -> float | None:
    """Estimate a local diameter by sampling a normal through one centerline point."""
    nearby = points[np.max(np.abs(points - np.array([y, x])), axis=1) <= 4]
    if nearby.shape[0] < 3:
        return None
    centered = nearby.astype(float) - np.array([y, x], dtype=float)
    covariance = centered.T @ centered
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    tangent = eigenvectors[:, int(np.argmax(eigenvalues))]
    normal = np.array([-tangent[1], tangent[0]], dtype=float)
    norm = np.linalg.norm(normal)
    if norm == 0.0:
        return None
    normal /= norm
    limit = float(max(mask.shape))
    offsets = np.arange(-limit, limit + 0.5, 0.5)
    yy = y + offsets * normal[0]
    xx = x + offsets * normal[1]
    values = ndi.map_coordinates(mask.astype(np.uint8), [yy, xx], order=0, mode="constant", cval=0) > 0
    center = len(offsets) // 2
    if not values[center]:
        return None
    left = center
    right = center
    while left > 0 and values[left - 1]:
        left -= 1
    while right + 1 < len(values) and values[right + 1]:
        right += 1
    # ``values`` represent occupied raster support sampled at 0.5 px.  The
    # support width includes both boundary samples; using endpoint distance
    # alone would undercount a one-pixel raster support by half a pixel.
    return float((right - left + 1) * 0.5)


def _geodesic_distances(segment: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Return shortest 8-neighbour pixel distances from *seeds*.

    This deliberately operates on one branch-free skeleton segment.  It
    prevents reference samples from jumping across a branchpoint into an
    unrelated branch while still following curved centerline geometry.
    """
    distances = np.full(segment.shape, np.inf, dtype=float)
    if seeds.size == 0:
        return distances

    heap: list[tuple[float, int, int]] = []
    for y, x in seeds:
        y_i, x_i = int(y), int(x)
        if segment[y_i, x_i] and distances[y_i, x_i] > 0.0:
            distances[y_i, x_i] = 0.0
            heappush(heap, (0.0, y_i, x_i))

    height, width = segment.shape
    while heap:
        current, y, x = heappop(heap)
        if current != distances[y, x]:
            continue
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not (dy or dx):
                    continue
                ny, nx = y + dy, x + dx
                if not (0 <= ny < height and 0 <= nx < width and segment[ny, nx]):
                    continue
                step = 1.4142135623730951 if dy and dx else 1.0
                candidate = current + step
                if candidate < distances[ny, nx]:
                    distances[ny, nx] = candidate
                    heappush(heap, (candidate, ny, nx))
    return distances


def _widths_for_coordinates(
    mask: np.ndarray,
    coordinates: np.ndarray,
    segment_labels: np.ndarray,
) -> list[float]:
    widths: list[float] = []
    point_cache: dict[int, np.ndarray] = {}
    for y, x in coordinates:
        label = int(segment_labels[int(y), int(x)])
        if label <= 0:
            continue
        points = point_cache.get(label)
        if points is None:
            points = np.column_stack(np.where(segment_labels == label))
            point_cache[label] = points
        width = _perpendicular_diameter(mask, int(y), int(x), points)
        if width is not None and width > 0.0:
            widths.append(width)
    return widths


def _centerline_rms_deviation(points: np.ndarray) -> float:
    """Return the RMS deviation from the best-fit straight centerline."""
    if points.shape[0] < 3:
        return 0.0
    centered = points.astype(float) - points.astype(float).mean(axis=0)
    _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    normal_projection = centered @ vectors[-1]
    return float(np.sqrt(np.mean(normal_projection**2)))


def _candidate_result(
    candidate_id: str,
    location: dict[str, Any],
    status: str,
    *,
    reference: float | None = None,
    minimum: float | None = None,
    limitations: list[str] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "candidate_id": candidate_id,
        "location": location,
        "assessment_status": status,
        "reference_diameter_px": reference,
        "minimum_diameter_px": minimum,
        "percentage_narrowing": None,
        "severity": None,
        "cad_rads_range": None,
        "measurement_method": MEASUREMENT_METHOD,
        "measurement_confidence": None,
        "limitations": limitations or [],
    }
    if status == ASSESSABLE and reference is not None and minimum is not None:
        percentage = calculate_percentage_narrowing(reference, minimum)
        result.update(
            percentage_narrowing=round(percentage, 2),
            severity=classify_stenosis_severity(percentage),
            cad_rads_range=cad_rads_range(percentage),
        )
    return result


def analyze_stenosis_candidates(
    vessel_mask: np.ndarray,
    stenosis_candidate_mask: np.ndarray,
    *,
    reference_percentile: float = 90.0,
    minimum_centerline_pixels: int = 10,
    reference_window_px: float = DEFAULT_REFERENCE_WINDOW_PX,
    branch_exclusion_radius_px: int = DEFAULT_BRANCH_EXCLUSION_RADIUS_PX,
    minimum_reference_samples: int = 5,
) -> dict[str, Any]:
    """Attach pixel-space measurements to each candidate component.

    Components are measured only within the same connected vessel component.
    Reference widths are selected from a bounded geodesic neighborhood on a
    branch-free centerline segment, rather than from the entire component.
    Candidate pixels outside vessel segmentation are discarded and never used
    as background or as a reference segment.
    """
    vessel = _finite_mask(vessel_mask, "vessel_mask")
    candidate = _finite_mask(stenosis_candidate_mask, "stenosis_candidate_mask")
    if vessel.shape != candidate.shape:
        raise ValueError("Vessel and stenosis candidate masks must have the same shape")
    if not 0.0 < reference_percentile <= 100.0:
        raise ValueError("reference_percentile must be in (0, 100]")
    if minimum_centerline_pixels < 1:
        raise ValueError("minimum_centerline_pixels must be positive")
    if not np.isfinite(reference_window_px) or reference_window_px <= 0.0:
        raise ValueError("reference_window_px must be a finite positive number")
    if branch_exclusion_radius_px < 0:
        raise ValueError("branch_exclusion_radius_px must be non-negative")
    if minimum_reference_samples < 1:
        raise ValueError("minimum_reference_samples must be positive")

    vessel_labels, vessel_count = ndi.label(vessel, structure=np.ones((3, 3), dtype=np.uint8))
    skeleton = skeletonize(vessel)
    skeleton_labels, _ = ndi.label(skeleton, structure=np.ones((3, 3), dtype=np.uint8))
    branchpoints = _branchpoints(skeleton)
    valid_candidate = candidate & vessel
    candidate_labels, candidate_count = ndi.label(valid_candidate, structure=np.ones((3, 3), dtype=np.uint8))
    candidates: list[dict[str, Any]] = []

    for region_id in range(1, candidate_count + 1):
        region = candidate_labels == region_id
        yy, xx = np.where(region)
        if not yy.size:
            continue
        component_ids = sorted({int(value) for value in vessel_labels[region] if value})
        for component_id in component_ids:
            component = vessel_labels == component_id
            component_region = region & component
            region_y, region_x = np.where(component_region)
            if not region_y.size:
                continue
            component_skeleton = (skeleton_labels > 0) & component
            component_points = np.column_stack(np.where(component_skeleton))
            location = {
                "bbox_px": {
                    "x": int(region_x.min()),
                    "y": int(region_y.min()),
                    "width": int(region_x.max() - region_x.min() + 1),
                    "height": int(region_y.max() - region_y.min() + 1),
                },
                "centroid_yx": [round(float(region_y.mean()), 2), round(float(region_x.mean()), 2)],
                "pixels": int(region_y.size),
                "vessel_component": component_id,
            }
            candidate_id = f"component-{component_id}-candidate-{region_id}"
            if component_points.shape[0] < minimum_centerline_pixels:
                candidates.append(
                    _candidate_result(
                        candidate_id,
                        location,
                        STATUS_LOW_QUALITY,
                        limitations=["Vessel centerline is too short for a reliable width profile."],
                    )
                )
                continue
            branch_neighborhood = ndi.binary_dilation(
                branchpoints & component,
                iterations=branch_exclusion_radius_px,
            ) & component
            candidate_branch_neighborhood = ndi.binary_dilation(
                branchpoints & component,
                iterations=branch_exclusion_radius_px + 3,
            ) & component
            if np.any(component_region & candidate_branch_neighborhood):
                candidates.append(
                    _candidate_result(
                        candidate_id,
                        location,
                        STATUS_INVALID_GEOMETRY,
                        limitations=[
                            "Candidate overlaps the branchpoint exclusion neighborhood; "
                            "a reliable local diameter cannot be isolated.",
                        ],
                    )
                )
                continue
            branch_free_skeleton = component_skeleton & ~branch_neighborhood
            segment_labels, _ = ndi.label(
                branch_free_skeleton,
                structure=np.ones((3, 3), dtype=np.uint8),
            )
            support = ndi.binary_dilation(component_region, iterations=3) & component
            candidate_points = branch_free_skeleton & support
            candidate_coords = np.column_stack(np.where(candidate_points))
            if candidate_coords.size == 0:
                candidates.append(
                    _candidate_result(
                        candidate_id,
                        location,
                        STATUS_INSUFFICIENT_BOUNDARY,
                        limitations=["Candidate does not intersect a valid non-branch centerline cross-section."],
                    )
                )
                continue
            candidate_segment_ids = {
                int(label)
                for label in segment_labels[candidate_points]
                if int(label) > 0
            }
            candidate_segment_points = np.column_stack(
                np.where(np.isin(segment_labels, list(candidate_segment_ids)))
            )
            centerline_is_curved = (
                _centerline_rms_deviation(candidate_segment_points) > 1.5
            )
            reference_support = branch_free_skeleton & ~ndi.binary_dilation(component_region, iterations=3)
            reference_segment = reference_support & np.isin(segment_labels, list(candidate_segment_ids))
            distances = _geodesic_distances(branch_free_skeleton, candidate_coords)
            reference_coords = np.column_stack(
                np.where(reference_segment & (distances <= reference_window_px))
            )
            candidate_widths = _widths_for_coordinates(component, candidate_coords, segment_labels)
            reference_widths = _widths_for_coordinates(component, reference_coords, segment_labels)
            if not candidate_widths:
                candidates.append(
                    _candidate_result(
                        candidate_id,
                        location,
                        STATUS_INSUFFICIENT_BOUNDARY,
                        limitations=["No valid perpendicular vessel width was obtained in the candidate region."],
                    )
                )
                continue
            if len(reference_widths) < minimum_reference_samples:
                candidates.append(
                    _candidate_result(
                        candidate_id,
                        location,
                        STATUS_REFERENCE_UNAVAILABLE,
                        minimum=round(float(min(candidate_widths)), 4),
                        limitations=[
                            "Fewer than "
                            f"{minimum_reference_samples} valid nearby branch-free reference widths "
                            f"were available within {reference_window_px:g} px."
                        ],
                    )
                )
                continue
            reference = float(np.percentile(reference_widths, reference_percentile))
            minimum = float(min(candidate_widths))
            if (
                not np.isfinite(reference)
                or not np.isfinite(minimum)
                or reference <= 0.0
                or minimum < 0.0
                or minimum > reference
            ):
                candidates.append(
                    _candidate_result(
                        candidate_id,
                        location,
                        STATUS_INVALID_GEOMETRY,
                        limitations=["Reference and minimum widths failed geometry validation."],
                    )
                )
                continue
            width_difference = reference - minimum
            if (
                centerline_is_curved
                and 0.0 < width_difference <= RASTER_WIDTH_NOISE_TOLERANCE_PX
            ):
                candidates.append(
                    _candidate_result(
                        candidate_id,
                        location,
                        STATUS_INVALID_GEOMETRY,
                        reference=round(reference, 4),
                        minimum=round(minimum, 4),
                        limitations=[
                            "Reference and minimum widths differ only within the "
                            f"{RASTER_WIDTH_NOISE_TOLERANCE_PX:g} px raster-noise tolerance; "
                            "narrowing is not reliably assessable.",
                        ],
                    )
                )
                continue
            candidates.append(
                _candidate_result(
                    candidate_id,
                    location,
                    ASSESSABLE,
                    reference=round(reference, 4),
                    minimum=round(minimum, 4),
                )
            )

    assessable = [item for item in candidates if item["assessment_status"] == ASSESSABLE]
    severity_order = {"Normal": 0, "Mild": 1, "Moderate": 2, "Severe": 3, "Critical": 4}
    highest = (
        max(assessable, key=lambda item: (severity_order[item["severity"]], item["percentage_narrowing"]))
        if assessable
        else None
    )
    partial_normal = bool(highest and highest["severity"] == "Normal" and len(assessable) < len(candidates))
    if highest is None:
        overall_status = STATUS_NO_CANDIDATE if not candidates else "no_assessable_candidate"
    elif partial_normal:
        overall_status = "partial_non_assessable"
    else:
        overall_status = ASSESSABLE
    return {
        "assessment_status": overall_status,
        "overall_severity": highest["severity"] if highest and not partial_normal else None,
        "overall_percentage_narrowing": highest["percentage_narrowing"] if highest and not partial_normal else None,
        "highest_assessable_severity": highest["severity"] if highest else None,
        "reference_percentile": float(reference_percentile),
        "candidate_count": len(candidates),
        "assessable_candidate_count": len(assessable),
        "non_assessable_candidate_count": len(candidates) - len(assessable),
        "vessel_component_count": int(vessel_count),
        "candidate_pixels_inside_vessel": int(valid_candidate.sum()),
        "candidate_pixels_outside_vessel": int((candidate & ~vessel).sum()),
        "candidates": candidates,
        "measurement_method": MEASUREMENT_METHOD,
        "reference_selection": (
            "Nearest same branch-free centerline segment within a geodesic reference window."
        ),
        "reference_window_px": float(reference_window_px),
        "branch_exclusion_radius_px": int(branch_exclusion_radius_px),
        "minimum_reference_samples": int(minimum_reference_samples),
        "physical_measurements_available": False,
        "classification_reference": (
            "CAD-RADS 2.0 numeric ranges; five-class project adaptation, "
            "not official CAD-RADS categories."
        ),
        "disclaimer": (
            "Research geometry estimator in pixels only; candidate regions are "
            "not confirmed stenosis diagnoses and no clinical validation is claimed."
        ),
    }
