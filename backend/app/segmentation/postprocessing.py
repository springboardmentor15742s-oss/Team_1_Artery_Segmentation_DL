"""Conservative binary-mask cleanup and vessel skeleton measurements."""

from collections import deque
import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from app.segmentation.metrics import dice_iou


def decode_binary_mask(image_bytes: bytes) -> np.ndarray:
    """Decode an image with OpenCV and return a binary uint8 mask."""
    grayscale = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
    )
    if grayscale is None:
        raise ValueError("The uploaded file is not a supported mask image.")
    return cv2.threshold(grayscale, 0, 255, cv2.THRESH_BINARY)[1]


def write_measurements_csv(report: dict, output_path: str | Path) -> None:
    """Write diameter summary statistics and calibration status to CSV."""
    diameter = report["vessel_diameter"]
    rows = (
        ("minimum_diameter", diameter["minimum_diameter_pixels_approximate"], "pixels"),
        ("maximum_diameter", diameter["maximum_diameter_pixels_approximate"], "pixels"),
        ("average_diameter", diameter["average_diameter_pixels_approximate"], "pixels"),
        ("valid_measurement_count", diameter["valid_measurement_count"], "centerline pixels"),
        ("excluded_branch_point_pixels", diameter["excluded_branch_point_pixels"], "pixels"),
        ("calibrated", diameter["calibrated"], "boolean"),
        ("pixel_spacing_mm", diameter["pixel_spacing_mm"], "mm/pixel"),
        ("physical_diameter_mm", diameter["physical_diameter_mm"], "mm"),
    )
    with Path(output_path).open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("measurement", "value", "unit"))
        writer.writerows(rows)


def _validate_kernel(name: str, size: int) -> None:
    if size < 1 or (size > 1 and size % 2 == 0):
        raise ValueError(f"{name} must be 1 or an odd positive integer.")


def postprocess_mask(
    mask: np.ndarray,
    opening_size: int = 1,
    opening_iterations: int = 1,
    closing_size: int = 1,
    closing_iterations: int = 1,
    min_component_size: int = 0,
    max_hole_size: int = 0,
) -> np.ndarray:
    """Apply optional morphology and size filters; return a uint8 0/255 mask."""
    _validate_kernel("opening_size", opening_size)
    _validate_kernel("closing_size", closing_size)
    if opening_iterations < 0 or closing_iterations < 0:
        raise ValueError("Morphology iterations cannot be negative.")
    if min_component_size < 0 or max_hole_size < 0:
        raise ValueError("Component and hole sizes cannot be negative.")

    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if binary.ndim != 2:
        raise ValueError(f"Expected a 2D mask; received shape {binary.shape}.")
    if opening_size > 1 and opening_iterations:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (opening_size, opening_size)
        )
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, kernel, iterations=opening_iterations
        )
    if closing_size > 1 and closing_iterations:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (closing_size, closing_size)
        )
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, kernel, iterations=closing_iterations
        )

    if min_component_size > 1:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        keep = np.zeros(count, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_component_size
        binary = keep[labels].astype(np.uint8)

    if max_hole_size > 0:
        background = 1 - binary
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            background, connectivity=8
        )
        height, width = binary.shape
        border_labels = set(np.unique(np.concatenate((
            labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]
        ))).tolist())
        for label in range(1, count):
            if label not in border_labels and stats[label, cv2.CC_STAT_AREA] <= max_hole_size:
                binary[labels == label] = 1
    return binary * 255


def evaluate_mask_pair(raw: np.ndarray, processed: np.ndarray, ground_truth: np.ndarray) -> dict:
    return {
        "raw": dice_iou(raw, ground_truth),
        "processed": dice_iou(processed, ground_truth),
    }


def extract_skeleton(mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Return a white-on-black skeleton and pixel-based topology measurements."""
    try:
        from skimage.morphology import skeletonize
    except ImportError as exc:
        raise RuntimeError(
            "scikit-image is required for vessel skeleton extraction; install backend requirements."
        ) from exc
    binary = np.asarray(mask) > 0
    if binary.ndim != 2:
        raise ValueError(f"Expected a 2D mask; received shape {binary.shape}.")
    skeleton = skeletonize(binary)
    padded = np.pad(skeleton.astype(np.uint8), 1)
    neighborhood = cv2.filter2D(
        padded, cv2.CV_16U, np.ones((3, 3), dtype=np.uint8)
    )[1:-1, 1:-1]
    degree = neighborhood - skeleton.astype(np.uint16)
    endpoints = np.argwhere(skeleton & (degree == 1))
    branch_pixels = skeleton & (degree >= 3)

    # Adjacent branch pixels describe one junction; count connected junction regions.
    branch_count, branch_labels = cv2.connectedComponents(
        branch_pixels.astype(np.uint8), connectivity=8
    )
    branch_points = []
    for label in range(1, branch_count):
        ys, xs = np.where(branch_labels == label)
        branch_points.append(
            {"x": float(xs.mean()), "y": float(ys.mean()), "pixel_count": int(len(xs))}
        )

    component_count, _ = cv2.connectedComponents(
        skeleton.astype(np.uint8), connectivity=8
    )
    measurements = {
        "skeleton_pixel_length": int(skeleton.sum()),
        "endpoint_count": int(len(endpoints)),
        "endpoints_xy_pixels": [
            {"x": int(x), "y": int(y)} for y, x in endpoints
        ],
        "branch_point_count": len(branch_points),
        "branch_points_xy_pixels": branch_points,
        "skeleton_component_count": max(0, component_count - 1),
        "length_unit": "pixels (not physical units; image calibration is required)",
        "diagnostic_interpretation": False,
    }
    return skeleton.astype(np.uint8) * 255, measurements


def estimate_vessel_diameter(
    mask: np.ndarray, centerline: np.ndarray
) -> tuple[np.ndarray, dict]:
    """Estimate diameters in pixels at centerline pixels, excluding junctions."""
    binary = np.asarray(mask) > 0
    skeleton = np.asarray(centerline) > 0
    if binary.ndim != 2:
        raise ValueError(f"Expected a 2D mask; received shape {binary.shape}.")
    if skeleton.ndim != 2:
        raise ValueError(f"Expected a 2D centerline; received shape {skeleton.shape}.")
    if binary.shape != skeleton.shape:
        raise ValueError(
            f"Mask and centerline dimensions differ: {binary.shape} vs {skeleton.shape}."
        )
    if np.any(skeleton & ~binary):
        raise ValueError("The centerline must lie inside the vessel mask.")

    distances = distance_transform_edt(np.pad(binary, 1))[1:-1, 1:-1]
    padded = np.pad(skeleton.astype(np.uint8), 1)
    neighborhood = cv2.filter2D(
        padded, cv2.CV_16U, np.ones((3, 3), dtype=np.uint8)
    )[1:-1, 1:-1]
    degree = neighborhood - skeleton.astype(np.uint16)
    branch_pixels = skeleton & (degree >= 3)
    sample_pixels = skeleton & ~branch_pixels

    diameter_map = np.zeros(binary.shape, dtype=np.float32)
    diameter_map[sample_pixels] = (2 * distances[sample_pixels]).astype(np.float32)
    values = diameter_map[sample_pixels]
    valid_values = values[np.isfinite(values) & (values > 0)]
    measurements = {
        "minimum_diameter_pixels_approximate": (
            float(valid_values.min()) if valid_values.size else None
        ),
        "maximum_diameter_pixels_approximate": (
            float(valid_values.max()) if valid_values.size else None
        ),
        "average_diameter_pixels_approximate": (
            float(valid_values.mean()) if valid_values.size else None
        ),
        "valid_measurement_count": int(valid_values.size),
        "excluded_branch_point_pixels": int(branch_pixels.sum()),
        "physical_diameter_mm": None,
        "pixel_spacing_mm": None,
        "calibrated": False,
        "unit": "approximate pixels",
        "interpretation": "Approximate image-pixel measurements; not a diagnosis.",
    }
    return diameter_map, measurements


def analyze_vessel_mask(
    mask: np.ndarray,
    min_component_size: int = 2,
    opening_size: int = 1,
    closing_size: int = 1,
) -> dict:
    """Remove isolated single-pixel noise by default, then analyze the vessel mask."""
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D mask; received shape {array.shape}.")
    if not np.issubdtype(array.dtype, np.number) and array.dtype != np.bool_:
        raise ValueError("The mask must contain numeric or boolean pixel values.")
    if not np.isfinite(array).all():
        raise ValueError("The mask contains non-finite pixel values.")

    cleaned = postprocess_mask(
        array,
        opening_size=opening_size,
        closing_size=closing_size,
        min_component_size=min_component_size,
    )
    centerline, centerline_measurements = extract_skeleton(cleaned)
    diameter_map, diameter_measurements = estimate_vessel_diameter(
        cleaned, centerline
    )

    vessel_display = np.zeros((*cleaned.shape, 3), dtype=np.uint8)
    vessel_display[cleaned > 0] = (80, 80, 80)
    vessel_display[centerline > 0] = (255, 255, 0)

    measured = diameter_map > 0
    diameter_display = np.zeros((*cleaned.shape, 3), dtype=np.uint8)
    diameter_display[cleaned > 0] = (48, 48, 48)
    if np.any(measured):
        low = float(diameter_map[measured].min())
        high = float(diameter_map[measured].max())
        if high > low:
            scaled = np.zeros(cleaned.shape, dtype=np.uint8)
            scaled[measured] = np.clip(
                (diameter_map[measured] - low) * (255.0 / (high - low)),
                0,
                255,
            ).astype(np.uint8)
        else:
            scaled = np.zeros(cleaned.shape, dtype=np.uint8)
            scaled[measured] = 127
        colors_bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
        colors_rgb = cv2.cvtColor(colors_bgr, cv2.COLOR_BGR2RGB)
        diameter_display[measured] = colors_rgb[measured]

    report = {
        **centerline_measurements,
        "vessel_diameter": diameter_measurements,
        "pixel_spacing_mm": None,
        "physical_measurements_mm": None,
        "measurement_note": (
            "Diameter values are approximate pixel-based estimates. "
            "Millimeters are not reported because pixel spacing is unavailable."
        ),
    }
    return {
        "cleaned_mask": cleaned,
        "centerline": centerline,
        "centerline_measurements": centerline_measurements,
        "centerline_overlay": vessel_display,
        "diameter_map": diameter_map,
        "diameter_visualization": diameter_display,
        "report": report,
    }
