import csv
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from main import app
from app.routers.auth import get_current_user
from app.segmentation.cli import _assert_not_test_split
from app.segmentation.dataset import ArterySegmentationDataset, annotation_to_mask
from app.segmentation.postprocessing import (
    analyze_vessel_mask,
    estimate_vessel_diameter,
    extract_skeleton,
    decode_binary_mask,
    postprocess_mask,
)
from app.segmentation.training import train_model


def test_coco_polygon_dataset_returns_resized_binary_mask(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.fromarray(np.full((20, 30), 127, dtype=np.uint8)).save(image_dir / "sample.png")
    annotations = tmp_path / "instances.json"
    annotations.write_text(
        json.dumps(
            {
                "images": [{"id": 7, "file_name": "sample.png", "width": 30, "height": 20}],
                "annotations": [
                    {"id": 1, "image_id": 7, "segmentation": [[4, 4, 20, 4, 20, 14, 4, 14]]}
                ],
            }
        ),
        encoding="utf-8",
    )

    image, mask = ArterySegmentationDataset(image_dir, annotations, image_size=32)[0]

    assert image.shape == (1, 32, 32)
    assert image.dtype == np.float32
    assert float(image.min()) >= 0 and float(image.max()) <= 1
    assert mask.shape == (1, 32, 32)
    assert set(np.unique(mask)).issubset({0.0, 1.0})
    assert mask.sum() > 0


def test_paired_mask_dataset_and_dimension_validation(tmp_path):
    image_dir = tmp_path / "images"
    masks_dir = tmp_path / "masks"
    image_dir.mkdir()
    masks_dir.mkdir()
    Image.fromarray(np.zeros((12, 18), dtype=np.uint8)).save(image_dir / "a.png")
    mask = np.zeros((12, 18), dtype=np.uint8)
    mask[3:9, 5:12] = 255
    Image.fromarray(mask).save(masks_dir / "a.png")

    dataset = ArterySegmentationDataset(image_dir, masks_dir, image_size=32)
    _, loaded_mask = dataset[0]
    assert loaded_mask.shape == (1, 32, 32)
    assert set(np.unique(loaded_mask)).issubset({0.0, 1.0})

    Image.fromarray(np.zeros((10, 10), dtype=np.uint8)).save(masks_dir / "a.png")
    dataset = ArterySegmentationDataset(image_dir, masks_dir, image_size=32)
    try:
        dataset[0]
    except ValueError as exc:
        assert "dimensions differ" in str(exc)
    else:
        raise AssertionError("Mismatched image and mask dimensions must be rejected.")


def test_annotation_conversion_supports_uncompressed_coco_rle():
    mask = annotation_to_mask(
        {"size": [3, 2], "counts": [1, 2, 3]}, height=3, width=2
    )
    assert mask.shape == (3, 2)
    assert set(np.unique(mask)).issubset({0, 1})
    assert int(mask.sum()) == 2


@pytest.mark.parametrize(
    "path",
    [
        r"dataset\test\images",
        r"dataset\training\images_test",
        r"dataset\training\annotations_test.json",
    ],
)
def test_training_cli_rejects_test_split_paths(path):
    with pytest.raises(ValueError, match="must not point to the test split"):
        _assert_not_test_split(path, "training images")


def test_training_epoch_evaluates_separate_validation_dataset_and_saves_checkpoint(
    tmp_path, capsys
):
    import torch
    from torch.utils.data import Dataset

    class RecordingDataset(Dataset):
        def __init__(self, value, target):
            self.images = torch.full((1, 1, 32, 32), value)
            self.masks = torch.full((1, 1, 32, 32), target)
            self.accesses = 0

        def __len__(self):
            return len(self.images)

        def __getitem__(self, index):
            self.accesses += 1
            return self.images[index], self.masks[index]

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    train_dataset = RecordingDataset(value=1.0, target=1.0)
    validation_dataset = RecordingDataset(value=0.0, target=0.0)
    checkpoint_path = tmp_path / "model.pth"
    history_path = tmp_path / "history.json"
    try:
        history = train_model(
            train_dataset,
            validation_dataset,
            checkpoint_path,
            history_path,
            base_channels=2,
            image_size=32,
            batch_size=1,
            epochs=1,
            device_name="cpu",
        )
    finally:
        torch.set_num_threads(previous_threads)

    assert train_dataset.accesses == 1
    assert validation_dataset.accesses == 1
    assert history[0]["epoch"] == 1
    assert set(history[0]["train"]) == {"loss", "dice", "iou"}
    assert set(history[0]["validation"]) == {"loss", "dice", "iou"}
    assert json.loads(history_path.read_text(encoding="utf-8")) == history
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == 1
    assert checkpoint["best_validation_dice"] == history[0]["validation"]["dice"]
    assert "val_dice=" in capsys.readouterr().out


def test_training_command_rejects_overlapping_image_splits(tmp_path):
    from app.segmentation.cli import train_command

    image_dir = tmp_path / "training" / "images"
    mask_dir = tmp_path / "training" / "masks"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir()
    image = np.zeros((32, 32), dtype=np.uint8)
    Image.fromarray(image).save(image_dir / "shared.png")
    Image.fromarray(image).save(mask_dir / "shared.png")
    checkpoint = tmp_path / "model.pth"

    with pytest.raises(ValueError, match="same image paths"):
        train_command(
            [
                "--train-images", str(image_dir),
                "--train-annotations", str(mask_dir),
                "--validation-images", str(image_dir),
                "--validation-annotations", str(mask_dir),
                "--image-size", "32",
                "--checkpoint", str(checkpoint),
            ]
        )
    assert not checkpoint.exists()


def test_coco_category_selection_prevents_merging_other_labels(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.fromarray(np.zeros((12, 12), dtype=np.uint8)).save(image_dir / "a.png")
    annotations = tmp_path / "instances.json"
    annotations.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "a.png", "width": 12, "height": 12}],
                "categories": [{"id": 1}, {"id": 2}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "segmentation": [[1, 1, 4, 1, 4, 4]]},
                    {"id": 2, "image_id": 1, "category_id": 2, "segmentation": [[7, 7, 10, 7, 10, 10]]},
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="multiple categories"):
        ArterySegmentationDataset(image_dir, annotations, image_size=32)
    dataset = ArterySegmentationDataset(
        image_dir, annotations, image_size=32, category_ids={1}
    )
    assert dataset[0][1].sum() > 0


def test_postprocessing_preserves_thin_vessels_and_removes_small_components():
    mask = np.zeros((31, 31), dtype=np.uint8)
    mask[15, 3:28] = 255
    mask[2, 2] = 255

    default_processed = postprocess_mask(mask)
    assert np.array_equal(default_processed[15], mask[15])
    cleaned = postprocess_mask(mask, min_component_size=2)
    assert cleaned[2, 2] == 0
    assert np.all(cleaned[15, 3:28] == 255)
    assert set(np.unique(cleaned)).issubset({0, 255})


def test_postprocessing_fills_only_small_enclosed_holes():
    mask = np.full((9, 9), 255, dtype=np.uint8)
    mask[4, 4] = 0

    processed = postprocess_mask(mask, max_hole_size=1)

    assert processed[4, 4] == 255
    assert set(np.unique(processed)).issubset({0, 255})


def test_vessel_analysis_supports_optional_morphological_cleanup():
    mask = np.zeros((25, 25), dtype=np.uint8)
    mask[8:17, 4:21] = 255
    mask[2:4, 2:4] = 255

    analysis = analyze_vessel_mask(mask, min_component_size=0, opening_size=3)

    assert not np.any(analysis["cleaned_mask"][2:4, 2:4])
    assert np.any(analysis["cleaned_mask"][8:17, 4:21])
    assert np.any(analysis["centerline"])


def test_skeleton_extracts_endpoints_and_branch_points():
    mask = np.zeros((21, 21), dtype=np.uint8)
    mask[10, 3:18] = 255
    mask[3:18, 10] = 255

    skeleton, measurements = extract_skeleton(mask)

    assert skeleton.shape == mask.shape
    assert set(np.unique(skeleton)).issubset({0, 255})
    assert measurements["endpoint_count"] == 4
    assert measurements["branch_point_count"] >= 1
    assert measurements["skeleton_pixel_length"] > 0
    assert measurements["length_unit"].startswith("pixels")
    assert measurements["diagnostic_interpretation"] is False


def test_straight_vessel_has_expected_approximate_diameter():
    mask = np.zeros((25, 45), dtype=np.uint8)
    mask[9:16, 5:40] = 255

    analysis = analyze_vessel_mask(mask)
    diameter = analysis["report"]["vessel_diameter"]

    assert analysis["centerline"].shape == mask.shape
    assert diameter["minimum_diameter_pixels_approximate"] > 0
    assert diameter["maximum_diameter_pixels_approximate"] == pytest.approx(8.0)
    assert 0 < diameter["average_diameter_pixels_approximate"] <= 8.0
    assert diameter["unit"] == "approximate pixels"
    assert diameter["physical_diameter_mm"] is None
    assert analysis["diameter_visualization"].shape == (25, 45, 3)


def test_branching_vessel_excludes_junction_pixels_from_diameter_statistics():
    mask = np.zeros((41, 41), dtype=np.uint8)
    mask[18:23, 5:36] = 255
    mask[5:36, 18:23] = 255
    mask[37:40, 2:6] = 255

    analysis = analyze_vessel_mask(mask)
    diameter = analysis["report"]["vessel_diameter"]

    assert analysis["report"]["branch_point_count"] >= 1
    assert diameter["excluded_branch_point_pixels"] > 0
    assert diameter["valid_measurement_count"] > 0
    assert diameter["average_diameter_pixels_approximate"] is not None
    assert np.count_nonzero(analysis["centerline"]) > 0
    assert analysis["report"]["skeleton_component_count"] == 2


def test_empty_mask_returns_empty_outputs_and_null_diameter_statistics():
    mask = np.zeros((12, 16), dtype=np.uint8)

    analysis = analyze_vessel_mask(mask)
    diameter = analysis["report"]["vessel_diameter"]

    assert not np.any(analysis["cleaned_mask"])
    assert not np.any(analysis["centerline"])
    assert not np.any(analysis["diameter_visualization"])
    assert diameter["minimum_diameter_pixels_approximate"] is None
    assert diameter["maximum_diameter_pixels_approximate"] is None
    assert diameter["average_diameter_pixels_approximate"] is None
    assert diameter["valid_measurement_count"] == 0


def test_opencv_mask_decoder_binarizes_grayscale_and_rejects_invalid_image():
    grayscale = np.array([[0, 1, 128], [0, 0, 255]], dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(grayscale).save(buffer, format="PNG")

    decoded = decode_binary_mask(buffer.getvalue())

    assert decoded.dtype == np.uint8
    assert set(np.unique(decoded)).issubset({0, 255})
    assert decoded[0, 0] == 0
    assert decoded[0, 1] == 255
    with pytest.raises(ValueError, match="supported mask image"):
        decode_binary_mask(b"not an image")


def test_default_mask_cleanup_removes_isolated_noise_but_preserves_vessel_branch():
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[10, 4:26] = 255
    mask[2, 2] = 255

    analysis = analyze_vessel_mask(mask)

    assert analysis["cleaned_mask"][2, 2] == 0
    assert np.all(analysis["cleaned_mask"][10, 4:26] == 255)


def test_diameter_estimation_rejects_mismatched_mask_and_centerline():
    with pytest.raises(ValueError, match="dimensions differ"):
        estimate_vessel_diameter(
            np.ones((5, 5), dtype=np.uint8), np.ones((4, 5), dtype=np.uint8)
        )


def test_diameter_transform_treats_image_border_as_vessel_boundary():
    mask = np.ones((9, 9), dtype=np.uint8)
    centerline = np.zeros_like(mask)
    centerline[4, 4] = 255

    _, measurements = estimate_vessel_diameter(mask, centerline)

    assert measurements["minimum_diameter_pixels_approximate"] == pytest.approx(10.0)


def test_centerline_script_saves_visualizations_and_report(monkeypatch, tmp_path):
    import sys

    from extract_centerline import main

    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[7:13, 3:27] = 255
    mask_path = tmp_path / "artery.png"
    output_path = tmp_path / "results" / "artery_centerline.png"
    Image.fromarray(mask).save(mask_path)
    monkeypatch.setattr(
        sys, "argv", ["extract_centerline.py", str(mask_path), "--output", str(output_path)]
    )

    main()

    assert output_path.is_file()
    assert (output_path.parent / "artery_centerline_cleaned_mask.png").is_file()
    assert (output_path.parent / "artery_centerline_overlay.png").is_file()
    assert (
        output_path.parent / "artery_centerline_diameter_visualization.png"
    ).is_file()
    report_path = output_path.parent / "artery_centerline_measurements.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["vessel_diameter"]["average_diameter_pixels_approximate"] > 0
    csv_path = output_path.parent / "artery_centerline_measurements.csv"
    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        rows = {row["measurement"]: row for row in csv.DictReader(csv_file)}
    assert float(rows["average_diameter"]["value"]) > 0
    assert rows["average_diameter"]["unit"] == "pixels"


def test_analyze_mask_api_saves_images_and_json_report(monkeypatch, tmp_path):
    from app.core.config import settings

    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[7:13, 3:27] = 255
    image_buffer = io.BytesIO()
    Image.fromarray(mask).save(image_buffer, format="PNG")

    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    app.dependency_overrides[get_current_user] = lambda: object()
    try:
        response = TestClient(app).post(
            "/api/segmentation/analyze-mask",
            files={"file": ("artery_mask.png", image_buffer.getvalue(), "image/png")},
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)

    assert response.status_code == 200
    body = response.json()
    assert body["measurements"]["vessel_diameter"]["valid_measurement_count"] > 0
    for relative_path in body["saved_outputs"].values():
        assert (tmp_path / relative_path).is_file()
    report_path = tmp_path / body["saved_outputs"]["measurements_json"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["analysis_id"] == body["analysis_id"]
    assert report["pixel_spacing_mm"] is None
    csv_path = tmp_path / body["saved_outputs"]["measurements_csv"]
    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        rows = {row["measurement"]: row for row in csv.DictReader(csv_file)}
    assert float(rows["maximum_diameter"]["value"]) > 0
    assert rows["maximum_diameter"]["unit"] == "pixels"


def test_api_rejects_invalid_image_upload():
    app.dependency_overrides[get_current_user] = lambda: object()
    try:
        response = TestClient(app).post(
            "/api/segmentation/predict",
            files={"file": ("bad.png", b"not an image", "image/png")},
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)
    assert response.status_code == 400


def test_root_links_follow_the_request_base_url():
    response = TestClient(app).get("/")

    assert response.status_code == 200
    assert response.json()["documentation"] == "http://testserver/docs"
    assert response.json()["health"] == "http://testserver/health"


def test_api_reports_missing_checkpoint(monkeypatch, tmp_path):
    image_buffer = io.BytesIO()
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(image_buffer, format="PNG")
    monkeypatch.setenv("SEGMENTATION_CHECKPOINT", str(tmp_path / "missing.pth"))
    app.dependency_overrides[get_current_user] = lambda: object()
    try:
        response = TestClient(app).post(
            "/api/segmentation/predict",
            files={"file": ("sample.png", image_buffer.getvalue(), "image/png")},
        )
    finally:
        app.dependency_overrides.pop(get_current_user, None)
    assert response.status_code == 503
    assert "checkpoint not found" in response.json()["detail"]
