"""Focused API tests for the ARCADE X-ray angiography analysis endpoint."""
import base64
import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _make_png_bytes(width: int = 64, height: int = 64, mode: str = "L") -> bytes:
    arr = np.full((height, width), 128, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _mock_prediction(
    model_name: str,
    task: str,
    is_experimental: bool,
    orig_shape: tuple[int, int] = (64, 64),
    duration_ms: float = 12.5,
    fg_pixels: int = 100,
) -> dict:
    mask_native = np.zeros(orig_shape, dtype=np.uint8)
    mask_native[10:20, 10:20] = 255
    mask_128 = np.zeros((128, 128), dtype=np.uint8)
    mask_128[20:40, 20:40] = 255
    return {
        "model_name": model_name,
        "modality": "xray",
        "task": task,
        "is_experimental": is_experimental,
        "threshold": 0.50,
        "device": "cpu",
        "inference_duration_ms": duration_ms,
        "input_dimensions": {
            "original_shape": [orig_shape[0], orig_shape[1]],
            "model_shape": [128, 128],
        },
        "foreground_pixels_128": fg_pixels,
        "foreground_pixels_native": fg_pixels,
        "mask_128": mask_128,
        "probability_map_128": (mask_128 > 0).astype(np.float32),
        "mask_native": mask_native,
        "probability_map_native": (mask_native > 0).astype(np.float32),
    }


def test_xray_analyze_unauthorized(client):
    """Unauthenticated requests must be rejected with 401."""
    png_bytes = _make_png_bytes()
    r = client.post(
        "/api/xray/analyze",
        files={"file": ("angio.png", png_bytes, "image/png")},
    )
    assert r.status_code == 401


def test_xray_analyze_forbidden_for_data_scientist(client, scientist):
    """Data scientist role lacks write/analysis permission (403)."""
    png_bytes = _make_png_bytes()
    r = client.post(
        "/api/xray/analyze",
        files={"file": ("angio.png", png_bytes, "image/png")},
        headers=scientist,
    )
    assert r.status_code == 403


def test_xray_analyze_success_mocked(client, researcher):
    """Successful X-ray upload returns vessel + experimental stenosis outputs and PNG base64 masks."""
    png_bytes = _make_png_bytes(width=80, height=64)
    vessel_mock = _mock_prediction(
        "arcade_vessel", "vessel_segmentation", False, orig_shape=(64, 80), duration_ms=18.4, fg_pixels=240
    )
    stenosis_mock = _mock_prediction(
        "arcade_stenosis", "stenosis_candidate_segmentation", True, orig_shape=(64, 80), duration_ms=14.6, fg_pixels=35
    )

    with (
        patch("app.api.xray.ai_engine.predict_xray_vessel", return_value=vessel_mock) as m_vessel,
        patch("app.api.xray.ai_engine.predict_xray_stenosis", return_value=stenosis_mock) as m_stenosis,
    ):
        r = client.post(
            "/api/xray/analyze?threshold=0.50",
            files={"file": ("angio.png", png_bytes, "image/png")},
            headers=researcher,
        )

    assert r.status_code == 200, r.text
    m_vessel.assert_called_once()
    m_stenosis.assert_called_once()

    body = r.json()
    assert body["modality"] == "xray"
    assert body["device"] == "cpu"
    assert body["original_dimensions"] == {"height": 64, "width": 80}
    assert body["model_input_shape"] == [128, 128]
    assert body["total_inference_duration_ms"] == 33.0
    assert "experimental" in body["disclaimer"].lower()
    assert "not a clinical diagnosis" in body["disclaimer"].lower()

    # Vessel output checks
    vessel_out = body["vessel_segmentation"]
    assert vessel_out["model_name"] == "arcade_vessel"
    assert vessel_out["task"] == "vessel_segmentation"
    assert vessel_out["is_experimental"] is False
    assert vessel_out["inference_duration_ms"] == 18.4
    assert vessel_out["foreground_pixels_native"] == 240

    # Stenosis output checks
    stenosis_out = body["stenosis_candidate"]
    assert stenosis_out["model_name"] == "arcade_stenosis"
    assert stenosis_out["task"] == "stenosis_candidate_segmentation"
    assert stenosis_out["is_experimental"] is True
    assert stenosis_out["inference_duration_ms"] == 14.6
    assert stenosis_out["foreground_pixels_native"] == 35

    # Verify both base64 masks decode to valid PNG images with native dimensions (80x64)
    for key in ("vessel_segmentation", "stenosis_candidate"):
        raw_png = base64.b64decode(body[key]["mask_png_base64"])
        decoded = Image.open(io.BytesIO(raw_png))
        assert decoded.format == "PNG"
        assert decoded.size == (80, 64)


def test_xray_analyze_real_arcade_image(client, researcher):
    """End-to-end API test on a real ARCADE angiography image."""
    sample_path = FIXTURES_DIR / "arcade_sample_1.png"
    assert sample_path.exists(), f"Missing fixture: {sample_path}"

    with sample_path.open("rb") as fh:
        r = client.post(
            "/api/xray/analyze",
            files={"file": ("arcade_sample_1.png", fh, "image/png")},
            headers=researcher,
        )

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["original_dimensions"] == {"height": 512, "width": 512}
    assert body["vessel_segmentation"]["foreground_pixels_native"] > 0
    assert body["stenosis_candidate"]["is_experimental"] is True

    vessel_png = Image.open(io.BytesIO(base64.b64decode(body["vessel_segmentation"]["mask_png_base64"])))
    stenosis_png = Image.open(io.BytesIO(base64.b64decode(body["stenosis_candidate"]["mask_png_base64"])))
    assert vessel_png.size == (512, 512)
    assert stenosis_png.size == (512, 512)


def test_xray_analyze_unsupported_file_type(client, researcher):
    """Unsupported file extensions must be rejected with 400."""
    r = client.post(
        "/api/xray/analyze",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
        headers=researcher,
    )
    assert r.status_code == 400
    assert "Unsupported file type" in r.json()["detail"]


def test_xray_analyze_empty_upload(client, researcher):
    """Empty file uploads must be rejected with 400."""
    r = client.post(
        "/api/xray/analyze",
        files={"file": ("empty.png", b"", "image/png")},
        headers=researcher,
    )
    assert r.status_code == 400
    assert "empty" in r.json()["detail"].lower()


def test_xray_analyze_corrupted_image(client, researcher):
    """Corrupted/non-decodable image bytes must be rejected with 422."""
    r = client.post(
        "/api/xray/analyze",
        files={"file": ("broken.png", b"not-a-valid-png-payload", "image/png")},
        headers=researcher,
    )
    assert r.status_code == 422
    assert "could not decode" in r.json()["detail"].lower()


def test_xray_analyze_too_small_image(client, researcher):
    """Images smaller than 8x8 must be rejected with 422."""
    tiny_png = _make_png_bytes(width=4, height=4)
    r = client.post(
        "/api/xray/analyze",
        files={"file": ("tiny.png", tiny_png, "image/png")},
        headers=researcher,
    )
    assert r.status_code == 422
    assert "too small" in r.json()["detail"].lower()


def test_xray_analyze_missing_checkpoint_error(client, researcher):
    """Missing checkpoint FileNotFoundError should return HTTP 503."""
    png_bytes = _make_png_bytes()
    with patch(
        "app.api.xray.ai_engine.predict_xray_vessel",
        side_effect=FileNotFoundError("Checkpoint file not found"),
    ):
        r = client.post(
            "/api/xray/analyze",
            files={"file": ("angio.png", png_bytes, "image/png")},
            headers=researcher,
        )
    assert r.status_code == 503
    assert "checkpoint unavailable" in r.json()["detail"].lower()


def test_xray_analyze_inference_runtime_error(client, researcher):
    """Inference/validation errors should return HTTP 500 with a clear message."""
    png_bytes = _make_png_bytes()
    with patch(
        "app.api.xray.ai_engine.predict_xray_vessel",
        side_effect=RuntimeError("Strict state_dict mismatch"),
    ):
        r = client.post(
            "/api/xray/analyze",
            files={"file": ("angio.png", png_bytes, "image/png")},
            headers=researcher,
        )
    assert r.status_code == 500
    assert "x-ray inference failed" in r.json()["detail"].lower()
